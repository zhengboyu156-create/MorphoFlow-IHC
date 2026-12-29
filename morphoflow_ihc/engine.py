"""Training, checkpointing and native-size virtual IHC inference."""

from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .anchored import apply_anchor
from .config import Config
from .data import IHCCrops, atomic_write, sha256
from . import maps_protocol
from .model import StainFlow, VelocityPolicy
from .ppo_update import direct_policy_update, policy_update
from .stains import canonical_size, decompose
from .targets import prepare_paired_dab_targets, regional_average
from .trajectory import (
    collect,
    policy_mean_diagnostics,
    sample_policy_pair,
    sample_rgb,
    terminal_reward,
)


def choose_device(name):
    device = torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch build")
    return device


def amp_dtype(device, mode="auto"):
    if mode not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError(f"Unsupported precision mode: {mode}")
    if device.type != "cuda":
        if mode in {"fp16", "bf16"}:
            raise ValueError(f"{mode} autocast requires CUDA")
        return None
    if mode == "fp32":
        return None
    if mode == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 autocast is unsupported by this CUDA device")
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else None


def precision(device, mode="auto"):
    dtype = amp_dtype(device, mode)
    return torch.autocast("cuda", dtype=dtype) if dtype is not None else nullcontext()


def make_grad_scaler(device, mode="auto"):
    dtype = amp_dtype(device, mode)
    if device.type != "cuda" or dtype != torch.float16:
        return None
    return torch.amp.GradScaler("cuda")


CHECKPOINT_FORMAT = 12


def save_checkpoint(path, model, optimizer, step, stage, policy=None, critic_optimizer=None, policy_objective=None,
                    flow_optimizer=None, scaler=None, run=None, model_ema=None):
    state = {
        "format": CHECKPOINT_FORMAT, "stage": stage, "step": step, "config": asdict(model.cfg),
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "run": run,
    }
    if model_ema is not None:
        state["model_ema"] = model_ema
    if critic_optimizer is not None:
        state["critic_optimizer"] = critic_optimizer.state_dict()
    if flow_optimizer is not None:
        state["flow_optimizer"] = flow_optimizer.state_dict()
    if scaler is not None and scaler.is_enabled():
        state["grad_scaler"] = scaler.state_dict()
    if policy is not None:
        state["policy"] = policy.state_dict()
        state["policy_objective"] = policy_objective
        if hasattr(policy, "counterfactual_second_moments"):
            state["counterfactual_second_moments"] = list(policy.counterfactual_second_moments)
    atomic_write(path, lambda stream: torch.save(state, stream))


def save_epoch_snapshot(latest_path, epoch):
    """Keep a numbered, byte-identical full-state checkpoint at each epoch end."""
    latest_path = Path(latest_path)
    snapshot = latest_path.with_name(f"{latest_path.stem}_epoch_{epoch:02d}{latest_path.suffix}")
    temporary = snapshot.with_name(snapshot.name + ".tmp")
    try:
        shutil.copyfile(latest_path, temporary)
        os.replace(temporary, snapshot)
    finally:
        temporary.unlink(missing_ok=True)
    return snapshot


def open_checkpoint(path, device, *, allow_legacy=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") not in ({9, 10, 11, CHECKPOINT_FORMAT} if allow_legacy else {CHECKPOINT_FORMAT}) or state.get("stage") not in {"flow", "rl"}:
        raise ValueError("Incompatible training checkpoint. Start a fresh format 12 run")
    # Migrate settings removed by the continuous-weight PPO update rule.
    config = dict(state["config"])
    config.pop("advantage_scale", None)
    config.pop("policy_counterfactual_feasibility_gate", None)
    config.pop("kl_limit", None)
    # Preserve the two-candidate behavior of pre-v4 policy checkpoints when resuming.
    if state["stage"] == "rl" and "trajectory_candidates" not in config:
        config["trajectory_candidates"] = 2
    config.setdefault("flow_objective", "regional")
    model = StainFlow(Config(**config))
    model_state = dict(state["model"])
    # PatchGAN BatchNorm running statistics caused train/eval logits to diverge.
    # GroupNorm keeps the learned affine parameters and convolution weights but
    # has no running buffers, so discard those buffers when opening old checkpoints.
    migrated_critic_norm = False
    for key in tuple(model_state):
        if key.startswith("critic.") and key.rsplit(".", 1)[-1] in {
            "running_mean", "running_var", "num_batches_tracked",
        }:
            model_state.pop(key)
            migrated_critic_norm = True
    model.load_state_dict(model_state)
    state["_critic_norm_migrated"] = migrated_critic_norm
    model.to(device)
    policy = None
    if state["stage"] == "rl":
        policy = VelocityPolicy(model.cfg)
        if state.get("policy", {}).get("net.4.weight", torch.empty(0)).shape[0] != 3:
            raise ValueError("Incompatible policy checkpoint: retrain the RGB-channel policy")
        policy_state = dict(state["policy"])
        first_layer = policy_state.get("net.0.weight")
        if first_layer is not None and first_layer.shape[1] == 12:
            # Preserve historical policies exactly: the newly added flow-time
            # observation channel starts with zero influence.
            policy_state["net.0.weight"] = torch.cat(
                (first_layer, first_layer.new_zeros(first_layer.shape[0], 1, *first_layer.shape[2:])), dim=1
            )
        policy.load_state_dict(policy_state)
        if "counterfactual_second_moments" in state:
            history = state["counterfactual_second_moments"]
            if (not isinstance(history, list) or len(history) != model.cfg.ode_steps
                    or any(not math.isfinite(value) or value < 0 for value in history)):
                raise ValueError("Invalid checkpoint counterfactual sampling history")
            policy.counterfactual_second_moments = history
        policy.to(device)
    return model, policy, state


def restore_critic_optimizer(optimizer, state):
    """Do not reuse BatchNorm moments after migrating the critic to GroupNorm."""
    if state.get("_critic_norm_migrated"):
        return False
    optimizer.load_state_dict(state["critic_optimizer"])
    return True


def batches(loader):
    while True:
        yield from loader


class EpochOrder:
    """Stable pair order and crop seeds, including the first epoch after resume."""

    def __init__(self, size, seed, consumed):
        self.size = size
        self.seed = seed
        self.epoch, self.offset = divmod(consumed, size)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator)
        seeds = torch.randint(0, (1 << 63) - 1, (self.size,), generator=generator)
        offset = self.offset
        self.epoch += 1
        self.offset = 0
        return iter(zip(order[offset:].tolist(), seeds[offset:].tolist()))


def make_loader(dataset, args, device, consumed):
    return DataLoader(dataset, batch_size=args.batch, sampler=EpochOrder(len(dataset), args.seed, consumed),
                      num_workers=args.workers, pin_memory=device.type == "cuda",
                      persistent_workers=args.workers > 0, generator=torch.Generator().manual_seed(args.seed))


def training_run(args, dataset, device):
    return {"cache_index_sha256": dataset.fingerprint, "seed": args.seed,
            "batch": args.batch, "amp": str(amp_dtype(device, args.amp) or torch.float32)}


def check_resume(state, run):
    if state.get("run") != run:
        raise ValueError("Resume requires the same cache index, seed, batch size, precision and LR schedule")


def flow_optimizers(model):
    parameters = [param for name, param in model.named_parameters() if not name.startswith("critic.")]
    return (torch.optim.AdamW(parameters, lr=model.cfg.flow_lr),
            torch.optim.AdamW(model.critic.parameters(), lr=model.cfg.critic_lr))


def maps_40_10_lr_factor(epoch_index, constant_epochs=40, decay_epochs=10):
    """MAPS-style LR: hold through 40 epochs, then linearly decay over 10."""
    if epoch_index < constant_epochs:
        return 1.0
    return max(0.0, 1.0 - (epoch_index - constant_epochs + 1) / (decay_epochs + 1))


def group_target(args, dataset_size, consumed):
    horizon = args.epochs * dataset_size
    target = args.groups if args.groups is not None else horizon
    if not 0 <= consumed <= target <= horizon:
        raise ValueError("Group target must cover the resume position and fit within the epoch schedule")
    if consumed % dataset_size % args.batch:
        raise ValueError("Resume checkpoint stopped inside a batch; use an earlier batch-boundary checkpoint")
    offset = target % dataset_size
    if offset % args.batch:
        raise ValueError(f"--groups must end at a batch boundary; previous boundary: {target - offset % args.batch}")
    return target


def critic_logistic_loss(real_logits, fake_logits, smoothing):
    if not smoothing:
        return 0.5 * (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean())
    real = F.binary_cross_entropy_with_logits(real_logits, torch.full_like(real_logits, 1 - smoothing))
    fake = F.binary_cross_entropy_with_logits(fake_logits, torch.full_like(fake_logits, smoothing))
    return 0.5 * (real + fake)


def relativistic_critic_loss(real_logits, fake_logits, smoothing):
    """Classify each logit relative to the opposite sample distribution."""
    return critic_logistic_loss(real_logits - fake_logits.mean(),
                                fake_logits - real_logits.mean(), smoothing)


def relativistic_generator_loss(real_logits, fake_logits):
    """Reverse the relative logistic labels, retaining the fake mean gradient."""
    real_logits = real_logits.detach()
    return 0.5 * (F.softplus(-(fake_logits - real_logits.mean())).mean()
                  + F.softplus(real_logits - fake_logits.mean()).mean())


@torch.no_grad()
def align_auxiliary_gradients(parameters, flow_gradients, nce_gradients=None, *, auxiliary_only=False):
    """Project a shared gradient against Flow before clipping and AdamW.

    In independent mode .grad already contains just the auxiliary backward.
    This projection constrains the gradient, not AdamW's parameter displacement.
    """
    parameters, flow_gradients = tuple(parameters), tuple(flow_gradients)
    updates = tuple(parameter.grad for parameter in parameters)
    if (len(updates) != len(flow_gradients) or not updates
            or any(update is None for update in updates)):
        return False

    # Accumulate in FP64 to avoid underflow for small flow gradients. Project
    # with scalar coefficients before applying the direction once. In separate
    # mode P(nce) + P(adv) = auxiliary - (p_nce + p_adv) * direction.
    flow = torch.cat([gradient.detach().reshape(-1) for gradient in flow_gradients]).double()
    total = torch.cat([gradient.detach().reshape(-1) for gradient in updates]).double()
    flow_norm = torch.linalg.vector_norm(flow)
    tiny = torch.finfo(flow.dtype).tiny
    direction = flow / flow_norm.clamp_min(tiny)
    auxiliary = total if auxiliary_only else total - flow
    if nce_gradients is None:
        projection = torch.dot(auxiliary, direction).clamp(max=0)
    else:
        nce_gradients = tuple(nce_gradients)
        if len(nce_gradients) != len(flow_gradients):
            return False
        nce = torch.cat([gradient.detach().reshape(-1) for gradient in nce_gradients]).double()
        projection = (torch.dot(nce, direction).clamp(max=0)
                      + torch.dot(auxiliary - nce, direction).clamp(max=0))
    aligned_auxiliary = auxiliary - projection * direction
    auxiliary_norm = torch.linalg.vector_norm(aligned_auxiliary)
    scale = (flow_norm / auxiliary_norm.clamp_min(tiny)).clamp(max=1)
    aligned = flow + scale * aligned_auxiliary
    max_value = min(torch.finfo(update.dtype).max for update in updates)
    valid = (torch.isfinite(flow_norm) & (flow_norm > tiny)
             & torch.isfinite(auxiliary_norm) & torch.isfinite(aligned).all()
             & (aligned.abs().max() <= max_value))
    if not bool(valid):
        # Preserve the zero-flow fallback and leave invalid gradients untouched.
        if bool(torch.isfinite(flow_norm) & (flow_norm <= tiny) & torch.isfinite(total).all()):
            for update, gradient in zip(updates, flow_gradients):
                update.copy_(gradient)
        return False
    if all(update.dtype == updates[0].dtype for update in updates):
        aligned = aligned.to(dtype=updates[0].dtype)
    offset = 0
    for update in updates:
        end = offset + update.numel()
        update.copy_(aligned[offset:end].view_as(update))
        offset = end
    return True


def clip_grad_norm_safely(parameters, max_norm):
    """Clip normally; retry a finite FP32 norm overflow in FP64, never step NaNs."""
    parameters = tuple(parameters)
    try:
        torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
        return {"finite": True, "fp64_fallback": False, "nonfinite_values": 0}
    except RuntimeError as error:
        if "non-finite" not in str(error):
            raise
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return {"finite": True, "fp64_fallback": False, "nonfinite_values": 0}
    flat = torch.cat([gradient.detach().reshape(-1) for gradient in gradients])
    finite = torch.isfinite(flat)
    nonfinite_values = int((~finite).sum().item())
    if nonfinite_values:
        return {"finite": False, "fp64_fallback": False,
                "nonfinite_values": nonfinite_values}

    norm = torch.linalg.vector_norm(flat.double())
    if not torch.isfinite(norm):
        return {"finite": False, "fp64_fallback": False,
                "nonfinite_values": 0, "norm_fp64_finite": False}
    coefficient = (max_norm / (norm + 1e-12)).clamp(max=1)
    for gradient in gradients:
        gradient.mul_(coefficient.to(dtype=gradient.dtype))
    return {"finite": True, "fp64_fallback": True, "nonfinite_values": 0,
            "norm_fp64": norm.item()}


def flow_update(model, optimizer, critic_optimizer, image, he, marker, policy=None, scaler=None,
                amp="auto", paired_targets=None, retain_flow_activations=0):
    cfg = model.cfg
    critic_enabled = cfg.adversarial_weight > 0
    scale_before = scaler.get_scale() if scaler is not None and scaler.is_enabled() else None
    critic_update_skipped = 0
    generator_update_skipped = 0
    alignment_fallback = 0
    fp64_clip_recoveries = 0
    critic_nonfinite_gradients = 0
    generator_nonfinite_gradients = 0
    optimizer.zero_grad(set_to_none=True)
    if critic_enabled:
        critic_optimizer.zero_grad(set_to_none=True)
    policy_grad_state = [p.requires_grad for p in policy.parameters()] if policy is not None else None
    if policy is not None:
        # The policy is optimized by PPO/direct updates; here its action is a
        # fixed controller, while gradients still pass through its inputs to G.
        for parameter in policy.parameters():
            parameter.grad = None
        policy.requires_grad_(False)
    try:
        align = cfg.align_auxiliary_gradients and (cfg.nce_weight > 0 or critic_enabled)
        free_adv = cfg.auxiliary_gradient_mode == "cfm_anchor_free_adv" and critic_enabled
        anchor = cfg.auxiliary_gradient_mode in {"cfm_anchor", "cfm_anchor_free_adv"}
        independent = align and (anchor or cfg.auxiliary_gradient_mode == "independent")
        if align:
            shared = tuple(parameter for parameter in model.net.parameters() if parameter.requires_grad)
        bridge = bridge_gradients = None
        # The CFM bridge shares parameters but no activations with the solver.
        # Free its graph before the rollout. Anchoring needs the isolated
        # bridge gradient even when retention is off.
        if anchor or (retain_flow_activations and align and scaler is None
                      and amp_dtype(he.device, amp) is None and not torch.is_autocast_enabled(he.device.type)):
            with precision(he.device, amp), model.retain_flow_activations(int(bool(retain_flow_activations))):
                cfm, target, diagnostics = model.bridge_loss(
                    image, he, marker, defer_diagnostics=True,
                )
            bridge_gradients = torch.autograd.grad(scaler.scale(cfm) if scaler is not None else cfm, shared)
            bridge = cfm.detach(), target, diagnostics
        with precision(he.device, amp), model.retain_flow_activations(retain_flow_activations):
            separate_global = anchor and bool(cfg.flow_dab_global_weight) and not cfg.merge_dab_endpoint_gradients
            flow_loss, nce_loss, fake, loss_diagnostics = model.losses(
                image, he, marker, policy=policy, return_diagnostics=True,
                paired_targets=paired_targets, bridge=bridge, defer_diagnostics=True,
                separate_global_gradient=separate_global,
            )
            if critic_enabled:
                real_logits = model.critic(model.critic_reference(image), marker)
                fake_logits = model.critic(fake.detach(), marker)
                critic_objective = (relativistic_critic_loss
                                    if cfg.adversarial_objective == "relativistic_average"
                                    else critic_logistic_loss)
                critic_loss = critic_objective(real_logits, fake_logits, cfg.critic_label_smoothing)
            else:
                critic_loss = flow_loss.new_zeros(())
        if not torch.isfinite(critic_loss):
            raise FloatingPointError("Nonfinite critic loss")
        if critic_enabled:
            (scaler.scale(critic_loss) if scaler is not None else critic_loss).backward()
            if scaler is not None:
                scaler.unscale_(critic_optimizer)
            critic_clip = clip_grad_norm_safely(model.critic.parameters(), 1.0)
            if critic_clip["finite"]:
                fp64_clip_recoveries += int(critic_clip["fp64_fallback"])
                if scaler is not None:
                    scaler.step(critic_optimizer)
                else:
                    critic_optimizer.step()
            else:
                critic_update_skipped = 1
                critic_nonfinite_gradients = critic_clip["nonfinite_values"]
            critic_optimizer.zero_grad(set_to_none=True)

        model.critic.eval().requires_grad_(False)
        try:
            with precision(he.device, amp):
                if critic_enabled:
                    fake_logits = model.critic(fake, marker)
                    if cfg.adversarial_objective == "relativistic_average":
                        with torch.no_grad():
                            real_logits = model.critic(model.critic_reference(image), marker)
                        adversarial_loss = relativistic_generator_loss(real_logits, fake_logits)
                    else:
                        adversarial_loss = F.softplus(-fake_logits).mean()
                else:
                    adversarial_loss = flow_loss.new_zeros(())
                weighted_nce = cfg.nce_weight * nce_loss
                weighted_adv = cfg.adversarial_weight * adversarial_loss
                loss = flow_loss + weighted_nce + weighted_adv
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite flow training loss")
            global_gradients = None
            if anchor and cfg.flow_dab_global_weight and not cfg.merge_dab_endpoint_gradients:
                endpoint_loss = loss_diagnostics.pop("_flow_without_global")
                global_loss = loss_diagnostics.pop("_weighted_global")
                scaled_global = scaler.scale(global_loss) if scaler is not None else global_loss
                global_gradients = torch.autograd.grad(scaled_global, shared, retain_graph=True)
            else:
                endpoint_loss = flow_loss
            if align:
                if bridge_gradients is not None and not endpoint_loss.requires_grad:
                    flow_gradients = bridge_gradients
                else:
                    scaled_flow = scaler.scale(endpoint_loss) if scaler is not None else endpoint_loss
                    flow_gradients = torch.autograd.grad(scaled_flow, shared, retain_graph=True)
                    if bridge_gradients is not None and not anchor:
                        flow_gradients = tuple(g + b for g, b in zip(flow_gradients, bridge_gradients))
                nce_gradients = None
                if (cfg.auxiliary_gradient_mode == "separate" and cfg.nce_weight > 0
                        and critic_enabled and nce_loss.requires_grad):
                    if scaler is not None:
                        weighted_nce = scaler.scale(weighted_nce)
                    raw_nce = torch.autograd.grad(weighted_nce, shared, retain_graph=True,
                                                  allow_unused=True)
                    nce_gradients = tuple(torch.zeros_like(p) if g is None else g
                                          for p, g in zip(shared, raw_nce))
            # Inward clipping gates the incoming gradient by sign, so its
            # backward is not additive. Compute the auxiliary signal directly
            # instead of subtracting two separately gated backward results.
            adv_gradients = None
            if free_adv:
                scaled_adv = scaler.scale(weighted_adv) if scaler is not None else weighted_adv
                raw_adv = torch.autograd.grad(scaled_adv, shared, retain_graph=True, allow_unused=True)
                adv_gradients = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(shared, raw_adv))
                backward_loss = weighted_nce
            else:
                backward_loss = weighted_nce + weighted_adv if independent else loss
            if backward_loss.requires_grad:
                (scaler.scale(backward_loss) if scaler is not None else backward_loss).backward()
            if bridge_gradients is not None and not independent:
                # Restore the same bridge contribution to the total gradient
                # before alignment, clipping, nonfinite handling or AdamW.
                for parameter, gradient in zip(shared, bridge_gradients):
                    if parameter.grad is None:
                        parameter.grad = gradient.clone()
                    else:
                        parameter.grad.add_(gradient)
            # Both gradients are in the same AMP scale. GradScaler subsequently
            # checks the adjusted gradients for nonfinite values before stepping.
            if align:
                if anchor:
                    loss_diagnostics = loss_diagnostics | apply_anchor(
                        shared, bridge_gradients, flow_gradients, global_gradients=global_gradients,
                        amp_scale=scale_before or 1.,
                        budget_scale=cfg.anchor_budget_scale,
                        budget_floor=cfg.anchor_budget_floor,
                        adv_gradients=adv_gradients,
                        free_adv_max_ratio=cfg.free_adv_max_ratio,
                    )
                    aligned = True
                elif independent:
                    aligned = align_auxiliary_gradients(shared, flow_gradients, auxiliary_only=True)
                elif nce_gradients is None:
                    aligned = align_auxiliary_gradients(shared, flow_gradients)
                else:
                    aligned = align_auxiliary_gradients(shared, flow_gradients, nce_gradients)
                if not aligned:
                    flat_flow = torch.cat([gradient.detach().reshape(-1) for gradient in flow_gradients])
                    if torch.isfinite(flat_flow).all():
                        for parameter, gradient in zip(shared, flow_gradients):
                            if parameter.grad is None:
                                parameter.grad = gradient.detach().clone()
                            else:
                                parameter.grad.copy_(gradient)
                        alignment_fallback = 1
                    else:
                        generator_update_skipped = 1
                        generator_nonfinite_gradients = int((~torch.isfinite(flat_flow)).sum().item())
            if not generator_update_skipped:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                parameters = [param for group in optimizer.param_groups for param in group["params"]]
                generator_clip = clip_grad_norm_safely(parameters, 1.0)
                if generator_clip["finite"]:
                    fp64_clip_recoveries += int(generator_clip["fp64_fallback"])
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                else:
                    generator_update_skipped = 1
                    generator_nonfinite_gradients = generator_clip["nonfinite_values"]
            if generator_update_skipped:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.update()
        finally:
            model.critic.train().requires_grad_(True)
    finally:
        if policy is not None:
            for parameter, requires_grad in zip(policy.parameters(), policy_grad_state):
                parameter.requires_grad_(requires_grad)
    # Transfer scalar diagnostics in one operation. Per-field .item() calls
    # serialize the CUDA stream even on steps that are not printed.
    scalar_stats = {**loss_diagnostics, "generator_loss": loss.detach(), "flow_loss": flow_loss.detach(),
                    "nce_loss": nce_loss.detach(), "critic_loss": critic_loss.detach(),
                    "adversarial_loss": adversarial_loss.detach()}
    tensor_keys = [key for key, value in scalar_stats.items() if isinstance(value, torch.Tensor)]
    if tensor_keys:
        values = torch.stack([scalar_stats[key].reshape(()) for key in tensor_keys]).cpu().tolist()
        scalar_stats.update(zip(tensor_keys, values))
    stats = {**scalar_stats,
             "critic_update_skipped": critic_update_skipped,
             "generator_update_skipped": generator_update_skipped,
             "gradient_alignment_fallback": alignment_fallback,
             "fp64_clip_recoveries": fp64_clip_recoveries,
             "critic_nonfinite_gradients": critic_nonfinite_gradients,
             "generator_nonfinite_gradients": generator_nonfinite_gradients}
    if scale_before is not None:
        stats["amp_scale"] = scaler.get_scale()
        stats["amp_overflow"] = int(stats["amp_scale"] < scale_before)
    return stats


def train_flow(args, cfg):
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    scaler = make_grad_scaler(device, args.amp)
    step = 0
    if args.resume:
        model, _, state = open_checkpoint(args.resume, device)
        if state["stage"] != "flow" or model.cfg != cfg:
            raise ValueError("Resume requires a flow checkpoint with the same model configuration")
        step = state["step"]
    else:
        model = StainFlow(cfg).to(device)
    dataset = IHCCrops(args.cache, cfg)
    run = training_run(args, dataset, device)
    updates_per_epoch = math.ceil(len(dataset) / args.batch)
    epoch, offset = divmod(step, updates_per_epoch)
    loader = make_loader(dataset, args, device, epoch * len(dataset) + offset * args.batch)
    optimizer, critic_optimizer = flow_optimizers(model)
    if args.resume:
        check_resume(state, run)
        optimizer.load_state_dict(state["optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        if scaler is not None and "grad_scaler" in state:
            scaler.load_state_dict(state["grad_scaler"])
    target = args.steps or args.epochs * updates_per_epoch
    if step > target:
        raise ValueError("Flow checkpoint already exceeds the requested update target")
    print(json.dumps({"stage": "flow", "event": "start", "step": step, "target": target,
                      "amp": args.amp, "run": run}), flush=True)
    deadline = None if args.no_time_limit else time.monotonic() + 3600 * args.hours
    for pack in batches(loader):
        if step >= target or (deadline is not None and time.monotonic() >= deadline):
            break
        marker, image, he = (value.to(device, non_blocking=True) for value in pack)
        torch.manual_seed(args.seed + step)
        stats = flow_update(model, optimizer, critic_optimizer, image, he, marker, scaler=scaler, amp=args.amp)
        step += 1
        epoch_complete = step % updates_per_epoch == 0
        if step == 1 or step % args.save_every == 0 or step == target or epoch_complete:
            save_checkpoint(args.output, model, optimizer, step, "flow", critic_optimizer=critic_optimizer,
                            scaler=scaler, run=run)
            if epoch_complete:
                snapshot = save_epoch_snapshot(args.output, step // updates_per_epoch)
                print(json.dumps({"stage": "flow", "event": "epoch_checkpoint_saved",
                                  "epoch": step // updates_per_epoch, "step": step,
                                  "file": str(snapshot)}), flush=True)
            print(json.dumps({"stage": "flow", "step": step, **stats}), flush=True)
        if step >= target or (deadline is not None and time.monotonic() >= deadline):
            break
    save_checkpoint(args.output, model, optimizer, step, "flow", critic_optimizer=critic_optimizer, scaler=scaler, run=run)
    print(json.dumps({"stage": "flow", "step": step, "target": target, "file": str(args.output)}))


def train_joint(args, cfg):
    """Optimize flow, critic and PPO policy within every epoch."""
    maps = getattr(args, "maps_protocol", False)
    with maps_protocol.fp32_no_tf32() if maps else nullcontext():
        _train_joint(args, cfg, maps)


class PPOTrainingDiagnostics:
    """Aggregate PPO signal, optimizer steps, and soft sample weights."""

    def __init__(self):
        self.groups = 0
        self.groups_with_signal = 0
        self.groups_with_accepted_pass = 0
        self.accepted_passes = 0
        self.kl_rollback_passes = 0
        self.quality_conflicts = 0
        self.paired_credits = 0
        self.paired_sign_conflicts = 0
        self.redirected_proposals = 0
        self.surrogate_rejections = 0
        self.signal_fraction_sum = 0.0
        self.soft_quality_weight_sum = 0.0
        self.groups_with_quality_weight = 0
        self.kl_sum = 0.0
        self.groups_with_signal_and_kl = 0
        self.abs_loo_advantage_sum = 0.0
        self.groups_with_loo_advantage = 0

    def add(self, stats, batch_size):
        if not stats:
            return
        if batch_size < 1:
            raise ValueError("PPO diagnostic batch size must be positive")
        signal = float(stats.get("signal_fraction", 0.0))
        if not math.isfinite(signal) or not 0 <= signal <= 1:
            raise ValueError("PPO signal_fraction must be finite and in [0, 1]")
        informative_groups = int(stats.get("groups_with_any_signal", batch_size if signal > 0 else 0))
        if not 0 <= informative_groups <= batch_size:
            raise ValueError("PPO groups_with_any_signal must be between zero and batch size")
        self.groups += batch_size
        self.signal_fraction_sum += signal * batch_size
        self.groups_with_signal += informative_groups
        if informative_groups > 0:
            kl = float(stats.get("kl", 0.0))
            if math.isfinite(kl):
                self.kl_sum += kl * informative_groups
                self.groups_with_signal_and_kl += informative_groups
        accepted = int(stats.get("accepted", 0))
        self.accepted_passes += accepted
        if accepted:
            self.groups_with_accepted_pass += batch_size
        self.kl_rollback_passes += int(stats.get("kl_rejected_passes", 0))
        self.quality_conflicts += int(stats.get("quality_conflict", 0))
        if "paired_sign_conflicts" in stats:
            self.paired_credits += 2 * batch_size
            self.paired_sign_conflicts += int(stats["paired_sign_conflicts"])
            self.redirected_proposals += int(stats["redirected_proposals"])
        self.surrogate_rejections += int(stats.get("surrogate_rejected_passes", 0))
        if "mean_soft_quality_weight" in stats:
            weight = float(stats["mean_soft_quality_weight"])
            if not math.isfinite(weight) or not 0 < weight <= 1:
                raise ValueError("Soft quality weight must be finite and in (0, 1]")
            self.soft_quality_weight_sum += weight * batch_size
            self.groups_with_quality_weight += batch_size
        if "counterfactual_loo_advantage_abs" in stats:
            self.abs_loo_advantage_sum += float(stats["counterfactual_loo_advantage_abs"]) * batch_size
            self.groups_with_loo_advantage += batch_size

    def as_dict(self):
        return {
            "scope": "since_process_start",
            "groups_observed": self.groups,
            "groups_with_any_signal": self.groups_with_signal,
            "fraction_groups_with_any_signal": (
                self.groups_with_signal / self.groups if self.groups else 0.0
            ),
            "mean_informative_fraction": (
                self.signal_fraction_sum / self.groups if self.groups else 0.0
            ),
            "groups_with_accepted_pass": self.groups_with_accepted_pass,
            "accepted_optimizer_passes": self.accepted_passes,
            "kl_rollback_passes": self.kl_rollback_passes,
            "depth_quality_conflict_groups": self.quality_conflicts,
            "paired_credits": self.paired_credits,
            "paired_sign_conflicts": self.paired_sign_conflicts,
            "redirected_proposals": self.redirected_proposals,
            "surrogate_rollback_passes": self.surrogate_rejections,
            "mean_reported_kl_on_signal_groups": (
                self.kl_sum / self.groups_with_signal_and_kl
                if self.groups_with_signal_and_kl else 0.0
            ),
            "mean_soft_quality_weight": (
                self.soft_quality_weight_sum / self.groups_with_quality_weight
                if self.groups_with_quality_weight else None
            ),
            "mean_abs_loo_advantage": (
                self.abs_loo_advantage_sum / self.groups_with_loo_advantage
                if self.groups_with_loo_advantage else None
            ),
        }


def _init_weights_from_checkpoint(path, model, policy, device):
    """Warm-start matching tensor shapes from a checkpoint without reusing optimizers."""
    source = torch.load(path, map_location=device, weights_only=False)
    src_model = source.get("model") or {}
    dst_model = model.state_dict()
    loaded, skipped = 0, []
    with torch.no_grad():
        for name, value in src_model.items():
            if name not in dst_model:
                skipped.append(name)
                continue
            if dst_model[name].shape != value.shape:
                raise ValueError(
                    f"--init-weights shape mismatch for '{name}': "
                    f"source {tuple(value.shape)} vs target {tuple(dst_model[name].shape)}"
                )
            dst_model[name].copy_(value.to(device=device, dtype=dst_model[name].dtype))
            loaded += 1
    model.load_state_dict(dst_model)
    policy_loaded = 0
    if policy is not None and source.get("policy") is not None:
        src_policy = source["policy"]
        dst_policy = policy.state_dict()
        for name, value in src_policy.items():
            if name in dst_policy and dst_policy[name].shape == value.shape:
                dst_policy[name].copy_(value.to(device=device, dtype=dst_policy[name].dtype))
                policy_loaded += 1
        policy.load_state_dict(dst_policy)
    return {
        "source_path": str(path),
        "source_step": int(source.get("step", 0)),
        "source_sha256": sha256(path),
        "model_tensors_loaded": loaded,
        "model_tensors_skipped": len(skipped),
        "policy_tensors_loaded": policy_loaded,
    }


def _update_model_ema(ema_state, model, decay):
    with torch.no_grad():
        for name, param in model.net.state_dict().items():
            if not param.is_floating_point():
                ema_state[name] = param.detach().clone()
                continue
            if name in ema_state:
                ema_state[name].mul_(decay).add_(param.detach().float(), alpha=1.0 - decay)
            else:
                ema_state[name] = param.detach().float().clone()


def apply_model_ema(model, state):
    """Load saved EMA generator U-Net weights into model.net for evaluation/inference."""
    ema_state = state.get("model_ema")
    if not ema_state:
        raise ValueError("Checkpoint does not contain model_ema weights")
    target = model.net.state_dict()
    for name, value in ema_state.items():
        if name not in target or target[name].shape != value.shape:
            raise ValueError(f"Incompatible model_ema tensor '{name}'")
        target[name] = value.to(device=target[name].device, dtype=target[name].dtype)
    model.net.load_state_dict(target)


def _train_joint(args, cfg, maps):
    retain = getattr(args, "retain_flow_activations", 0)
    if not 0 <= retain <= cfg.ode_steps:
        raise ValueError(f"--retain-flow-activations must be between 0 and {cfg.ode_steps}")
    init_weights = getattr(args, "init_weights", None)
    ema_decay = getattr(args, "ema_decay", None)
    if args.resume and init_weights:
        raise ValueError("--resume and --init-weights are mutually exclusive")
    if ema_decay is not None and not (0.0 < ema_decay < 1.0):
        raise ValueError("--ema-decay must lie strictly between 0 and 1")
    device = choose_device(args.device)
    dataset = IHCCrops(args.cache, cfg, maps_native_size=maps_protocol.NATIVE_SIZE if maps else None)
    split_path = getattr(args, "maps_source_split", None)
    holdout = maps_protocol.read_source_holdout(split_path, cfg) if split_path else None
    protocol = maps_protocol.training_provenance(args, cfg, dataset, holdout) if maps else {}
    torch.manual_seed(args.seed)
    scaler = make_grad_scaler(device, args.amp)
    groups = 0
    state = None
    init_info = None
    if args.resume:
        model, policy, state = open_checkpoint(args.resume, device)
        if state["stage"] != "rl" or policy is None or model.cfg != cfg:
            raise ValueError("Joint resume requires a joint checkpoint with the same configuration")
        groups = state["step"]
    else:
        model = StainFlow(cfg).to(device)
        policy = VelocityPolicy(cfg).to(device)
        if init_weights:
            init_info = _init_weights_from_checkpoint(init_weights, model, policy, device)
    model_ema = None
    if ema_decay is not None:
        if state is not None and state.get("model_ema") is not None:
            model_ema = {k: v.to(device=device, dtype=torch.float32).clone()
                         for k, v in state["model_ema"].items()}
        else:
            model_ema = {k: v.detach().float().clone() for k, v in model.net.state_dict().items()}
    decay_epochs = min(maps_protocol.DECAY_EPOCHS, args.epochs)
    run = {
        **training_run(args, dataset, device),
        **protocol,
        "schedule": "joint_flow_ppo_each_batch_v1",
        "epochs": args.epochs,
        "decay_epochs": decay_epochs,
        "objective": "ppo",
        "policy_weight_decay": 0.0,
    }
    if (not args.zero_action
            and cfg.policy_trajectory_mode == "full_path_counterfactual"):
        # Never resume optimizer moments across different likelihood and credit objectives.
        run["full_path_ppo_update"] = (
            "joint_local_depth_constrained_v1" if cfg.policy_reward_mode == "local_depth"
            else "coarse_calibration_v1" if cfg.policy_reward_mode == "calibration"
            else "factorized_cellwise_credit_v1"
        )
        if cfg.policy_counterfactual_sampling == "paired_last":
            run["full_path_ppo_update"] = "paired_last_constrained_v1"
    # Ordinary joint checkpoints retain the original run signature.
    if args.zero_action:
        run["zero_action"] = True
    if init_info is not None:
        run["init_weights"] = init_info
    if ema_decay is not None:
        run["ema_decay"] = ema_decay
    flow_optimizer, critic_optimizer = flow_optimizers(model)
    # A zero-signal PPO batch must not move the policy through AdamW's
    # decoupled default weight decay; only reward evidence should move it.
    policy_optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr, weight_decay=0.0)
    if args.resume:
        previous_run = state.get("run") or {}
        reset_marker = "critic_optimizer_reset_after_groupnorm_migration"
        if previous_run.get(reset_marker):
            run[reset_marker] = True
        if previous_run.get("schedule") != run["schedule"]:
            raise ValueError("Joint training can resume only from a train-joint checkpoint")
        if bool(previous_run.get("zero_action")) != args.zero_action:
            raise ValueError("Joint training resume requires the same --zero-action setting")
        if ("full_path_ppo_update" in run
                and previous_run.get("full_path_ppo_update") != run["full_path_ppo_update"]):
            raise ValueError(
                "Full-path PPO checkpoint uses a different policy update objective; "
                "start a fresh run or resume a checkpoint created by the same objective"
            )
        check_resume(state, run)
        flow_optimizer.load_state_dict(state["flow_optimizer"])
        if not restore_critic_optimizer(critic_optimizer, state):
            # Changing normalization invalidates the critic's old Adam moments.
            run[reset_marker] = True
        policy_optimizer.load_state_dict(state["optimizer"])
        for param_group in policy_optimizer.param_groups:
            param_group["weight_decay"] = 0.0
        if scaler is not None and "grad_scaler" in state:
            scaler.load_state_dict(state["grad_scaler"])
    target_groups = group_target(args, len(dataset), groups)
    loader = make_loader(dataset, args, device, groups)
    effective_config = asdict(cfg)
    config_sha256 = hashlib.sha256(json.dumps(
        effective_config, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    print(json.dumps({"stage": "joint", "event": "start", "groups": groups,
                      "target": target_groups, "run": run,
                      "retain_flow_activations": retain,
                      "effective_config": effective_config,
                      "effective_config_sha256": config_sha256},
                     sort_keys=True), flush=True)
    next_save = groups + args.save_every
    deadline = None if args.no_time_limit else time.monotonic() + 3600 * args.hours
    ppo_diagnostics = PPOTrainingDiagnostics()
    gradient_safety = {
        "critic_updates_skipped": 0,
        "generator_updates_skipped": 0,
        "alignment_fallbacks": 0,
        "fp64_clip_recoveries": 0,
    }
    consecutive_skipped_updates = 0
    for pack in batches(loader):
        if groups >= target_groups or (deadline is not None and time.monotonic() >= deadline):
            break
        marker, image, he = (value.to(device, non_blocking=True) for value in pack)
        epoch_index = groups // len(dataset)
        lr_factor = maps_40_10_lr_factor(
            epoch_index, constant_epochs=args.epochs - decay_epochs,
            decay_epochs=decay_epochs,
        )
        for current_optimizer, base_lr in (
            (flow_optimizer, cfg.flow_lr),
            (critic_optimizer, cfg.critic_lr),
            (policy_optimizer, cfg.rl_lr),
        ):
            for param_group in current_optimizer.param_groups:
                param_group["lr"] = base_lr * lr_factor

        # Log the first batch, checkpoint intervals, and the last planned batch.
        report = groups == 0 or groups + he.shape[0] >= min(next_save, target_groups)
        paired_targets = None
        if not args.zero_action or cfg.flow_dab_spatial_weight or cfg.flow_dab_global_weight:
            paired_targets = prepare_paired_dab_targets(
                image, he, marker, cfg,
                need_spatial=bool(cfg.flow_dab_spatial_weight or
                                  (not args.zero_action and cfg.policy_dab_spatial_weight)),
                need_tissue_masks=bool(cfg.flow_dab_global_weight),
            )
        policy_stats = {}
        run_policy = (not args.zero_action) and ((groups // max(1, he.shape[0])) % cfg.policy_update_every == 0)
        if run_policy:
            torch.manual_seed(args.seed + groups)
            model.eval().requires_grad_(False)
            try:
                with precision(device, args.amp), torch.no_grad():
                    experience = collect(model, policy, he, image, marker, direct=False,
                                         paired_targets=paired_targets)
                policy_stats = policy_update(policy, policy_optimizer, experience, cfg)
                ppo_diagnostics.add(policy_stats, he.shape[0])
                if report:
                    # Match deployment precision and reuse this comparison's noise for both actions.
                    diagnostic_rng = torch.Generator(device=device).manual_seed(args.seed + groups)
                    noise = torch.randn(he.shape, generator=diagnostic_rng, device=device)
                    policy_stats.update(policy_mean_diagnostics(
                        model, policy, he, image, marker, noise, paired_targets=paired_targets
                    ))
            finally:
                model.train().requires_grad_(True)
        elif (not args.zero_action) and report:
            model.eval().requires_grad_(False)
            try:
                diagnostic_rng = torch.Generator(device=device).manual_seed(args.seed + groups)
                noise = torch.randn(he.shape, generator=diagnostic_rng, device=device)
                policy_stats.update(policy_mean_diagnostics(
                    model, policy, he, image, marker, noise, paired_targets=paired_targets
                ))
            finally:
                model.train().requires_grad_(True)

        # The updated policy guides the auxiliary rollout. CFM still trains the base velocity.
        torch.manual_seed(args.seed + groups)
        flow_stats = flow_update(model, flow_optimizer, critic_optimizer, image, he, marker,
                                 policy=None if args.zero_action else policy, scaler=scaler, amp=args.amp,
                                 paired_targets=paired_targets, retain_flow_activations=retain)
        stats = {**policy_stats, **flow_stats,
                 "epoch": epoch_index + 1, "lr_factor": lr_factor,
                 "flow_lr": flow_optimizer.param_groups[0]["lr"],
                 "critic_lr": critic_optimizer.param_groups[0]["lr"],
                 "policy_lr": policy_optimizer.param_groups[0]["lr"]}
        groups += he.shape[0]
        if model_ema is not None and not flow_stats["generator_update_skipped"]:
            _update_model_ema(model_ema, model, ema_decay)
        gradient_safety["critic_updates_skipped"] += flow_stats["critic_update_skipped"]
        gradient_safety["generator_updates_skipped"] += flow_stats["generator_update_skipped"]
        gradient_safety["alignment_fallbacks"] += flow_stats["gradient_alignment_fallback"]
        gradient_safety["fp64_clip_recoveries"] += flow_stats["fp64_clip_recoveries"]
        skipped_update = bool(flow_stats["critic_update_skipped"] or flow_stats["generator_update_skipped"])
        consecutive_skipped_updates = consecutive_skipped_updates + 1 if skipped_update else 0
        safety_action = any((flow_stats["critic_update_skipped"], flow_stats["generator_update_skipped"],
                             flow_stats["gradient_alignment_fallback"], flow_stats["fp64_clip_recoveries"]))
        if safety_action:
            if (skipped_update or flow_stats["fp64_clip_recoveries"]):
                save_checkpoint(args.output, model, policy_optimizer, groups, "rl", policy,
                                critic_optimizer=critic_optimizer, policy_objective="ppo",
                                flow_optimizer=flow_optimizer, scaler=scaler, run=run,
                                model_ema=model_ema)
            print(json.dumps({"stage": "joint", "event": "gradient_safety", "groups": groups,
                              "epoch": epoch_index + 1, "batch": flow_stats,
                              "cumulative": gradient_safety}, sort_keys=True), flush=True)
            if groups >= next_save:
                next_save = groups + args.save_every
        if consecutive_skipped_updates >= 3:
            raise FloatingPointError(
                "Three consecutive batches had a nonfinite critic or generator gradient; "
                "the latest safe checkpoint was written before stopping"
            )
        finished = groups >= target_groups or (deadline is not None and time.monotonic() >= deadline)
        epoch_complete = groups % len(dataset) == 0
        save_latest = (groups >= next_save and not finished) or epoch_complete or finished
        if save_latest:
            save_checkpoint(args.output, model, policy_optimizer, groups, "rl", policy,
                            critic_optimizer=critic_optimizer, policy_objective="ppo",
                            flow_optimizer=flow_optimizer, scaler=scaler, run=run,
                            model_ema=model_ema)
            if groups >= next_save:
                next_save = groups + args.save_every
        if epoch_complete:
            epoch_number = groups // len(dataset)
            snapshot = save_epoch_snapshot(args.output, epoch_number)
            print(json.dumps({"stage": "joint", "event": "epoch_checkpoint_saved",
                              "epoch": epoch_number, "step": groups,
                              "file": str(snapshot)}), flush=True)
        if report:
            print(json.dumps({"stage": "joint", "groups": groups,
                              "ppo_cumulative": ppo_diagnostics.as_dict(),
                              "gradient_safety_cumulative": gradient_safety, **stats}), flush=True)
        if finished:
            break
    save_checkpoint(args.output, model, policy_optimizer, groups, "rl", policy,
                    critic_optimizer=critic_optimizer, policy_objective="ppo",
                    flow_optimizer=flow_optimizer, scaler=scaler, run=run,
                    model_ema=model_ema)
    print(json.dumps({"stage": "joint", "groups": groups, "target": target_groups,
                      "file": str(args.output),
                      "ppo_cumulative": ppo_diagnostics.as_dict(),
                      "stop_reason": "target_reached" if groups >= target_groups else "time_limit"}), flush=True)


def train_policy(args):
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    model, policy, state = open_checkpoint(args.checkpoint, device)
    scaler = make_grad_scaler(device, args.amp)
    if scaler is not None and "grad_scaler" in state:
        scaler.load_state_dict(state["grad_scaler"])
    cfg = model.cfg
    if args.policy_lr is not None:
        cfg.rl_lr = args.policy_lr
    if args.policy_velocity_limit is not None:
        if args.zero_action:
            raise ValueError("--policy-velocity-limit cannot be combined with --zero-action")
        cfg.velocity_limit = args.policy_velocity_limit
    flow_optimizer, critic_optimizer = flow_optimizers(model)
    if state["stage"] == "rl" and "flow_optimizer" not in state:
        raise ValueError("Start joint training from a base flow checkpoint or resume a joint checkpoint")
    flow_optimizer.load_state_dict(state["flow_optimizer"] if state["stage"] == "rl" else state["optimizer"])
    critic_optimizer_restored = restore_critic_optimizer(critic_optimizer, state)
    if policy is None:
        policy = VelocityPolicy(cfg).to(device)
    policy_lr = cfg.rl_lr if args.policy_lr is None else args.policy_lr
    # Do not let decoupled weight decay move a policy on a batch with exactly
    # tied rewards; the optimizer still runs, but only evidence can direct it.
    optimizer = torch.optim.AdamW(policy.parameters(), lr=policy_lr, weight_decay=0.0)
    groups = 0
    objective = args.objective
    if (cfg.policy_trajectory_mode in {"counterfactual_time", "full_path_counterfactual"}
            and objective != "ppo"):
        raise ValueError(f"{cfg.policy_trajectory_mode} currently requires the PPO policy objective")
    if state["stage"] == "rl":
        if (state.get("policy_objective") or "ppo") != objective:
            raise ValueError("Start both objectives from the same base flow checkpoint")
        groups = state["step"]
        optimizer.load_state_dict(state["optimizer"])
        for param_group in optimizer.param_groups:
            param_group["weight_decay"] = 0.0
        if args.policy_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = policy_lr
    dataset = IHCCrops(args.cache, cfg)
    run = {**training_run(args, dataset, device), "decay_epochs": args.epochs,
           "zero_action": args.zero_action, "policy_weight_decay": 0.0}
    if (args.policy_velocity_limit is not None
            or (state["stage"] == "rl" and "policy_velocity_limit" in (state.get("run") or {}))):
        run["policy_velocity_limit"] = cfg.velocity_limit
    if (state.get("run") or {}).get("cache_index_sha256") != dataset.fingerprint:
        raise ValueError("Joint training requires the same training cache as the Flow checkpoint")
    if state["stage"] == "rl":
        reset_marker = "critic_optimizer_reset_after_groupnorm_migration"
        previous_run = state.get("run") or {}
        if previous_run.get(reset_marker):
            run[reset_marker] = True
        check_resume(state, run)
        if not critic_optimizer_restored:
            run[reset_marker] = True
    target_groups = group_target(args, len(dataset), groups)
    loader = make_loader(dataset, args, device, groups)
    print(json.dumps({"stage": "rl", "event": "start", "groups": groups, "target": target_groups,
                      "amp": args.amp, "run": run}), flush=True)
    next_save = groups + args.save_every
    deadline = None if args.no_time_limit else time.monotonic() + 3600 * args.hours
    for pack in batches(loader):
        if groups >= target_groups or (deadline is not None and time.monotonic() >= deadline):
            break
        marker, image, he = (value.to(device, non_blocking=True) for value in pack)
        torch.manual_seed(args.seed + groups)
        epoch_index = 40 + groups // len(dataset)
        lr_factor = maps_40_10_lr_factor(epoch_index, decay_epochs=args.epochs)
        for current_optimizer, base_lr in (
            (flow_optimizer, cfg.flow_lr),
            (critic_optimizer, cfg.critic_lr),
            (optimizer, policy_lr),
        ):
            for param_group in current_optimizer.param_groups:
                param_group["lr"] = base_lr * lr_factor
        direct = objective == "direct"
        paired_targets = None
        if not args.zero_action or cfg.flow_dab_spatial_weight or cfg.flow_dab_global_weight:
            paired_targets = prepare_paired_dab_targets(
                image, he, marker, cfg,
                need_spatial=bool(cfg.flow_dab_spatial_weight or
                                  (not args.zero_action and cfg.policy_dab_spatial_weight)),
                need_tissue_masks=bool(cfg.flow_dab_global_weight),
            )
        # Keep this rollout's environment fixed through its policy update.
        model.eval().requires_grad_(False)
        try:
            if args.zero_action:
                stats = {"reward": 0.0, "spread": 0.0, "spread_median": 0.0,
                         "signal_fraction": 0.0, "candidate0_win_rate": 0.0,
                         "accepted": 0, "policy_loss": 0.0, "kl": 0.0}
            else:
                with precision(device, args.amp), torch.set_grad_enabled(direct):
                    experience = collect(model, policy, he, image, marker, direct=direct,
                                         paired_targets=paired_targets)
                if direct:
                    stats = direct_policy_update(policy, optimizer, experience, cfg, scaler=scaler)
                else:
                    stats = policy_update(policy, optimizer, experience, cfg)
        finally:
            model.train().requires_grad_(True)
        # Keep generator-side randomness matched between PPO and zero-action arms.
        torch.manual_seed(args.seed + groups)
        stats.update(flow_update(model, flow_optimizer, critic_optimizer, image, he, marker,
                                 policy=None if args.zero_action else policy,
                                 scaler=scaler, amp=args.amp, paired_targets=paired_targets))
        stats["objective"] = objective
        stats["lr_factor"] = lr_factor
        stats["policy_lr"] = optimizer.param_groups[0]["lr"]
        stats["flow_lr"] = flow_optimizer.param_groups[0]["lr"]
        stats["critic_lr"] = critic_optimizer.param_groups[0]["lr"]
        groups += he.shape[0]
        epoch_complete = groups % len(dataset) == 0
        if groups >= next_save or groups == args.groups or groups == he.shape[0] or epoch_complete:
            save_checkpoint(args.output, model, optimizer, groups, "rl", policy, critic_optimizer=critic_optimizer,
                            policy_objective=objective, flow_optimizer=flow_optimizer, scaler=scaler, run=run)
            next_save = groups + args.save_every
            if epoch_complete:
                epoch_number = groups // len(dataset)
                snapshot = save_epoch_snapshot(args.output, epoch_number)
                print(json.dumps({"stage": "rl", "event": "epoch_checkpoint_saved",
                                  "epoch": epoch_number, "step": groups,
                                  "file": str(snapshot)}), flush=True)
            print(json.dumps({"stage": "rl", "groups": groups, **stats}), flush=True)
        if groups >= target_groups or (deadline is not None and time.monotonic() >= deadline):
            break
    save_checkpoint(args.output, model, optimizer, groups, "rl", policy, critic_optimizer=critic_optimizer,
                            policy_objective=objective, flow_optimizer=flow_optimizer, scaler=scaler, run=run)
    print(json.dumps({"stage": "rl", "groups": groups, "target": target_groups, "file": str(args.output)}))


def render_prediction_rgb8(model, image, marker, noise, policy=None, *,
                           output_size=None, protect_policy_white=False):
    """Export RGB and optionally reject policy updates that newly clip a white channel."""
    def export(estimate):
        if estimate.shape != image.shape or not torch.isfinite(estimate).all():
            raise ValueError("Nonfinite or non-native model result")
        rgb = estimate[0].float().cpu().permute(1, 2, 0).clamp(-1, 1).numpy()
        rgb = np.rint((rgb + 1) * 127.5).astype(np.uint8)
        if output_size is not None and output_size != rgb.shape[:2][::-1]:
            rgb = np.asarray(Image.fromarray(rgb).resize(output_size, Image.Resampling.BILINEAR))
        return rgb

    if not protect_policy_white:
        return export(sample_rgb(model, image, marker, noise, policy))
    if policy is None:
        raise ValueError("--protect-policy-white requires an active policy checkpoint")
    guided, baseline = sample_policy_pair(model, image, marker, noise, policy)
    result, control = export(guided), export(baseline)
    newly_white = ((result == 255) & (control < 255)).any(axis=-1)
    return np.where(newly_white[..., None], control, result)


@torch.no_grad()
def infer(args):
    device = choose_device(args.device)
    model, policy, state = open_checkpoint(args.checkpoint, device, allow_legacy=True)
    if getattr(args, "use_ema", False):
        apply_model_ema(model, state)
    zero_action = (state.get("run") or {}).get("zero_action", False)
    del state
    disable_policy = getattr(args, "disable_policy", False)
    if disable_policy and policy is None:
        raise ValueError("--disable-policy requires a checkpoint with a policy")
    if disable_policy or zero_action:
        policy = None
    protect_policy_white = getattr(args, "protect_policy_white", False)
    model.eval()
    if policy is not None:
        policy.eval()
    cfg = model.cfg
    marker = torch.tensor([cfg.marker_id(args.marker)], device=device)
    with Image.open(args.image) as raw:
        source = raw.convert("RGB")
    native_size = source.size
    size = canonical_size(native_size, args.mpp if args.mpp is not None else cfg.pixel_size_um, cfg)
    scaled = source.resize(size, Image.Resampling.BILINEAR) if size != native_size else source
    rgb = np.asarray(scaled)
    downsample_factor = 2 ** (len(cfg.channel_mult) - 1)
    if rgb.shape[0] % downsample_factor or rgb.shape[1] % downsample_factor:
        raise ValueError(
            f"Full-image inference dimensions must be divisible by {downsample_factor}; "
            f"got {rgb.shape[1]}x{rgb.shape[0]}. Use native 1024x1024 benchmark images."
        )
    image = torch.from_numpy(rgb.copy()).permute(2,0,1).float() / 127.5 - 1
    image = image[None].to(device)
    noise = torch.randn(image.shape[1:], generator=torch.Generator().manual_seed(args.seed))[None].to(device)
    with precision(device, "fp32"):
        result = render_prediction_rgb8(model, image, marker, noise, policy, output_size=native_size,
                                        protect_policy_white=protect_policy_white)
    rendered = Image.fromarray(result)
    atomic_write(args.output, lambda stream: rendered.save(stream, format="PNG"))
    if args.maps:
        _, dab, _ = decompose(np.asarray(rendered), cfg, "IHC")
        atomic_write(args.maps, lambda stream: np.savez_compressed(stream, dab=dab))
    print(json.dumps({"marker":args.marker.upper(), "width":source.width, "height":source.height,
                      "rl":policy is not None, "protect_policy_white":protect_policy_white, "file":str(args.output)}))


def evaluate(args, cfg):
    with np.load(args.prediction, allow_pickle=False) as maps:
        estimated = maps["dab"]
    with Image.open(args.reference) as raw:
        _, true_dab, tissue = decompose(np.asarray(raw.convert("RGB")), cfg, "IHC")
    if estimated.shape != true_dab.shape or estimated.ndim != 2 or not np.isfinite(estimated).all():
        raise ValueError("The saved DAB and paired IHC must share coordinates, shape and finite values")
    tau = list(cfg.markers.values())[cfg.marker_id(args.marker)]
    region = cfg.region
    height, width = estimated.shape
    # Pad for the coarser reward scale; it is also divisible by `region`.
    pad = (0, -width % cfg.reward_region, 0, -height % cfg.reward_region)
    estimate, actual = (F.pad(torch.from_numpy(a.astype(np.float32))[None, None], pad) for a in (estimated, true_dab))
    seen = F.pad(torch.from_numpy(tissue)[None, None], pad)
    if not seen.any():
        raise ValueError("Reference contains no evaluable tissue")
    # Signed errors are averaged within each tissue region before taking
    # magnitudes, so these scores do not assume exact pixel registration.
    differences = torch.cat(((estimate > tau).float() - (actual > tau).float(),
                             estimate - actual), dim=1) * seen

    def phase_errors(window):
        counts = regional_average(seen.float(), window)
        errors = []
        for count, difference in zip(counts, regional_average(differences, window)):
            regional_error = (difference / count.clamp_min(1e-8)).abs()
            errors.append(regional_error.sum(dim=(0, 2, 3)) / (count > 0).sum())
        return torch.stack(errors).mean(0).tolist()

    support_error, amount_error = phase_errors(region)
    reward_support_error, reward_amount_error = phase_errors(cfg.reward_region)
    metrics = {
        "marker": args.marker.upper(), "threshold": tau, "region_px": region,
        "region_support_fraction_mae": support_error,
        "region_dab_mean_mae": amount_error,
        "reference_tissue_fraction": seen.float().sum().item() / (height * width),
        "reward_region_px": cfg.reward_region,
        "reward_region_support_fraction_mae": reward_support_error,
        "reward_region_dab_mean_mae": reward_amount_error,
    }
    if args.same_section:
        metrics["pixel_dab_mae"] = (estimate - actual).abs()[seen].mean().item()
        reference_positive = (actual > tau) & seen
        predicted_positive = (estimate > tau) & seen
        intersection = (reference_positive & predicted_positive).sum().item()
        union = (reference_positive | predicted_positive).sum().item()
        positive_count = reference_positive.sum().item() + predicted_positive.sum().item()
        metrics["pixel_dab_positive_mask_iou"] = float(intersection / union) if union else 1.0
        metrics["pixel_dab_positive_mask_dice"] = float(2 * intersection / positive_count) if positive_count else 1.0
        metrics["pixel_support_reward"] = terminal_reward(
            estimate, actual, seen, torch.tensor([[[[tau]]]]), cfg.reward_region, cfg.intensity_weight
        ).item()
    report = json.dumps(metrics, indent=2, allow_nan=False)
    if args.output:
        atomic_write(args.output, lambda stream: stream.write(report.encode()))
    print(report)
