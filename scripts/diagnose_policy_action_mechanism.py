"""Mechanism-only diagnostics for a joint Full-path PPO checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from morphoflow_ihc.config import Config
from morphoflow_ihc.engine import choose_device, open_checkpoint
from morphoflow_ihc.stains import canonical_size, decompose
from morphoflow_ihc.trajectory import (
    corrected_velocity,
    grid,
    policy_mean_action,
    prepare_paired_dab_targets,
    paired_expression_reward_components,
    reference_tissue_mask,
    rgb_to_dab,
    reward_reference,
)
from morphoflow_ihc.morphology import morphology_channels, morphology_weights
from morphoflow_ihc.ppo_preflight import (
    MIN_TRAIN_GROUPS_PER_SCREEN,
    assess_ppo_activity_screen,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_image(path: Path, cfg: Config, device: torch.device):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    size = canonical_size(rgb.size, cfg.pixel_size_um, cfg)
    if size != rgb.size:
        rgb = rgb.resize(size, Image.Resampling.BILINEAR)
    array = np.asarray(rgb)
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float().div(127.5).sub(1)
    return tensor.unsqueeze(0).to(device), array


def to_rgb8(image: torch.Tensor) -> np.ndarray:
    if image.ndim != 4 or image.shape[0] != 1 or not torch.isfinite(image).all():
        raise ValueError("Expected one finite BCHW image")
    return np.rint((image[0].float().cpu().permute(1, 2, 0).clamp(-1, 1).numpy() + 1) * 127.5).astype(np.uint8)


def stats(values: torch.Tensor) -> dict:
    flat = values.detach().float().flatten()
    absolute = flat.abs()
    quantiles = torch.quantile(absolute, torch.tensor([0.5, 0.9, 0.99, 1.0], device=flat.device))
    return {
        "mean": float(flat.mean().item()),
        "std": float(flat.std(unbiased=False).item()),
        "rms": float(flat.square().mean().sqrt().item()),
        "abs_q50": float(quantiles[0].item()),
        "abs_q90": float(quantiles[1].item()),
        "abs_q99": float(quantiles[2].item()),
        "abs_max": float(quantiles[3].item()),
        "nonzero_fraction": float((flat != 0).float().mean().item()),
        "tanh_rms": float(flat.tanh().square().mean().sqrt().item()),
    }


def render_mode(model, policy, he, marker, noise, mode, seed, synthetic_amplitude):
    cfg = model.cfg
    times = grid(model, noise)
    structure = morphology_channels(he, cfg, "HE")
    weights = morphology_weights(
        structure,
        tuple((side + 3) // 4 for side in structure.shape[-2:]),
    )
    state = model.initial_state(he, noise)
    action_rows = []
    shuffle_norm_errors = []
    for step in range(cfg.ode_steps):
        base = model.velocity(times[step], state, he, marker)
        if mode == "zero":
            mean = None
            action = torch.zeros((he.shape[0], 1, *weights.shape[-2:]), device=he.device)
        else:
            observation = policy.observation(he, state, base, weights, times[step])
            mean = policy_mean_action(policy, observation, cfg)
            if mode == "policy_on":
                action = mean
            elif mode == "shuffled":
                generator = torch.Generator(device=mean.device).manual_seed(seed + 7919 * (step + 1))
                permutation = torch.randperm(mean.numel(), device=mean.device, generator=generator)
                action = mean.reshape(-1).index_select(0, permutation).reshape_as(mean)
                denom = mean.norm().clamp_min(1e-12)
                shuffle_norm_errors.append(float(((action.norm() - mean.norm()).abs() / denom).item()))
            elif mode == "synthetic_positive":
                action = torch.full_like(mean, synthetic_amplitude)
            elif mode == "synthetic_negative":
                action = torch.full_like(mean, -synthetic_amplitude)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            action_rows.append({
                "step": step,
                "raw_policy_mean": stats(mean),
                "applied_action": stats(action),
            })
        dt = times[step + 1] - times[step]
        velocity = corrected_velocity(model, base, action, state=state, dt=dt)
        if mode != "zero":
            correction = velocity - base
            action_rows[-1]["velocity_correction_rms"] = float(correction.square().mean().sqrt().item())
            action_rows[-1]["base_velocity_rms"] = float(base.square().mean().sqrt().item())
        state = state + dt * velocity
    return model.render_state(state), action_rows, shuffle_norm_errors


@torch.no_grad()
def summarize_reference(model, generated, reference, he, marker, paired_targets, prepared, tissue_mask):
    dab = rgb_to_dab(generated, model.cfg)
    components = paired_expression_reward_components(
        model, generated, reference, marker, prepared=prepared, he=he, estimated_dab=dab
    )
    result = {key: float(value.float().mean().item()) for key, value in components.items()
              if torch.is_tensor(value)}
    result["dab_mean_on_reference_tissue"] = float(
        (dab * tissue_mask).sum().item() / tissue_mask.sum().clamp_min(1).item()
    )
    result["dab_mean_absolute"] = float(dab.abs().mean().item())
    return result, dab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prior-checkpoint", type=Path, required=True,
                        help="Immediately previous PPO checkpoint for parameter-delta audit")
    parser.add_argument("--he", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--repeat-policy-on-image", type=Path)
    parser.add_argument("--synthetic-amplitude", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostics: {args.output}")
    if not (0 < args.synthetic_amplitude <= 0.25):
        raise ValueError("Synthetic amplitude must lie in (0, 0.25]")
    for path in (args.checkpoint, args.prior_checkpoint, args.he, args.reference):
        if not path.is_file():
            raise FileNotFoundError(path)

    device = choose_device(args.device)
    model, policy, checkpoint = open_checkpoint(args.checkpoint, device)
    if policy is None or checkpoint.get("stage") != "rl":
        raise ValueError("A joint PPO checkpoint is required")
    model.eval()
    policy.eval()
    if model.cfg.stain_palette_constraint:
        raise ValueError("This mechanism screen expects the locked no-palette profile")
    he, he_rgb = tensor_image(args.he, model.cfg, device)
    reference, reference_rgb = tensor_image(args.reference, model.cfg, device)
    if he.shape != reference.shape:
        raise ValueError("H&E and IHC inputs must have identical canonical dimensions")
    marker = torch.tensor([model.cfg.marker_id("HER2")], device=device)
    noise_generator = torch.Generator().manual_seed(args.seed)
    noise = torch.randn(he.shape[1:], generator=noise_generator)[None].to(device)
    paired_targets = prepare_paired_dab_targets(
        reference, he, marker, model.cfg, need_spatial=bool(model.cfg.policy_dab_spatial_weight)
    )
    prepared = reward_reference(
        reference, model.cfg, marker, he=he, paired_targets=paired_targets
    )
    tissue_mask = reference_tissue_mask(reference, model.cfg)

    args.output.mkdir(parents=True)
    modes = ("policy_on", "zero", "shuffled", "synthetic_positive", "synthetic_negative")
    generated = {}
    action_diagnostics = {}
    for mode in modes:
        with torch.inference_mode():
            image, actions, norm_errors = render_mode(
                model, policy, he, marker, noise, mode, args.seed, args.synthetic_amplitude
            )
        rgb8 = to_rgb8(image)
        Image.fromarray(rgb8).save(args.output / f"{mode}.png")
        summary, dab = summarize_reference(
            model, image, reference, he, marker, paired_targets, prepared, tissue_mask
        )
        np.savez_compressed(args.output / f"{mode}_dab.npz",
                            dab=dab[0, 0].float().cpu().numpy())
        generated[mode] = {
            "rgb": image.detach().float(),
            "rgb8": rgb8,
            "summary": summary,
        }
        action_diagnostics[mode] = {
            "per_step": actions,
            "shuffled_relative_l2_error_per_step": norm_errors,
        }

    baseline = generated["zero"]
    comparisons = {}
    for mode in modes:
        current = generated[mode]
        comparisons[f"{mode}_minus_zero"] = {
            "rgb01_mae": float((current["rgb"] - baseline["rgb"]).abs().mean().item() / 2),
            "dab_mae": float(
                (rgb_to_dab(current["rgb"], model.cfg) -
                 rgb_to_dab(baseline["rgb"], model.cfg)).abs().mean().item()
            ),
        }
    prior = torch.load(args.prior_checkpoint, map_location="cpu", weights_only=False)
    prior_policy = prior.get("policy")
    current_state = policy.state_dict()
    if prior.get("config") != checkpoint.get("config") or prior_policy is None:
        raise ValueError("Prior checkpoint must use the identical config and contain a policy")
    sq_delta = 0.0
    sq_prior = 0.0
    changed_tensors = 0
    for key, value in current_state.items():
        before = prior_policy[key].float()
        after = value.detach().cpu().float()
        delta = after - before
        sq_delta += float(delta.double().square().sum().item())
        sq_prior += float(before.double().square().sum().item())
        changed_tensors += int(torch.count_nonzero(delta).item() > 0)
    repeat_path = args.repeat_policy_on_image
    repeat_rgb_metrics = None
    if repeat_path is not None:
        if not repeat_path.is_file():
            raise FileNotFoundError(repeat_path)
        reference_repeat = np.asarray(Image.open(repeat_path).convert("RGB"), dtype=np.int16)
        repeated = generated["policy_on"]["rgb8"].astype(np.int16)
        difference = np.abs(repeated - reference_repeat)
        repeat_rgb_metrics = {
            "rgb8_mae": float(difference.mean() / 255),
            "rgb8_max_abs": int(difference.max()),
            "changed_pixel_fraction": float(np.any(difference != 0, axis=-1).mean()),
        }

    ref_tissue = np.asarray(decompose(reference_rgb, model.cfg, "IHC")[2], dtype=bool)
    checkpoint_step = int(checkpoint["step"])
    action_ratios = [
        row["raw_policy_mean"]["rms"] / max(float(model.cfg.action_std), 1e-12)
        for row in action_diagnostics["policy_on"]["per_step"]
    ]
    screen_assessment = assess_ppo_activity_screen(
        training_groups=checkpoint_step,
        pair_count=1,
        action_activity_ratio_median=(
            float(np.median(action_ratios)) if action_ratios else None
        ),
        median_abs_reward_delta_vs_zero=None,
        median_abs_reward_delta_vs_shuffle=None,
        median_output_deltas=None,
        output_repeatability_p99=None,
        aa_reward_sd=None,
        min_reward_spread=float(model.cfg.min_reward_spread),
    )
    metrics = {
        "metadata": {
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256(args.checkpoint),
            "checkpoint_step": checkpoint_step,
            "training_groups": checkpoint_step,
            "training_groups_per_screen_pass": MIN_TRAIN_GROUPS_PER_SCREEN,
            "epoch_equivalent": checkpoint_step / MIN_TRAIN_GROUPS_PER_SCREEN,
            "prior_checkpoint_sha256": sha256(args.prior_checkpoint),
            "prior_checkpoint_step": int(prior.get("step", -1)),
            "config": vars(model.cfg),
            "config_sha256": hashlib.sha256(json.dumps(
                vars(model.cfg), sort_keys=True, separators=(",", ":")
            ).encode()).hexdigest(),
            "he_path": str(args.he.resolve()),
            "he_sha256": sha256(args.he),
            "reference_path": str(args.reference.resolve()),
            "reference_sha256": sha256(args.reference),
            "noise_seed": args.seed,
            "synthetic_action_amplitude": args.synthetic_amplitude,
            "euler_steps": model.cfg.ode_steps,
        },
        "screen_assessment": {
            **screen_assessment,
            "action_activity_ratio_median": (
                float(np.median(action_ratios)) if action_ratios else None
            ),
            "scope": "single_pair_mechanism_diagnostic",
        },
        "action_diagnostics": action_diagnostics,
        "comparisons_to_zero": comparisons,
        "policy_parameter_change": {
            "l2_delta": sq_delta ** 0.5,
            "relative_l2_delta": (sq_delta / max(sq_prior, 1e-30)) ** 0.5,
            "changed_tensor_count": changed_tensors,
            "tensor_count": len(current_state),
        },
        "repeat_rgb8_error_vs_cli_policy_on": repeat_rgb_metrics,
        "reference_tissue_fraction": float(ref_tissue.mean()),
        "results": {name: item["summary"] for name, item in generated.items()},
        "synthetic_dab_direction_order_pass": (
            generated["synthetic_positive"]["summary"]["dab_mean_on_reference_tissue"]
            > generated["zero"]["summary"]["dab_mean_on_reference_tissue"]
            > generated["synthetic_negative"]["summary"]["dab_mean_on_reference_tissue"]
        ),
    }
    (args.output / "diagnostics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output": str(args.output.resolve()),
        "policy_on_vs_zero_rgb01_mae": comparisons["policy_on_minus_zero"]["rgb01_mae"],
        "policy_on_vs_zero_dab_mae": comparisons["policy_on_minus_zero"]["dab_mae"],
        "synthetic_dab_direction_order_pass": metrics["synthetic_dab_direction_order_pass"],
        "relative_policy_parameter_delta": metrics["policy_parameter_change"]["relative_l2_delta"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()







