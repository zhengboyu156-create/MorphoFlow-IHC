"""Estimate generator coefficients from shared U-Net gradient norms on training crops.

This is an offline calibration. It performs full differentiable endpoint
rollouts and can require substantial memory. It never updates the checkpoint.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.engine import open_checkpoint
from morphoflow_ihc.model import StainFlow
from morphoflow_ihc.spatial_dab import prepare_spatial_dab_target, spatial_dab_error
from morphoflow_ihc.trajectory import rgb_to_dab, sample_rgb
from scripts.calibrate_ppo_color_style import image


def gradient_norm(loss, parameters, *, retain_graph=False):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    norms = [g.detach().double().square().sum() for g in gradients if g is not None]
    if not norms:
        return 0.
    return float(torch.stack(norms).sum().sqrt())


def scales(records):
    if not records:
        raise ValueError("No gradient measurements")
    names = ("bridge", "spatial", "nce", "adversarial")
    if any(not math.isfinite(row[name]) or row[name] < 0 for row in records for name in names):
        raise ValueError("Gradient measurements must be finite and nonnegative")
    medians = {name: statistics.median(row[name] for row in records) for name in names}
    if any(not math.isfinite(x) or x <= 0 for x in medians.values()):
        raise ValueError("All median gradient norms must be finite and positive")
    return {name: medians["bridge"] / medians[name] for name in names[1:]}, medians


def measure(model, policy, he, reference, marker):
    cfg = model.cfg
    parameters = tuple(model.net.parameters())
    bridge, _, _ = model.bridge_loss(reference, he, marker, defer_diagnostics=True)
    bridge_norm = gradient_norm(bridge, parameters)
    generated = sample_rgb(model, he, marker, torch.randn_like(he), policy)
    with torch.no_grad():
        target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)
    spatial = spatial_dab_error(rgb_to_dab(generated, cfg, inward_gradient=cfg.stain_inward_gradient),
                                target).mean()
    nce = model.morphology_loss(he, generated, reference=reference)
    fake_logits = model.critic(generated, marker)
    if cfg.adversarial_objective != "non_saturating":
        raise ValueError("Calibration currently supports non_saturating adversarial loss")
    adversarial = torch.nn.functional.softplus(-fake_logits).mean()
    return dict(bridge=bridge_norm,
                spatial=gradient_norm(spatial, parameters, retain_graph=True),
                nce=gradient_norm(nce, parameters, retain_graph=True),
                adversarial=gradient_norm(adversarial, parameters))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output_config.exists() or args.report.exists():
        raise FileExistsError("Choose new output paths")
    cfg = read_config(args.config)
    source, old_policy, state = open_checkpoint(args.checkpoint, "cpu")
    # A state_dict can load successfully even when stain coordinates or policy
    # semantics differ. Reject these changes before using checkpoint actions.
    fields = ("flow_space", "stain_h", "stain_d", "stain_e", "markers")
    if old_policy is not None:
        fields += ("region", "ode_steps", "policy_control_space", "policy_field_mode",
                   "velocity_limit", "velocity_rms_floor", "policy_total_correction_budget",
                   "policy_stain_gamut_guard")
    mismatches = [name for name in fields if getattr(source.cfg, name) != getattr(cfg, name)]
    if mismatches:
        raise ValueError(f"Checkpoint and calibration config differ in {mismatches}")
    # Rebuild using the requested objective; strict loading rejects architecture changes.
    model = StainFlow(cfg).to(args.device)
    model.load_state_dict(source.state_dict(), strict=True)
    del source
    policy = old_policy
    model.eval().requires_grad_(False)
    model.net.requires_grad_(True)
    if policy is not None:
        policy.to(args.device).eval().requires_grad_(False)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if not rows or any(row.get("split") != "train" for row in rows):
        raise ValueError("Provide training-only crops")
    ids = [row["pair_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate pair_id")
    torch.manual_seed(args.seed)
    records = []
    for row in rows:
        he, ref = (image(args.manifest.parent / row[key]).to(args.device) for key in ("he", "reference"))
        if he.shape != ref.shape or he.shape[-2:] != (cfg.crop, cfg.crop):
            raise ValueError("Use matching training crops at the configured crop size")
        marker = torch.tensor([cfg.marker_id(row.get("marker", "HER2"))], device=args.device)
        records.append(measure(model, policy, he, ref, marker))
    weights, medians = scales(records)
    values = json.loads(args.config.read_text())
    values.update(flow_dab_spatial_weight=weights["spatial"], nce_weight=weights["nce"],
                  adversarial_weight=weights["adversarial"])
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    report = dict(method="ratio_of_median_shared_unet_gradient_norms", pairs=len(records),
                  checkpoint_sha256=digest.hexdigest(),
                  median_norms=medians, coefficients=weights, seed=args.seed,
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  note="Equalizes raw gradient norms before gradient alignment; does not prove quality gains.")
    args.output_config.write_text(json.dumps(values, indent=2) + "\n")
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
