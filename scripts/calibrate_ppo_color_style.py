"""Calibrate color scale from paired training rollout endpoints.

Input JSONL rows contain split, pair_id, he, reference, full and counterfactual.
Image paths are relative to the manifest. Endpoints must share input/noise and
differ only by the selected zeroed action. Use training crops only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
from types import SimpleNamespace

from PIL import Image
import torch

from morphoflow_ihc.color_style import prepare_color_style, color_style_error
from morphoflow_ihc.config import read_config
from morphoflow_ihc.trajectory import reward_reference, paired_expression_reward_components


def coefficient(base_changes, color_changes):
    if not base_changes or len(base_changes) != len(color_changes):
        raise ValueError("Need paired, nonempty distance changes")
    if not all(torch.isfinite(torch.tensor(x)).item() for x in base_changes + color_changes):
        raise ValueError("Nonfinite calibration distance")
    base = statistics.median(abs(x) for x in base_changes)
    color = statistics.median(abs(x) for x in color_changes)
    if base <= 0 or color <= 0:
        raise ValueError("Median absolute changes must be positive; collect informative pairs")
    return base / color, base, color


def image(path):
    with Image.open(path) as im:
        # PIL RGB bytes avoid an additional torchvision dependency.
        im = im.convert("RGB")
        data = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
        return data.reshape(im.height, im.width, 3).permute(2, 0, 1)[None].float() / 127.5 - 1


@torch.no_grad()
def measure(cfg, he, reference, full, counter, marker):
    model = SimpleNamespace(cfg=cfg)
    target = reward_reference(reference, cfg, marker, he=he)
    style = prepare_color_style(reference, cfg.tissue_od, cfg.reward_region)
    base, colors = [], []
    for endpoint in (full, counter):
        stats = paired_expression_reward_components(model, endpoint, reference, marker, prepared=target)
        distance = stats["dab_mass_distance"]
        if cfg.policy_dab_spatial_weight:
            distance = distance + cfg.policy_dab_spatial_weight * stats["dab_spatial_error"]
        base.append(distance.item())
        colors.append(color_style_error(endpoint, style)[0].item())
    return base[0] - base[1], colors[0] - colors[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if any(p.exists() for p in (args.output_config, args.report)):
        raise FileExistsError("Choose new output paths")
    cfg = read_config(args.config)
    if cfg.policy_reward_mode != "regional_mass":
        raise ValueError("Calibration requires regional_mass")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if any(row.get("split") != "train" for row in rows):
        raise ValueError("Only training pairs are allowed")
    ids = [row["pair_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate pair_id")
    changes = []
    for row in rows:
        imgs = [image(args.manifest.parent / row[key]) for key in ("he", "reference", "full", "counterfactual")]
        if any(x.shape != imgs[0].shape for x in imgs):
            raise ValueError("All images in a row must share geometry")
        marker = torch.tensor([cfg.marker_id(row.get("marker", "HER2"))])
        changes.append(measure(cfg, *imgs, marker))
    weight, base_scale, color_scale = coefficient([x[0] for x in changes], [x[1] for x in changes])
    values = json.loads(args.config.read_text())
    values["policy_color_style_weight"] = weight
    report = dict(method="ratio_of_median_absolute_counterfactual_distance_changes",
                  pairs=len(changes), base_scale=base_scale, color_scale=color_scale,
                  policy_color_style_weight=weight,
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  note="Equalizes typical distance changes on these training pairs; does not establish optimal quality.")
    args.output_config.write_text(json.dumps(values, indent=2) + "\n")
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
