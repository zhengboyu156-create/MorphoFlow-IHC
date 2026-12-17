"""Compare confidence estimators on a fixed sample of training-cache crops."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphoflow_ihc.config import read_config
from morphoflow_ihc.data import IHCCrops
from morphoflow_ihc.spatial_dab import prepare_spatial_dab_target
from morphoflow_ihc.trajectory import rgb_to_dab


@torch.no_grad()
def audit(cache, config, count, seed, device):
    cfg = read_config(config)
    dataset = IHCCrops(cache, cfg, maps_native_size=(1024, 1024))
    if not 1 <= count <= len(dataset):
        raise ValueError("Count must be between 1 and the training-cache size")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:count]
    rows = []
    for n, index in enumerate(indices.tolist()):
        marker, reference, he = dataset[(index, seed + n)]
        marker = torch.tensor([marker], device=device)
        reference, he = reference[None].to(device), he[None].to(device)
        dab = rgb_to_dab(reference, cfg)
        row = {}
        for mode in ("adjacent_peak", "separated_peak"):
            target = prepare_spatial_dab_target(
                he, reference, dab, replace(cfg, dab_alignment_confidence_mode=mode), marker
            )
            row[mode] = {
                "similarity": float(target.tile_similarity.mean()),
                "margin": float(target.tile_margin.mean()),
                "confidence": float(target.confidence.mean()),
                "fraction_above_0_5": float((target.confidence > 0.5).float().mean()),
                "boundary_mass": float(target.tile_boundary_mass.mean()),
            }
        rows.append(row)
    return {
        "scope": "training crops, descriptive only; no registration ground truth",
        "seed": seed, "count": count, "per_crop": rows,
        "mean": {mode: {key: sum(row[mode][key] for row in rows) / count
                        for key in rows[0][mode]}
                 for mode in ("adjacent_peak", "separated_peak")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(audit(args.cache, args.config, args.count, args.seed, args.device), indent=2))
