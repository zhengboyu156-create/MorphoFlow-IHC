"""Low-cost training-cache sensitivity check; no model training or test images."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from morphoflow_ihc.config import CONTOUR_METRICS, read_config
from morphoflow_ihc.data import IHCCrops
from morphoflow_ihc.spatial_dab import prepare_spatial_dab_target, spatial_dab_error
from morphoflow_ihc.trajectory import rgb_to_dab


def check(cache, config, count=4, seed=1234, device="cpu"):
    cfg = read_config(config)
    if cfg.spatial_dab_metric not in {"od_ridge_mass", *CONTOUR_METRICS} or cfg.dab_alignment_max_shift == 0:
        raise ValueError("Use the ridge-mass or contour profile with alignment enabled")
    dataset = IHCCrops(cache, cfg, maps_native_size=(1024, 1024))
    if not 1 <= count <= len(dataset):
        raise ValueError("Count must be within the training-cache size")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:count]
    rows = []
    for n, index in enumerate(indices.tolist()):
        marker, reference, he = dataset[(index, seed + n)]
        marker = torch.tensor([marker], device=device)
        reference, he = reference[None].to(device), he[None].to(device)
        with torch.no_grad():
            target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)
            # The target is already pooled 2x. Repeat to test exactly the
            # representation used by the objective without interpolation blur.
            exact = target.dab.repeat_interleave(2, -2).repeat_interleave(2, -1)
        row = {"confidence": float(target.confidence.mean()),
               "high_confidence_fraction": float((target.confidence >= 0.5).float().mean())}
        for name, factor in (("exact", 1.0), ("under", 0.4), ("over", 1.6)):
            multiplier = torch.tensor(factor, device=device, requires_grad=True)
            loss = spatial_dab_error(exact * multiplier, target).mean()
            grad, = torch.autograd.grad(loss, multiplier)
            if not torch.isfinite(loss) or not torch.isfinite(grad):
                raise FloatingPointError("Nonfinite loss or derivative")
            row[name] = {"loss": float(loss.detach()), "scale_gradient": float(grad)}
        flat = exact.mean(dim=(-2, -1), keepdim=True).expand_as(exact)
        row["flat_equal_mass_loss"] = float(spatial_dab_error(flat, target))
        rows.append(row)
    return {"scope": "training crops and synthetic perturbations; not generated image quality",
            "count": count, "seed": seed, "device": device, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(check(args.cache, args.config, args.count, args.seed, args.device), indent=2))
