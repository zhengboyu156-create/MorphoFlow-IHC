"""Check the local depth formula on training crops without running the generator."""
import argparse
import json
from pathlib import Path

import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.data import IHCCrops
from morphoflow_ihc.depth_ppo import depth_distance
from morphoflow_ihc.trajectory import reward_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/mist_her2_local_depth_ppo_pilot.json"))
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = read_config(args.config)
    if cfg.policy_reward_mode != "local_depth":
        parser.error("Expected a local_depth config")
    ds = IHCCrops(args.cache, cfg)
    if not 1 <= args.count <= len(ds):
        parser.error("count must be within training-cache size")
    rows = []
    for i in range(args.count):
        m, ref, he = ds[(i, 1234 + i)]
        marker = torch.tensor([m], device=args.device)
        depth, spatial, *_ = reward_reference(ref[None].to(args.device), cfg, marker,
                                              he=he[None].to(args.device))
        level = spatial.comparison_dab
        row = {"index": i, "confidence": spatial.confidence.mean().item(),
               "above_or_at_scale": int((depth.means >= 1).sum()),
               "windows": depth.means.numel()}
        for name, multiplier in (("under", .5), ("same", 1.), ("over", 1.5)):
            factor = level.new_tensor(multiplier, requires_grad=True)
            error = depth_distance(level * factor, depth).sum()
            gradient, = torch.autograd.grad(error, factor)
            if not (torch.isfinite(error) and torch.isfinite(gradient)):
                raise FloatingPointError(f"Nonfinite depth check at crop {i}")
            if multiplier == 1 and (error != 0 or gradient != 0):
                raise ValueError(f"Identity mismatch at crop {i}")
            if multiplier != 1 and level.any() and gradient * (multiplier - 1) <= 0:
                raise ValueError(f"Wrong depth gradient at crop {i}")
            row[name] = {"error": error.item(), "gradient": gradient.item()}
        moved = level.roll(cfg.region // 2, -1)
        row["shift_error"] = depth_distance(moved, depth).item()
        rows.append(row)
    print(json.dumps({"cache_index_sha256": ds.fingerprint, "crops": rows},
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
