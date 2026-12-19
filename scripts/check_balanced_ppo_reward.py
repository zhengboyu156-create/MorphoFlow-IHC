"""Probe regional reward on training-reference intensity perturbations."""
import argparse
import json
from pathlib import Path

import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.data import IHCCrops
from morphoflow_ihc.trajectory import rgb_to_dab, overlapping_average, _regional_mass_statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = read_config(args.config)
    ds = IHCCrops(args.cache, cfg, maps_native_size=(1024, 1024))
    if not 1 <= args.count <= len(ds):
        parser.error("count must be within training-cache size")
    rows = []
    for i in range(args.count):
        marker, ref, _ = ds[(i, 1234 + i)]
        dab = rgb_to_dab(ref[None].to(args.device), cfg)
        scale = dab.new_tensor([list(cfg.markers.values())[marker]]).view(1, 1, 1, 1)
        area = overlapping_average(torch.ones_like(dab), cfg.reward_region)[0]
        target = overlapping_average(dab, cfg.reward_region)[0] / area
        row = {}
        for name, value in (("under", .6), ("exact", 1.), ("over", 1.4)):
            factor = dab.new_tensor(value, requires_grad=True)
            pred = overlapping_average(dab * factor, cfg.reward_region)[0] / area
            dist, _ = _regional_mass_statistics(
                [pred], [target], [area], scale,
                cfg.policy_mass_balance, cfg.policy_underestimate_weight)
            grad, = torch.autograd.grad(dist.sum(), factor)
            row[name] = dict(distance=float(dist.detach()), scale_gradient=float(grad))
        rows.append(row)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
