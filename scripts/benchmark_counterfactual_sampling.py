"""Time PPO collection only with synthetic paired inputs and identical model weights."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time

import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.trajectory import sample_full_path_counterfactual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be nonnegative and iterations positive")
    cfg = read_config(args.config)
    device = torch.device(args.device)
    torch.manual_seed(1234)
    model = StainFlow(cfg).to(device).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).to(device).eval().requires_grad_(False)
    shape = (1, 3, cfg.crop, cfg.crop)
    he, reference, noise = (torch.rand(shape, device=device) * 2 - 1 for _ in range(3))
    marker = torch.zeros(1, device=device, dtype=torch.long)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    results = {}
    with torch.no_grad():
        for mode in ("all", "uniform", "cost_adaptive"):
            model.cfg = replace(cfg, policy_counterfactual_sampling=mode)
            # Adaptive history is held at its initial value for this timing.
            samples, steps = [], []
            for iteration in range(args.warmup + args.iterations):
                torch.manual_seed(2000 + iteration)
                sync()
                start = time.perf_counter()
                experience = sample_full_path_counterfactual(model, policy, he, marker, noise, reference)
                sync()
                elapsed = time.perf_counter() - start
                if iteration >= args.warmup:
                    samples.append(elapsed)
                    if mode != "all":
                        steps.append(experience[7].step)
            results[mode] = {"median_seconds": statistics.median(samples), "sampled_steps": steps}
    results["scope"] = "Synthetic PPO collection only, no optimizer or quality evaluation"
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
