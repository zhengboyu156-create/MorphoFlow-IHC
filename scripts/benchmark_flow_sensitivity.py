"""Measure counterfactual collection and frozen-flow approximation error."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time

import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.engine import open_checkpoint
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.trajectory import sample_full_path_counterfactual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional joint checkpoint for realistic weights")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be nonnegative and iterations positive")
    cfg = read_config(args.config)
    device = torch.device(args.device)
    torch.manual_seed(1234)
    if args.checkpoint:
        model, policy, _ = open_checkpoint(args.checkpoint, device)
        if policy is None:
            parser.error("checkpoint must contain a PPO policy")
        # Keep the checkpoint's model configuration and change only sampling.
        cfg = replace(model.cfg, policy_counterfactual_sampling=cfg.policy_counterfactual_sampling,
                      policy_counterfactual_estimator=cfg.policy_counterfactual_estimator,
                      policy_sensitivity_exact_probability=cfg.policy_sensitivity_exact_probability)
    else:
        model, policy = StainFlow(cfg).to(device), VelocityPolicy(cfg).to(device)
    model.eval().requires_grad_(False)
    policy.eval().requires_grad_(False)
    shape = (1, 3, cfg.crop, cfg.crop)
    he, reference, noise = (torch.rand(shape, device=device) * 2 - 1 for _ in range(3))
    marker = torch.zeros(1, device=device, dtype=torch.long)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def collect(mode, estimator, seed):
        model.cfg = replace(cfg, policy_counterfactual_sampling=mode,
                            policy_counterfactual_estimator=estimator)
        torch.manual_seed(seed)
        return sample_full_path_counterfactual(model, policy, he, marker, noise, reference)

    results, errors, scales = {}, [], []
    with torch.no_grad():
        for label, mode, estimator in (
            ("full_exact", "all", "exact"),
            ("uniform_exact", "uniform", "exact"),
            ("uniform_sensitivity", "uniform", "frozen_flow_cv"),
        ):
            times = []
            for index in range(args.warmup + args.iterations):
                sync()
                start = time.perf_counter()
                collect(mode, estimator, 3000 + index)
                sync()
                elapsed = time.perf_counter() - start
                if index >= args.warmup:
                    times.append(elapsed)
            results[label] = {"median_seconds": statistics.median(times)}
        # Compare the approximation to the exact selected step using identical
        # random actions. Diagnostic calls are outside the timed measurements.
        for index in range(args.iterations):
            exact = collect("uniform", "exact", 5000 + index)
            approx = collect("uniform", "frozen_flow_cv", 5000 + index)
            if exact[7].step != approx[7].step:
                raise RuntimeError("Selected steps do not match")
            errors.append((exact[4] - approx[4]).abs().mean().item())
            scales.append(exact[4].abs().mean().item())
    results["advantage_error"] = {
        "mean_absolute": statistics.mean(errors),
        "mean_exact_absolute": statistics.mean(scales),
        "relative_to_mean_exact_absolute": sum(errors) / max(sum(scales), 1e-12),
    }
    results["scope"] = "Synthetic inputs; PPO collection only. No optimizer or image-quality evaluation."
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
