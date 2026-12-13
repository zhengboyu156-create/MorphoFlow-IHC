#!/usr/bin/env python3
"""Summarize logged training snapshots by epoch; this is not per-update data."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def records(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "flow_loss" in row and "epoch" in row and "groups" in row:
                yield row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", type=Path, default=[
        Path("training_initial.stdout.log"), Path("training_progress.log")
    ])
    parser.add_argument("--config", type=Path, default=Path("training_config.json"))
    parser.add_argument("--output", type=Path, default=Path("training_epoch_summary.csv"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    spatial_weight = float(cfg.get("flow_dab_spatial_weight", 0.0))

    by_step = {}
    for log in args.logs:
        for row in records(log):
            by_step[int(row["groups"])] = row
    by_epoch = defaultdict(list)
    for step, row in sorted(by_step.items()):
        by_epoch[int(row["epoch"])].append(row)

    fields = [
        "epoch", "logged_snapshot_count", "lr_factor_mean", "flow_loss_mean",
        "flow_local_dab_raw_mean", "flow_local_dab_weighted_mean",
        "cfm_base_loss_approx_mean", "nce_loss_mean", "critic_loss_mean",
        "adversarial_loss_mean", "ppo_reward_delta_mean",
        "ppo_reward_delta_positive_pct", "dab_alignment_confidence_mean",
        "dab_alignment_confident_fraction_mean", "dab_alignment_boundary_mass_mean",
        "logged_generator_update_skips", "logged_critic_update_skips",
        "logged_nonfinite_gradient_entries",
    ]
    def mean(rows, key):
        return fmean(float(row[key]) for row in rows if row.get(key) is not None)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch, rows in sorted(by_epoch.items()):
            deltas = [float(row["mean_minus_zero_reward"]) for row in rows
                      if row.get("mean_minus_zero_reward") is not None]
            writer.writerow({
                "epoch": epoch,
                "logged_snapshot_count": len(rows),
                "lr_factor_mean": f"{mean(rows, 'lr_factor'):.8f}",
                "flow_loss_mean": f"{mean(rows, 'flow_loss'):.8f}",
                "flow_local_dab_raw_mean": f"{mean(rows, 'flow_local_dab_loss'):.8f}",
                "flow_local_dab_weighted_mean": f"{spatial_weight * mean(rows, 'flow_local_dab_loss'):.8f}",
                "cfm_base_loss_approx_mean": f"{mean(rows, 'flow_loss') - spatial_weight * mean(rows, 'flow_local_dab_loss'):.8f}",
                "nce_loss_mean": f"{mean(rows, 'nce_loss'):.8f}",
                "critic_loss_mean": f"{mean(rows, 'critic_loss'):.8f}",
                "adversarial_loss_mean": f"{mean(rows, 'adversarial_loss'):.8f}",
                "ppo_reward_delta_mean": f"{fmean(deltas):.8f}" if deltas else "",
                "ppo_reward_delta_positive_pct": f"{100 * sum(value > 0 for value in deltas) / len(deltas):.4f}" if deltas else "",
                "dab_alignment_confidence_mean": f"{mean(rows, 'dab_alignment_confidence_mean'):.8f}",
                "dab_alignment_confident_fraction_mean": f"{mean(rows, 'dab_alignment_confident_fraction'):.8f}",
                "dab_alignment_boundary_mass_mean": f"{mean(rows, 'dab_alignment_boundary_mass_mean'):.8f}",
                "logged_generator_update_skips": sum(int(row.get("generator_update_skipped", 0)) for row in rows),
                "logged_critic_update_skips": sum(int(row.get("critic_update_skipped", 0)) for row in rows),
                "logged_nonfinite_gradient_entries": sum(int(row.get("generator_nonfinite_gradients", 0)) + int(row.get("critic_nonfinite_gradients", 0)) for row in rows),
            })


if __name__ == "__main__":
    main()
