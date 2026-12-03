"""Enumerate all policy-on/off masks for the Euler steps of a fixed checkpoint."""

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphoflow_ihc.data import IHCCrops
from morphoflow_ihc.engine import CHECKPOINT_FORMAT, open_checkpoint
from morphoflow_ihc.trajectory import (
    paired_expression_reward,
    paired_expression_reward_components,
    paired_tissue_white_fraction,
    reward_reference,
    sample_policy_step_mask,
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def print_completion(output, interaction_residual_mean):
    print(json.dumps({
        "output": str(output),
        "interaction_residual_mean": interaction_residual_mean,
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True,
                        help="JSON with a pilot_dev_pair_ids list")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--max-pairs", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic output: {args.output}")
    device = torch.device(args.device)
    model, policy, state = open_checkpoint(args.checkpoint, device)
    if state.get("format") != CHECKPOINT_FORMAT or policy is None:
        raise ValueError("Expected a current-format checkpoint containing a policy")
    if model.cfg.policy_trajectory_mode not in {"counterfactual_time", "full_path_counterfactual"}:
        raise ValueError("The checkpoint must use a time-conditioned policy")
    cfg = model.cfg
    dataset = IHCCrops(args.cache, cfg)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    pair_ids = split.get("pilot_dev_pair_ids")
    if not isinstance(pair_ids, list) or not pair_ids or len(pair_ids) != len(set(pair_ids)):
        raise ValueError("The split must contain unique pilot_dev_pair_ids")
    pair_ids = sorted(pair_ids)
    if args.max_pairs is not None:
        if args.max_pairs < 1:
            raise ValueError("--max-pairs must be positive")
        pair_ids = pair_ids[:args.max_pairs]
    index_by_pair = {entry["pair_id"]: index for index, entry in enumerate(dataset.entries)}
    missing = sorted(set(pair_ids) - set(index_by_pair))
    if missing:
        raise ValueError(f"Split contains {len(missing)} pairs missing from the cache")

    steps = cfg.ode_steps
    masks = [tuple(bool(bits & (1 << step)) for step in range(steps))
             for bits in range(1 << steps)]
    marker = torch.tensor([cfg.marker_id("HER2")], device=device)
    rows = []
    deltas = {bits: [] for bits in range(1 << steps)}
    white_deltas = {bits: [] for bits in range(1 << steps)}
    fine_support_deltas = {bits: [] for bits in range(1 << steps)}
    for pair_index, pair_id in enumerate(pair_ids):
        digest = hashlib.sha256(f"{args.seed}:{pair_id}".encode()).digest()
        sample_seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
        _, reference, he = dataset[(index_by_pair[pair_id], sample_seed)]
        he, reference = he.unsqueeze(0).to(device), reference.unsqueeze(0).to(device)
        noise = torch.randn(he.shape, generator=torch.Generator().manual_seed(sample_seed)).to(device)
        coarse = reward_reference(reference, cfg, marker)
        fine = reward_reference(reference, cfg, marker, window=cfg.region)
        outputs = {}
        with torch.inference_mode():
            for bits, mask in enumerate(masks):
                generated = sample_policy_step_mask(model, policy, he, marker, noise, mask)
                outputs[bits] = {
                    "reward": paired_expression_reward(
                        model, generated, reference, marker, prepared=coarse
                    ).item(),
                    "fine_support": paired_expression_reward_components(
                        model, generated, reference, marker, prepared=fine
                    )["support_score"].item(),
                    "white_fraction": paired_tissue_white_fraction(
                        generated, reference, cfg
                    ).item(),
                }
        base = outputs[0]
        singles = [outputs[1 << step]["reward"] - base["reward"] for step in range(steps)]
        predicted_full = base["reward"] + sum(singles)
        interaction_residual = outputs[(1 << steps) - 1]["reward"] - predicted_full
        for bits, result in outputs.items():
            row = {
                "pair_id": pair_id,
                "source_prefix": pair_id.split("/", 1)[0],
                "crop_seed": sample_seed,
                "active_steps_bits": format(bits, f"0{steps}b"),
                "active_steps": ";".join(str(step) for step, active in enumerate(masks[bits]) if active),
                **result,
                "reward_delta_vs_all_off": result["reward"] - base["reward"],
                "fine_support_delta_vs_all_off": result["fine_support"] - base["fine_support"],
                "white_fraction_delta_vs_all_off": result["white_fraction"] - base["white_fraction"],
                "full_reward_interaction_residual": interaction_residual if bits == (1 << steps) - 1 else "",
            }
            rows.append(row)
            deltas[bits].append(row["reward_delta_vs_all_off"])
            fine_support_deltas[bits].append(row["fine_support_delta_vs_all_off"])
            white_deltas[bits].append(row["white_fraction_delta_vs_all_off"])
        if (pair_index + 1) % 16 == 0 or pair_index + 1 == len(pair_ids):
            print(json.dumps({"evaluated_pairs": pair_index + 1, "total": len(pair_ids)}), flush=True)

    args.output.mkdir(parents=True)
    with (args.output / "per_pair_step_masks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    full_bits = (1 << steps) - 1
    residuals = [float(row["full_reward_interaction_residual"])
                 for row in rows if row["full_reward_interaction_residual"] != ""]
    summary = {
        "checkpoint_sha256": sha256(args.checkpoint),
        "cache_fingerprint": dataset.fingerprint,
        "split_sha256": sha256(args.split),
        "seed": args.seed,
        "pair_count": len(pair_ids),
        "source_prefix_count": len({pair_id.split("/", 1)[0] for pair_id in pair_ids}),
        "ode_steps": steps,
        "mask_count": len(masks),
        "interpretation": "Full-minus-zero reward beyond the sum of singleton step effects; descriptive interaction, not an independent-source efficacy test.",
        "per_mask_mean_reward_delta_vs_all_off": {
            format(bits, f"0{steps}b"): statistics.fmean(values) for bits, values in deltas.items()
        },
        "per_mask_mean_fine_support_delta_vs_all_off": {
            format(bits, f"0{steps}b"): statistics.fmean(values) for bits, values in fine_support_deltas.items()
        },
        "per_mask_mean_white_fraction_delta_vs_all_off": {
            format(bits, f"0{steps}b"): statistics.fmean(values) for bits, values in white_deltas.items()
        },
        "single_step_reward_effects": [statistics.fmean(deltas[1 << step]) for step in range(steps)],
        "full_policy_reward_effect": statistics.fmean(deltas[full_bits]),
        "additive_prediction_mean": statistics.fmean(
            [deltas[0][index] + sum(deltas[1 << step][index] for step in range(steps))
             for index in range(len(pair_ids))]
        ),
        "full_reward_interaction_residual_mean": statistics.fmean(residuals),
        "full_reward_interaction_residual_abs_mean": statistics.fmean(abs(value) for value in residuals),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print_completion(args.output, summary["full_reward_interaction_residual_mean"])


if __name__ == "__main__":
    main()
