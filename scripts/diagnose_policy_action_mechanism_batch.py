"""Batch mechanism screen for PPO actions on a frozen paired-image manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from diagnose_policy_action_mechanism import (  # noqa: E402
    render_mode,
    sha256,
    summarize_reference,
    tensor_image,
    to_rgb8,
)
from morphoflow_ihc.engine import choose_device, open_checkpoint  # noqa: E402
from morphoflow_ihc.ppo_preflight import (  # noqa: E402
    MIN_TRAIN_GROUPS_PER_SCREEN,
    assess_ppo_activity_screen,
    load_pair_manifest,
)
from morphoflow_ihc.trajectory import (  # noqa: E402
    prepare_paired_dab_targets,
    reference_tissue_mask,
    reward_reference,
)


def pair_seed(seed: int, pair_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{pair_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _median(values):
    return float(statistics.median([float(value) for value in values]))


def _p99(values):
    return float(np.quantile(np.asarray(values, dtype=np.float64), 0.99))


def _safe_name(pair_id: str) -> str:
    digest = hashlib.sha256(pair_id.encode("utf-8")).hexdigest()[:10]
    token = "".join(char if char.isalnum() else "_" for char in pair_id).strip("_")
    return f"{token[:80]}_{digest}"


def _compare(rgb_a, dab_a, rgb_b, dab_b):
    return {
        "rgb01_mae": float((rgb_a.float() - rgb_b.float()).abs().mean().item() / 2),
        "dab_mae": float((dab_a.float() - dab_b.float()).abs().mean().item()),
    }


@torch.no_grad()
def _run_pair(
    model,
    policy,
    pair: dict,
    *,
    device,
    seed: int,
    synthetic_amplitude: float,
    repeat_count: int,
    do_repeatability: bool,
    save_dir: Path | None,
):
    cfg = model.cfg
    he, _ = tensor_image(pair["he_path"], cfg, device)
    reference, _ = tensor_image(pair["reference_path"], cfg, device)
    if he.shape != reference.shape:
        raise ValueError(f"Canonical H&E/IHC shapes differ for {pair['pair_id']}")
    marker = torch.tensor([cfg.marker_id("HER2")], device=device)
    sample_seed = pair_seed(seed, pair["pair_id"])
    generator = torch.Generator().manual_seed(sample_seed)
    noise = torch.randn(he.shape[1:], generator=generator)[None].to(device)
    paired_targets = prepare_paired_dab_targets(
        reference, he, marker, cfg, need_spatial=bool(cfg.policy_dab_spatial_weight)
    )
    prepared = reward_reference(
        reference, cfg, marker, he=he, paired_targets=paired_targets
    )
    tissue_mask = reference_tissue_mask(reference, cfg)

    modes = ["policy_on", "zero", "shuffled"]
    if synthetic_amplitude > 0:
        modes.extend(["synthetic_positive", "synthetic_negative"])
    images, summaries, dab_maps, action_diagnostics = {}, {}, {}, {}
    for mode in modes:
        with torch.inference_mode():
            image, actions, norm_errors = render_mode(
                model, policy, he, marker, noise, mode, sample_seed, synthetic_amplitude
            )
        summary, dab = summarize_reference(
            model, image, reference, he, marker, paired_targets, prepared, tissue_mask
        )
        images[mode] = image.detach().float()
        summaries[mode] = summary
        dab_maps[mode] = dab.detach().float()
        action_diagnostics[mode] = {
            "per_step": actions,
            "shuffled_relative_l2_error_per_step": norm_errors,
        }
        if save_dir is not None:
            Image.fromarray(to_rgb8(image)).save(save_dir / f"{mode}.png")

    comparisons = {
        f"{mode}_vs_zero": _compare(
            images[mode], dab_maps[mode], images["zero"], dab_maps["zero"]
        )
        for mode in modes if mode != "zero"
    }
    comparisons["policy_on_vs_shuffled"] = _compare(
        images["policy_on"], dab_maps["policy_on"],
        images["shuffled"], dab_maps["shuffled"],
    )
    action_ratios = [
        step["raw_policy_mean"]["rms"] / max(float(cfg.action_std), 1e-12)
        for step in action_diagnostics["policy_on"]["per_step"]
    ]

    repeatability = []
    if do_repeatability:
        baseline_rgb = images["policy_on"]
        baseline_dab = dab_maps["policy_on"]
        baseline_reward = summaries["policy_on"]["reward"]
        for repeat_index in range(repeat_count):
            with torch.inference_mode():
                repeat_image, _, _ = render_mode(
                    model, policy, he, marker, noise, "policy_on",
                    sample_seed + 104729 * (repeat_index + 1), synthetic_amplitude
                )
            repeat_summary, repeat_dab = summarize_reference(
                model, repeat_image, reference, he, marker,
                paired_targets, prepared, tissue_mask
            )
            repeatability.append({
                "rgb01_mae": float(
                    (repeat_image.float() - baseline_rgb).abs().mean().item() / 2
                ),
                "dab_mae": float((repeat_dab.float() - baseline_dab).abs().mean().item()),
                "reward_delta": float(repeat_summary["reward"] - baseline_reward),
                "rgb8_changed_fraction": float(
                    np.any(to_rgb8(repeat_image) != to_rgb8(baseline_rgb), axis=-1).mean()
                ),
            })

    return {
        "pair_id": pair["pair_id"],
        "source_prefix": pair["pair_id"].split("/", 1)[0],
        "sample_seed": sample_seed,
        "he_sha256": sha256(pair["he_path"]),
        "reference_sha256": sha256(pair["reference_path"]),
        "action_activity_ratio_median": _median(action_ratios),
        "action_activity_ratios_per_step": action_ratios,
        "action_diagnostics": action_diagnostics,
        "results": summaries,
        "comparisons": comparisons,
        "repeatability": repeatability,
    }


def _screen_summary(records: list[dict], training_groups: int, min_reward_spread: float):
    activity = [
        value for row in records for value in row["action_activity_ratios_per_step"]
    ]
    reward_zero = [
        abs(row["results"]["policy_on"]["reward"] - row["results"]["zero"]["reward"])
        for row in records
    ]
    reward_shuffle = [
        abs(row["results"]["policy_on"]["reward"] - row["results"]["shuffled"]["reward"])
        for row in records
    ]
    output_deltas = {
        "rgb01_vs_zero": _median([
            row["comparisons"]["policy_on_vs_zero"]["rgb01_mae"] for row in records
        ]),
        "dab_vs_zero": _median([
            row["comparisons"]["policy_on_vs_zero"]["dab_mae"] for row in records
        ]),
        "rgb01_vs_shuffle": _median([
            row["comparisons"]["policy_on_vs_shuffled"]["rgb01_mae"] for row in records
        ]),
        "dab_vs_shuffle": _median([
            row["comparisons"]["policy_on_vs_shuffled"]["dab_mae"] for row in records
        ]),
    }
    aa = [item for row in records for item in row["repeatability"]]
    if aa:
        reward_deltas = [item["reward_delta"] for item in aa]
        aa_reward_sd = float(np.std(np.asarray(reward_deltas, dtype=np.float64), ddof=1)) if len(aa) > 1 else 0.0
        output_repeatability = {
            "rgb01": _p99([item["rgb01_mae"] for item in aa]),
            "dab": _p99([item["dab_mae"] for item in aa]),
            "rgb8_changed_fraction": _p99(
                [item["rgb8_changed_fraction"] for item in aa]
            ),
        }
    else:
        aa_reward_sd = None
        output_repeatability = None
    assessment = assess_ppo_activity_screen(
        training_groups=training_groups,
        pair_count=len(records),
        action_activity_ratio_median=_median(activity),
        median_abs_reward_delta_vs_zero=_median(reward_zero),
        median_abs_reward_delta_vs_shuffle=_median(reward_shuffle),
        median_output_deltas=output_deltas,
        output_repeatability_p99=output_repeatability,
        aa_reward_sd=aa_reward_sd,
        min_reward_spread=min_reward_spread,
    )
    return {
        "action_activity_ratio_median": _median(activity),
        "median_abs_reward_delta_vs_zero": _median(reward_zero),
        "median_abs_reward_delta_vs_shuffle": _median(reward_shuffle),
        "median_output_deltas": output_deltas,
        "repeatability_pair_count": len({row["pair_id"] for row in records if row["repeatability"]}),
        "repeatability_observation_count": len(aa),
        "aa_reward_sd": aa_reward_sd,
        "output_repeatability_p99": output_repeatability,
        "assessment": assessment,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True,
                        help="JSON with pairs: pair_id, he_path, reference_path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--synthetic-amplitude", type=float, default=0.1)
    parser.add_argument("--repeatability-pairs", type=int, default=5)
    parser.add_argument("--repeat-count", type=int, default=5)
    parser.add_argument("--save-first-images", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostics: {args.output}")
    if args.repeatability_pairs < 1 or args.repeat_count < 2:
        raise ValueError("Use at least one repeatability pair and two repeats")
    if args.save_first_images < 0:
        raise ValueError("save-first-images must be nonnegative")
    if args.synthetic_amplitude < 0 or args.synthetic_amplitude > 0.25:
        raise ValueError("Synthetic amplitude must lie in [0, 0.25]")
    pairs = load_pair_manifest(args.pair_manifest)

    device = choose_device(args.device)
    model, policy, checkpoint = open_checkpoint(args.checkpoint, device)
    if policy is None or checkpoint.get("stage") != "rl":
        raise ValueError("A joint PPO checkpoint is required")
    model.eval()
    policy.eval()
    if model.cfg.stain_palette_constraint:
        raise ValueError("This mechanism screen expects the locked no-palette profile")
    checkpoint_step = int(checkpoint["step"])
    training_groups_per_pass = MIN_TRAIN_GROUPS_PER_SCREEN

    args.output.mkdir(parents=True)
    image_root = args.output / "selected_images"
    image_root.mkdir()
    records = []
    started = time.monotonic()
    repeatability_limit = min(args.repeatability_pairs, len(pairs))
    for index, pair in enumerate(pairs):
        save_dir = None
        if index < args.save_first_images:
            save_dir = image_root / _safe_name(pair["pair_id"])
            save_dir.mkdir()
        record = _run_pair(
            model, policy, pair, device=device, seed=args.seed,
            synthetic_amplitude=args.synthetic_amplitude if index == 0 else 0.0,
            repeat_count=args.repeat_count,
            do_repeatability=index < repeatability_limit,
            save_dir=save_dir,
        )
        records.append(record)
        if (index + 1) % 4 == 0 or index + 1 == len(pairs):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            print(json.dumps({
                "pairs_done": index + 1,
                "pairs_total": len(pairs),
                "elapsed_seconds": round(time.monotonic() - started, 1),
            }), flush=True)

    training_groups = checkpoint_step
    summary = _screen_summary(
        records, training_groups, float(model.cfg.min_reward_spread)
    )
    first = records[0]
    synthetic_positive = first["results"].get("synthetic_positive")
    synthetic_negative = first["results"].get("synthetic_negative")
    synthetic_pass = bool(
        synthetic_positive and synthetic_negative
        and synthetic_positive["dab_mean_on_reference_tissue"]
            > first["results"]["zero"]["dab_mean_on_reference_tissue"]
            > synthetic_negative["dab_mean_on_reference_tissue"]
    )
    result = {
        "metadata": {
            "git_commit": __import__("subprocess").check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256(args.checkpoint),
            "checkpoint_step": checkpoint_step,
            "training_groups": training_groups,
            "training_groups_per_pass": training_groups_per_pass,
            "epoch_equivalent": training_groups / training_groups_per_pass,
            "config": vars(model.cfg),
            "config_sha256": hashlib.sha256(json.dumps(
                vars(model.cfg), sort_keys=True, separators=(",", ":")
            ).encode()).hexdigest(),
            "pair_manifest": str(args.pair_manifest.resolve()),
            "pair_manifest_sha256": sha256(args.pair_manifest),
            "pair_count": len(pairs),
            "pair_ids_sha256": hashlib.sha256(
                "\n".join(row["pair_id"] for row in pairs).encode()
            ).hexdigest(),
            "seed": args.seed,
            "repeatability_pairs_requested": args.repeatability_pairs,
            "repeat_count_per_pair": args.repeat_count,
            "saved_image_pair_ids": [row["pair_id"] for row in records[:args.save_first_images]],
            "synthetic_action_amplitude": args.synthetic_amplitude,
        },
        "screen_summary": summary,
        "synthetic_dab_direction_order_pass": synthetic_pass,
        "pairs": records,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (args.output / "diagnostics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (args.output / "per_pair.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "pair_id", "source_prefix", "sample_seed", "action_activity_ratio_median",
            "policy_on_reward", "zero_reward", "shuffled_reward",
            "policy_on_zero_rgb01_mae", "policy_on_zero_dab_mae",
            "policy_on_shuffle_rgb01_mae", "policy_on_shuffle_dab_mae",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({
                "pair_id": row["pair_id"],
                "source_prefix": row["source_prefix"],
                "sample_seed": row["sample_seed"],
                "action_activity_ratio_median": row["action_activity_ratio_median"],
                "policy_on_reward": row["results"]["policy_on"]["reward"],
                "zero_reward": row["results"]["zero"]["reward"],
                "shuffled_reward": row["results"]["shuffled"]["reward"],
                "policy_on_zero_rgb01_mae": row["comparisons"]["policy_on_vs_zero"]["rgb01_mae"],
                "policy_on_zero_dab_mae": row["comparisons"]["policy_on_vs_zero"]["dab_mae"],
                "policy_on_shuffle_rgb01_mae": row["comparisons"]["policy_on_vs_shuffled"]["rgb01_mae"],
                "policy_on_shuffle_dab_mae": row["comparisons"]["policy_on_vs_shuffled"]["dab_mae"],
            })
    print(json.dumps({
        "output": str(args.output.resolve()),
        "pair_count": len(records),
        "training_groups": training_groups,
        "epoch_equivalent": training_groups / training_groups_per_pass,
        "assessment": summary["assessment"],
        "synthetic_dab_direction_order_pass": synthetic_pass,
        "elapsed_seconds": result["elapsed_seconds"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
