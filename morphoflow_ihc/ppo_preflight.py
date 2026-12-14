"""Numerical screening rules for PPO activity preflights.

These rules classify diagnostic scope. They never train, mask, reject, or
modify a policy action, and a detected effect is not an efficacy claim.
"""

from __future__ import annotations

import math
import json
from pathlib import Path
from typing import Mapping


MIN_TRAIN_GROUPS_PER_SCREEN = 4_642
MIN_EVAL_PAIRS = 100
ACTION_ACTIVITY_WARNING_RATIO = 0.01
DEFAULT_MIN_REWARD_SPREAD = 1e-5

_OUTPUT_COMPARISONS = (
    "rgb01_vs_zero",
    "dab_vs_zero",
    "rgb01_vs_shuffle",
    "dab_vs_shuffle",
)


def load_pair_manifest(path: Path) -> list[dict]:
    """Load a JSON pair manifest and resolve relative image paths."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("pairs") if isinstance(payload, dict) else payload
    if not isinstance(entries, list) or not entries:
        raise ValueError("Pair manifest must contain a nonempty 'pairs' list")

    pairs = []
    seen = set()
    for row in entries:
        if not isinstance(row, dict):
            raise ValueError("Each pair manifest row must be an object")
        pair_id = str(row.get("pair_id", "")).strip()
        if not pair_id or pair_id in seen:
            raise ValueError("pair_id values must be nonempty and unique")
        seen.add(pair_id)
        resolved = {}
        for name in ("he_path", "reference_path"):
            raw = row.get(name)
            if not raw:
                raise ValueError(f"{name} is required for pair {pair_id}")
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = path.parent / candidate
            candidate = candidate.resolve()
            if not candidate.is_file():
                raise FileNotFoundError(f"{name} for {pair_id}: {candidate}")
            resolved[name] = candidate
        pairs.append({"pair_id": pair_id, **resolved})
    return sorted(pairs, key=lambda item: item["pair_id"])


def _finite_nonnegative(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def assess_ppo_activity_screen(
    *,
    training_groups: int,
    pair_count: int,
    action_activity_ratio_median: float | None,
    median_abs_reward_delta_vs_zero: float | None,
    median_abs_reward_delta_vs_shuffle: float | None,
    median_output_deltas: Mapping[str, float] | None,
    output_repeatability_p99: Mapping[str, float] | None,
    aa_reward_sd: float | None,
    min_reward_spread: float = DEFAULT_MIN_REWARD_SPREAD,
) -> dict:
    """Classify a frozen PPO screen without turning it into an efficacy gate."""
    if isinstance(training_groups, bool) or int(training_groups) != training_groups:
        raise ValueError("training_groups must be an integer")
    if isinstance(pair_count, bool) or int(pair_count) != pair_count:
        raise ValueError("pair_count must be an integer")
    training_groups = int(training_groups)
    pair_count = int(pair_count)
    if training_groups < 0 or pair_count < 0:
        raise ValueError("training_groups and pair_count must be nonnegative")

    base = {
        "training_groups": training_groups,
        "minimum_training_groups": MIN_TRAIN_GROUPS_PER_SCREEN,
        "pair_count": pair_count,
        "minimum_pair_count": MIN_EVAL_PAIRS,
        "activity_warning_ratio": ACTION_ACTIVITY_WARNING_RATIO,
        "efficacy_claim": False,
    }
    if training_groups < MIN_TRAIN_GROUPS_PER_SCREEN:
        return {**base, "status": "smoke_only_inconclusive",
                "reason": "minimum_cache_pass_not_completed"}
    if pair_count < MIN_EVAL_PAIRS:
        return {**base, "status": "insufficient_pairs_descriptive_only",
                "reason": "fewer_than_100_paired_images"}

    required_values = {
        "action_activity_ratio_median": action_activity_ratio_median,
        "median_abs_reward_delta_vs_zero": median_abs_reward_delta_vs_zero,
        "median_abs_reward_delta_vs_shuffle": median_abs_reward_delta_vs_shuffle,
        "aa_reward_sd": aa_reward_sd,
    }
    missing = [name for name, value in required_values.items() if value is None]
    if median_output_deltas is None or output_repeatability_p99 is None:
        missing.append("output_repeatability_metrics")
    else:
        missing.extend(name for name in _OUTPUT_COMPARISONS
                       if name not in median_output_deltas)
        missing.extend(f"repeatability_{name}" for name in ("rgb01", "dab")
                       if name not in output_repeatability_p99)
    if missing:
        return {**base, "status": "diagnostics_incomplete",
                "reason": "missing_required_metrics", "missing_metrics": missing}

    activity = _finite_nonnegative(
        "action_activity_ratio_median", action_activity_ratio_median)
    reward_zero = _finite_nonnegative(
        "median_abs_reward_delta_vs_zero", median_abs_reward_delta_vs_zero)
    reward_shuffle = _finite_nonnegative(
        "median_abs_reward_delta_vs_shuffle", median_abs_reward_delta_vs_shuffle)
    reward_noise = _finite_nonnegative("aa_reward_sd", aa_reward_sd)
    reward_floor = _finite_nonnegative("min_reward_spread", min_reward_spread)
    reward_threshold = max(reward_floor, 3.0 * reward_noise)
    output_values = {
        key: _finite_nonnegative(f"median_output_deltas[{key}]", median_output_deltas[key])
        for key in _OUTPUT_COMPARISONS
    }
    output_noise = {
        key: _finite_nonnegative(
            f"output_repeatability_p99[{key}]", output_repeatability_p99[key])
        for key in ("rgb01", "dab")
    }
    output_below_noise = all(
        output_values[comparison] <= output_noise[space]
        for comparison, space in (
            ("rgb01_vs_zero", "rgb01"),
            ("dab_vs_zero", "dab"),
            ("rgb01_vs_shuffle", "rgb01"),
            ("dab_vs_shuffle", "dab"),
        )
    )
    low_activity = activity < ACTION_ACTIVITY_WARNING_RATIO
    reward_below_floor = (
        reward_zero <= reward_threshold and reward_shuffle <= reward_threshold
    )
    near_zero = low_activity and reward_below_floor and output_below_noise
    return {
        **base,
        "status": ("no_measurable_effect_at_screening_horizon"
                   if near_zero else "not_jointly_near_zero_or_mixed"),
        "action_activity_ratio_median": activity,
        "median_abs_reward_delta_vs_zero": reward_zero,
        "median_abs_reward_delta_vs_shuffle": reward_shuffle,
        "aa_reward_sd": reward_noise,
        "reward_effect_threshold": reward_threshold,
        "median_output_deltas": output_values,
        "output_repeatability_p99": output_noise,
        "checks": {
            "low_action_activity": low_activity,
            "reward_deltas_within_floor": reward_below_floor,
            "output_deltas_within_repeatability": output_below_noise,
        },
    }
