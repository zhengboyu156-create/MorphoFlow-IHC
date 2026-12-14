import pytest

from morphoflow_ihc.ppo_preflight import (
    ACTION_ACTIVITY_WARNING_RATIO,
    MIN_EVAL_PAIRS,
    MIN_TRAIN_GROUPS_PER_SCREEN,
    assess_ppo_activity_screen,
    load_pair_manifest,
)


def assess(**overrides):
    values = {
        "training_groups": MIN_TRAIN_GROUPS_PER_SCREEN,
        "pair_count": MIN_EVAL_PAIRS,
        "action_activity_ratio_median": 0.005,
        "median_abs_reward_delta_vs_zero": 2e-6,
        "median_abs_reward_delta_vs_shuffle": 3e-6,
        "median_output_deltas": {
            "rgb01_vs_zero": 0.0,
            "dab_vs_zero": 0.0,
            "rgb01_vs_shuffle": 0.0,
            "dab_vs_shuffle": 0.0,
        },
        "output_repeatability_p99": {"rgb01": 0.0, "dab": 0.0},
        "aa_reward_sd": 0.0,
    }
    values.update(overrides)
    return assess_ppo_activity_screen(**values)


def test_five_step_checkpoint_is_smoke_only_even_with_tiny_action():
    result = assess(training_groups=5, pair_count=1)
    assert result["status"] == "smoke_only_inconclusive"
    assert result["efficacy_claim"] is False


def test_one_cache_pass_and_low_effect_gets_bounded_label():
    result = assess()
    assert result["status"] == "no_measurable_effect_at_screening_horizon"
    assert result["checks"] == {
        "low_action_activity": True,
        "reward_deltas_within_floor": True,
        "output_deltas_within_repeatability": True,
    }
    assert result["efficacy_claim"] is False


def test_small_evaluation_set_is_descriptive_only():
    result = assess(pair_count=MIN_EVAL_PAIRS - 1)
    assert result["status"] == "insufficient_pairs_descriptive_only"


@pytest.mark.parametrize(
    "overrides",
    [
        {"action_activity_ratio_median": ACTION_ACTIVITY_WARNING_RATIO},
        {"median_abs_reward_delta_vs_zero": 1.1e-5},
        {
            "median_output_deltas": {
                "rgb01_vs_zero": 1e-7,
                "dab_vs_zero": 0.0,
                "rgb01_vs_shuffle": 0.0,
                "dab_vs_shuffle": 0.0,
            }
        },
    ],
)
def test_any_effect_above_a_frozen_floor_avoids_near_zero_label(overrides):
    result = assess(**overrides)
    assert result["status"] == "not_jointly_near_zero_or_mixed"


def test_missing_repeatability_metrics_are_not_silently_passed():
    result = assess(output_repeatability_p99=None)
    assert result["status"] == "diagnostics_incomplete"
    assert result["efficacy_claim"] is False


def test_nonfinite_measurements_are_rejected():
    with pytest.raises(ValueError, match="finite and nonnegative"):
        assess(action_activity_ratio_median=float("nan"))


def test_pair_manifest_resolves_relative_paths_and_sorts_ids(tmp_path):
    (tmp_path / "he1.png").write_bytes(b"he")
    (tmp_path / "ihc1.png").write_bytes(b"ihc")
    (tmp_path / "he2.png").write_bytes(b"he")
    (tmp_path / "ihc2.png").write_bytes(b"ihc")
    manifest = tmp_path / "pairs.json"
    manifest.write_text(
        '{"pairs":['
        '{"pair_id":"b/2","he_path":"he2.png","reference_path":"ihc2.png"},'
        '{"pair_id":"a/1","he_path":"he1.png","reference_path":"ihc1.png"}'
        ']}',
        encoding="utf-8",
    )
    pairs = load_pair_manifest(manifest)
    assert [row["pair_id"] for row in pairs] == ["a/1", "b/2"]
    assert pairs[0]["he_path"] == (tmp_path / "he1.png").resolve()


def test_pair_manifest_rejects_duplicate_ids_and_missing_images(tmp_path):
    (tmp_path / "he.png").write_bytes(b"he")
    (tmp_path / "ihc.png").write_bytes(b"ihc")
    manifest = tmp_path / "pairs.json"
    manifest.write_text(
        '{"pairs":['
        '{"pair_id":"a/1","he_path":"he.png","reference_path":"ihc.png"},'
        '{"pair_id":"a/1","he_path":"he.png","reference_path":"ihc.png"}'
        ']}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unique"):
        load_pair_manifest(manifest)
    manifest.write_text(
        '{"pairs":[{"pair_id":"a/1","he_path":"missing.png","reference_path":"missing.png"}]}',
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="he_path"):
        load_pair_manifest(manifest)
