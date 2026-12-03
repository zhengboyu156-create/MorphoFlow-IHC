import json

import numpy as np
import pytest

from scripts.build_multisource_pilot import make_caches
from scripts.diagnose_policy_step_interactions import print_completion
from scripts.verify_joint_local import compare_rows, membrane_scores, ordered_pairs, stripe_modes


def test_development_prefixes_are_reserved_and_prior_pairs_excluded(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "image.npz").write_bytes(b"shared payload")
    entries = [
        {"pair_id": f"p{n % 20:02d}/pair{n:04d}", "split": "train", "source_cohort": "official_train",
         "he_file": "image.npz", "ihc_file": "image.npz"}
        for n in range(4642)
    ]
    (source / "index.json").write_text(json.dumps({
        "format": 4, "settings": {}, "manifest_sha256": "source-sha", "entries": entries,
    }))
    excluded = {entry["pair_id"] for entry in entries[:160]}
    output = tmp_path / "pilot"

    make_caches(source, output, 128, 20261130, dev_prefixes=8, exclude_dev_ids=excluded)

    split, dev = ordered_pairs(output / "pilot_dev_cache", output / "pilot_split.json")
    train = json.loads((output / "pilot_train_cache" / "index.json").read_text())["entries"]
    prefixes = set(split["reserved_dev_prefixes"])
    assert len(prefixes) == 8
    assert len(dev) == 128
    assert {entry["pair_id"].split("/")[0] for entry in dev} == prefixes
    assert not prefixes.intersection(entry["pair_id"].split("/")[0] for entry in train)
    assert not excluded.intersection(entry["pair_id"] for entry in dev)


def test_membrane_scores_require_correct_location_and_count_missing_stain():
    roi = np.ones((24, 24), dtype=bool)
    membrane = np.zeros_like(roi)
    membrane[4:20, 8] = True
    shifted = np.roll(membrane, 2, axis=1)

    assert membrane_scores(membrane, membrane, roi, 0)["membrane_dice_exact"] == 1
    assert membrane_scores(shifted, membrane, roi, 1)["membrane_precision"] == 0
    assert membrane_scores(shifted, membrane, roi, 2)["membrane_recall"] == 1
    assert membrane_scores(np.zeros_like(roi), membrane, roi, 2)["membrane_recall"] == 0
    roi[:, 8] = False
    with pytest.raises(ValueError, match="within"):
        membrane_scores(shifted, membrane, roi, 2)


def test_paired_summary_keeps_membrane_results_from_annotated_subset():
    a = [{"pair_id": "p0/a", "membrane_recall": 0.75}, {"pair_id": "p1/b", "amount_mae_32": 2.0}]
    b = [{"pair_id": "p0/a", "membrane_recall": 0.5}, {"pair_id": "p1/b", "amount_mae_32": 1.0}]

    results = compare_rows({"new": a, "old": b}, "new", "old", 1234, ["p0", "p1"])
    assert results["membrane_recall"]["mean_delta"] == 0.25
    assert results["membrane_recall"]["prefixes"] == 1
    assert results["amount_mae_32"]["mean_delta"] == 1
    with pytest.raises(ValueError, match="aligned"):
        compare_rows({"new": a, "old": b[::-1]}, "new", "old", 1234, ["p0", "p1"])


def test_stripe_probe_is_sensitive_to_axis_and_period():
    row_signal = np.where(np.arange(96) % 8 < 4, 1.0, -1.0)
    stripe = np.broadcast_to(row_signal[:, None, None], (96, 96, 3))
    modes = stripe_modes(stripe)
    assert modes["rows_8"] > 0
    assert modes["rows_2"] == 0
    assert modes["columns_8"] == 0


def test_policy_interaction_diagnostic_completion_is_valid_json(capsys):
    print_completion("diagnostic-output", -0.125)

    assert json.loads(capsys.readouterr().out) == {
        "output": "diagnostic-output",
        "interaction_residual_mean": -0.125,
    }
