from argparse import Namespace
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from morphoflow_ihc import maps_protocol
from morphoflow_ihc.config import Config
from morphoflow_ihc.data import IHCCrops, _manifest_rows, cache_settings, prepare, sha256
from morphoflow_ihc.engine import maps_40_10_lr_factor
from scripts import evaluate_maps as maps


def test_official_exclusion_keeps_remaining_cohort_and_seed(tmp_path):
    cfg = Config(markers={"HER2": 0.35})
    args = Namespace(dev_cache=None, split=None, official_root=tmp_path, exclude_pairs=None)
    full, provenance = maps.cohort(args, cfg)
    assert provenance["matched_stem_sha256"] == maps_protocol.TEST_STEM_SHA256
    removed, kept = full[0][0], full[1][0]
    args.exclude_pairs = tmp_path / "exclude.json"
    args.exclude_pairs.write_text(json.dumps([removed]))
    subset, provenance = maps.cohort(args, cfg)
    assert len(subset) == 999
    assert subset[0][0] == kept
    assert provenance["excluded_pairs"] == [removed]
    assert maps.image_seed(1234, kept, official=True) != maps.image_seed(1234, removed, official=True)
    assert maps.image_seed(1234, kept, official=False) == 1234


def test_maps_training_and_epoch_50_checkpoint_contract():
    cfg = Config(markers={"HER2": 0.35})
    args = Namespace(seed=1234, batch=1, epochs=50, amp="fp32")
    rows = _manifest_rows(maps_protocol.MANIFEST, cfg)
    entries = {r["pair_id"]: r for r in rows if r["source_cohort"] == "official_train"}
    dataset = SimpleNamespace(entries=list(entries.values()), manifest_sha256=sha256(maps_protocol.MANIFEST))
    run = maps_protocol.training_provenance(args, cfg, dataset)
    run.update(seed=1234, batch=1, epochs=50, decay_epochs=10, amp="torch.float32",
               schedule="joint_flow_ppo_each_batch_v1")
    state = {"stage": "rl", "step": 50 * 4642, "run": run}
    maps_protocol.require_final_checkpoint(state, cfg)
    with pytest.raises(ValueError, match="epoch-50"):
        maps_protocol.require_final_checkpoint(state | {"step": 49 * 4642}, cfg)
    dataset.entries.pop()
    with pytest.raises(ValueError, match="4,642"):
        maps_protocol.training_provenance(args, cfg, dataset)
    for epoch in range(50):
        assert maps_40_10_lr_factor(epoch) == 1 - max(0, epoch + 1 - 40) / 11


def test_maps_source_holdout_separates_prefixes_and_binds_old_and_new_checkpoints(tmp_path):
    cfg = Config(markers={"HER2": 0.35})
    path = tmp_path / "source_split.json"
    maps_protocol.write_source_holdout(path, 16, 20261202)
    split = maps_protocol.read_source_holdout(path, cfg)
    assert len(split.prefixes) == 16
    assert {maps_protocol.source_prefix(key) for key in split.test_ids} == set(split.prefixes)
    assert {maps_protocol.source_prefix(key) for key in split.train_ids}.isdisjoint(split.prefixes)
    args = Namespace(seed=1234, batch=1, epochs=50, amp="fp32", dev_cache=None,
                     split=None, official_root=tmp_path, exclude_pairs=None)
    dataset = SimpleNamespace(entries=[{"pair_id": key, "source_cohort": "official_train"} for key in split.train_ids],
                              manifest_sha256=sha256(maps_protocol.MANIFEST),
                              maps_source_holdout_sha256=split.digest)
    run = maps_protocol.training_provenance(args, cfg, dataset, split)
    run.update(seed=1234, batch=1, epochs=50, decay_epochs=10, amp="torch.float32",
               schedule="joint_flow_ppo_each_batch_v1")
    checkpoint = {"run": run, "stage": "rl", "step": 50 * len(split.train_ids)}
    maps_protocol.require_final_checkpoint(checkpoint, cfg, source_holdout=split)
    with pytest.raises(ValueError, match="epoch-50"):
        maps_protocol.require_final_checkpoint(checkpoint, cfg)
    rows, result = maps.cohort(args, cfg, run, split)
    assert {row[0] for row in rows} == split.test_ids
    assert result["cohort"] == "maps_source_holdout"
    with pytest.raises(ValueError, match="same source holdout"):
        maps.cohort(args, cfg, {}, split)
    with pytest.raises(ValueError, match="same source holdout"):
        maps.cohort(args, cfg, run)


def test_source_holdout_preparation_never_reads_the_reserved_training_images(tmp_path):
    manifest = tmp_path / "manifest.csv"
    rows = []
    for prefix, filename in (("fit", "a.png"), ("held", "b.png")):
        for modality in ("trainA", "trainB", "valA", "valB"):
            size, digest = 0, ""
            if prefix == "fit" and modality.startswith("train"):
                path = tmp_path / modality / prefix / filename
                path.parent.mkdir(parents=True)
                Image.new("RGB", (32, 32)).save(path)
                size, digest = path.stat().st_size, sha256(path)
            rows.append((modality, prefix, filename if modality.startswith("train") else "test.png",
                         size, digest))
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "source_prefix", "filename", "bytes", "sha256"))
        writer.writerows(rows)
    holdout = maps_protocol.SourceHoldout("split-hash", ("held",),
                                         frozenset({"fit/a.png"}), frozenset({"held/test.png"}))
    cache = tmp_path / "cache"
    assert prepare(manifest, cache, Config(markers={"HER2": 0.35}), source_holdout=holdout) == 1
    index = json.loads((cache / "index.json").read_text())
    assert index["maps_source_holdout_sha256"] == holdout.digest
    assert index["split_assignments"] == {"fit/a.png": "train", "held/test.png": "test"}
    assert [entry["pair_id"] for entry in index["entries"]] == ["fit/a.png"]


def test_maps_paired_horizontal_flip_is_shared_and_resume_deterministic(tmp_path):
    cfg = Config(markers={"HER2": 0.35}, crop=32, overlap=8)
    he = np.broadcast_to(np.arange(64, dtype=np.uint8)[None, :, None], (64, 64, 3))
    np.savez(tmp_path / "he.npz", rgb=he)
    np.savez(tmp_path / "ihc.npz", rgb=he + 10)
    (tmp_path / "index.json").write_text(json.dumps({
        "format": 4, "settings": cache_settings(cfg),
        "entries": [{"pair_id": "p", "marker": "HER2", "split": "train",
                     "he_file": "he.npz", "ihc_file": "ihc.npz"}],
    }))
    dataset = IHCCrops(tmp_path, cfg, maps_native_size=(64, 64))
    states = [dataset[(0, seed)] for seed in range(8)]
    assert any(he[0, 0, 0] > he[0, 0, 1] for _, _, he in states)
    assert any(he[0, 0, 0] < he[0, 0, 1] for _, _, he in states)
    for _, ihc, he_patch in states:
        torch.testing.assert_close(ihc - he_patch, torch.full_like(he_patch, 10 / 127.5))
    torch.testing.assert_close(dataset[(0, 0)][2], states[0][2])


def test_maps_development_requires_the_checkpoint_training_split(tmp_path):
    cfg = Config(markers={"HER2": 0.35})
    index = tmp_path / "index.json"
    index.write_text(json.dumps({
        "settings": cache_settings(cfg),
        "entries": [{"pair_id": "reserved/a.jpg", "source_cohort": "official_train",
                     "he_file": "he.npz", "ihc_file": "ihc.npz"}],
    }))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"reserved_dev_prefixes": ["reserved"],
                                 "pilot_dev_pair_ids": ["reserved/a.jpg"],
                                 "pilot_dev_cache_index_sha256": sha256(index),
                                 "pilot_train_cache_index_sha256": "expected"}))
    args = Namespace(dev_cache=tmp_path, split=split, exclude_pairs=None)
    assert len(maps.cohort(args, cfg, {"cache_index_sha256": "expected"})[0]) == 1
    with pytest.raises(ValueError, match="training cache"):
        maps.cohort(args, cfg, {"cache_index_sha256": "different"})


def test_paired_scores_preserve_rgb_range_and_rave_definition():
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")
    rgb = np.random.default_rng(4).integers(5, 250, size=(16, 16, 3), dtype=np.uint8)
    score = maps.image_scores(rgb, rgb + 1, rgb)
    assert score["PSNR"] == pytest.approx(20 * np.log10(255))
    assert 0 < score["SSIM"] < 1
    assert score["Rc_gray_Pearson"] == pytest.approx(1)
    assert maps.pearson([100, 50, 200], [200, 100, 400]) == pytest.approx(1)
    with pytest.raises(ValueError, match="constant"):
        maps.pearson([90, 90], [200, 100])


def test_tissue_white_diagnostic_uses_reference_tissue_and_any_channel():
    reference = np.array([[[255, 255, 255], [100, 255, 255], [200, 200, 200]]], dtype=np.uint8)
    prediction = np.array([[[255, 255, 255], [20, 255, 20], [254, 254, 254]]], dtype=np.uint8)
    assert maps.tissue_white_fraction(reference, prediction, 0.1) == 0.5
    assert maps.tissue_white_fraction(reference[:, :1], prediction[:, :1], 0.1) is None


def test_fiji_requires_complete_exact_id_native_measurements(tmp_path, monkeypatch):
    source = tmp_path / "images"
    source.mkdir()
    log = tmp_path / "archive.log"
    stage = tmp_path / "stage"
    stage.mkdir()
    result_id = "0000"

    def fake_run(command, **kwargs):
        output = Path(command[-1].split(",")[1])
        output.with_suffix(".csv.done").write_text("1\n")
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("filename", "width", "height", "bit_depth", "area", "mean", "IntDen"))
            writer.writerow((result_id + ".png", 1024, 1024, 8, 1024 ** 2, 20, 20971520))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(maps.subprocess, "run", fake_run)
    values, exit_code = maps.fiji_intden(source, {"0000"}, tmp_path / "fiji", stage, log)
    assert values == {"0000": 20971520}
    assert exit_code == 1
    assert log.with_suffix(".csv.done").read_text() == "1\n"
    result_id = "unexpected"
    with pytest.raises(ValueError, match="IDs"):
        maps.fiji_intden(source, {"0000"}, tmp_path / "fiji", stage, log)
