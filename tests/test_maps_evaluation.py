from argparse import Namespace
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from morphoflow_ihc.config import Config
from scripts import evaluate_maps as maps


def test_official_exclusion_keeps_remaining_cohort_and_seed(tmp_path):
    cfg = Config(markers={"HER2": 0.35})
    args = Namespace(dev_cache=None, split=None, official_root=tmp_path, exclude_pairs=None)
    full, _ = maps.cohort(args, cfg)
    removed, kept = full[0][0], full[1][0]
    args.exclude_pairs = tmp_path / "exclude.json"
    args.exclude_pairs.write_text(json.dumps([removed]))
    subset, provenance = maps.cohort(args, cfg)
    assert len(subset) == 999
    assert subset[0][0] == kept
    assert provenance["excluded_pairs"] == [removed]
    assert maps.image_seed(1234, kept, official=True) != maps.image_seed(1234, removed, official=True)
    assert maps.image_seed(1234, kept, official=False) == 1234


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
    result_id = "unexpected"
    with pytest.raises(ValueError, match="IDs"):
        maps.fiji_intden(source, {"0000"}, tmp_path / "fiji", stage, log)
