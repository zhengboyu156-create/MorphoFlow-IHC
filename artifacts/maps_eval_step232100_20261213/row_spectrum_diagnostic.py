#!/usr/bin/env python3
"""Exploratory row-frequency check for paired H&E and generated predictions.

This is not a validated pathology metric. It compares normalized FFT power in
horizontal row-mean brightness profiles after Gaussian detrending.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d


def read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def row_band_power(path: Path, mask: np.ndarray) -> tuple[float, float]:
    rgb = read_rgb(path)
    luminance = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    rows = np.asarray([
        luminance[y, mask[y]].mean() if mask[y].any() else np.nan
        for y in range(luminance.shape[0])
    ])
    valid = np.isfinite(rows)
    rows = np.interp(np.arange(len(rows)), np.flatnonzero(valid), rows[valid])
    residual = rows - gaussian_filter1d(rows, sigma=24, mode="nearest")
    windowed = residual * np.hanning(len(residual))
    power = np.abs(np.fft.rfft(windowed)) ** 2
    frequency = np.fft.rfftfreq(len(residual))
    total_band = (frequency >= 1 / 128) & (frequency <= 1 / 5)
    power = power / (power[total_band].sum() + 1e-12)
    band_7_9_px = (frequency >= 1 / 9) & (frequency <= 1 / 7)
    band_24_40_px = (frequency >= 1 / 40) & (frequency <= 1 / 24)
    return float(power[band_7_9_px].sum()), float(power[band_24_40_px].sum())


def summarize(values: np.ndarray, rng: np.random.Generator) -> dict:
    boot = np.mean(rng.choice(values, (5000, len(values)), replace=True), axis=1)
    return {
        "mean_paired_delta": float(values.mean()),
        "median_paired_delta": float(np.median(values)),
        "bootstrap_95pct_interval": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
        "fraction_prediction_greater_than_HE": float(np.mean(values > 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Root containing valA/<prefix>/<filename> H&E images")
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, default=Path("per_image_metrics.csv"))
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--bootstrap-seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path("row_spectrum_diagnostic.json"))
    args = parser.parse_args()
    with args.metrics.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if args.sample_count < 1 or args.sample_count > len(rows):
        raise ValueError(f"sample-count must be in [1, {len(rows)}]")
    sample = random.Random(args.seed).sample(rows, args.sample_count)
    delta_7_9, delta_24_40 = [], []
    for row in sample:
        prefix, filename = row["pair_id"].split("/", 1)
        he_path = args.dataset_root / "valA" / prefix / filename
        prediction_path = args.prediction_dir / (Path(filename).stem + ".png")
        he = read_rgb(he_path)
        tissue_mask = (-np.log(np.clip(he, 1 / 256, 1)).sum(axis=2) > 0.2)
        he_7_9, he_24_40 = row_band_power(he_path, tissue_mask)
        pred_7_9, pred_24_40 = row_band_power(prediction_path, tissue_mask)
        delta_7_9.append(pred_7_9 - he_7_9)
        delta_24_40.append(pred_24_40 - he_24_40)
    rng = np.random.default_rng(args.bootstrap_seed)
    result = {
        "status": "exploratory_unvalidated_diagnostic",
        "n_pairs": len(sample),
        "sampling_seed": args.seed,
        "bootstrap_seed": args.bootstrap_seed,
        "profile": "row_mean_luminance_over_HE_OD_mask; Gaussian detrend sigma=24 px; Hann window",
        "normalized_frequency_range": "periods 5-128 px",
        "period_bands": {"7-9 px": "possible stride-8 pattern", "24-40 px": "possible 32 px action grid"},
        "delta_definition": "prediction band power minus H&E band power, paired per image",
        "pair_ids": [row["pair_id"] for row in sample],
        "band_7_9_px": summarize(np.asarray(delta_7_9), rng),
        "band_24_40_px": summarize(np.asarray(delta_24_40), rng),
        "limitations": "Brightness-row FFT is not a validated pathology metric; tissue arrangement, scanning and serial-section mismatch can affect it. Results suggest, but do not prove, a model-grid artifact.",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
