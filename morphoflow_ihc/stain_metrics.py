"""Registration-tolerant stain diagnostics inspired by virtual-staining evaluation.

These metrics compare stain amount distributions and coarse spatial expression.
They do not establish cell-level or membrane localization on serial sections.
"""

import numpy as np

from .config import Config
from .stains import decompose


def _block_values(values, tissue, divisions):
    """Return tissue-only stain means and positive fractions on an n-by-n grid."""
    height, width = values.shape
    means, fractions = [], []
    for row in np.array_split(np.arange(height), divisions):
        for column in np.array_split(np.arange(width), divisions):
            if not row.size or not column.size:
                continue
            region = values[np.ix_(row, column)]
            mask = tissue[np.ix_(row, column)]
            if mask.any():
                selected = region[mask]
                means.append(float(selected.mean()))
                fractions.append(float((selected > 0).mean()))
    return np.asarray(means, dtype=np.float64), np.asarray(fractions, dtype=np.float64)


def _histogram_emd(reference, prediction, bins=256, maximum=4.0):
    """One-dimensional Wasserstein distance with a fixed optical-density range."""
    ref_hist, edges = np.histogram(reference, bins=bins, range=(0.0, maximum), density=False)
    pred_hist, _ = np.histogram(prediction, bins=bins, range=(0.0, maximum), density=False)
    if not ref_hist.sum() or not pred_hist.sum():
        raise ValueError("DAB histograms need nonempty tissue pixels")
    ref_cdf = np.cumsum(ref_hist / ref_hist.sum())
    pred_cdf = np.cumsum(pred_hist / pred_hist.sum())
    return float(np.abs(ref_cdf - pred_cdf).sum() * (maximum / bins))


def stain_distribution_metrics(reference_rgb, prediction_rgb, cfg: Config, *, marker: str | None = None):
    """Compute paired DAB amount, histogram and expression-aware block metrics.

    Tissue support is defined from the reference image. Spatial values are
    summarized per block to reduce (not eliminate) sensitivity to local
    registration shifts. These are diagnostic scores, not clinical labels.
    """
    reference_rgb = np.asarray(reference_rgb)
    prediction_rgb = np.asarray(prediction_rgb)
    if reference_rgb.shape != prediction_rgb.shape or reference_rgb.ndim != 3 or reference_rgb.shape[-1] != 3:
        raise ValueError("Reference and prediction must be matching HxWx3 RGB arrays")
    if reference_rgb.dtype != np.uint8 or prediction_rgb.dtype != np.uint8:
        raise ValueError("Stain metrics require uint8 RGB images")

    _, reference_dab, tissue = decompose(reference_rgb, cfg, "IHC")
    _, prediction_dab, _ = decompose(prediction_rgb, cfg, "IHC")
    if not tissue.any():
        raise ValueError("Reference image contains no tissue for DAB evaluation")
    ref = reference_dab[tissue].astype(np.float64)
    pred = prediction_dab[tissue].astype(np.float64)
    if marker is not None:
        key = marker.upper()
        if key not in cfg.markers:
            raise ValueError(f"Unknown marker {marker!r} for stain metrics")
        threshold = cfg.markers[key]
    else:
        threshold = cfg.markers.get("HER2", next(iter(cfg.markers.values())))
    result = {
        "dab_global_mean_abs_error": float(abs(ref.mean() - pred.mean())),
        "dab_global_mean_signed_error": float(pred.mean() - ref.mean()),
        "dab_histogram_wasserstein": _histogram_emd(ref, pred),
        "dab_reference_tissue_pixels": int(tissue.sum()),
    }

    ref_positive = reference_dab > threshold
    pred_positive = prediction_dab > threshold
    for scale in (4, 8, 16):
        ref_mean, _ = _block_values(reference_dab, tissue, scale)
        pred_mean, _ = _block_values(prediction_dab, tissue, scale)
        ref_fraction, _ = _block_values(ref_positive.astype(np.float32), tissue, scale)
        pred_fraction, _ = _block_values(pred_positive.astype(np.float32), tissue, scale)
        if ref_mean.shape != pred_mean.shape or not ref_mean.size:
            raise ValueError("Could not form matched tissue blocks for DAB evaluation")
        weights = 1.0 + ref_mean / max(threshold, 1e-6)
        result[f"dab_block_mean_mae_{scale}x{scale}"] = float(np.mean(np.abs(pred_mean - ref_mean)))
        result[f"dab_expression_weighted_mae_{scale}x{scale}"] = float(
            np.average(np.abs(pred_mean - ref_mean), weights=weights)
        )
        result[f"dab_block_positive_fraction_mae_{scale}x{scale}"] = float(
            np.mean(np.abs(pred_fraction - ref_fraction))
        )
    return result


def aggregate_stain_metrics(rows):
    """Equal-weight image aggregation, rejecting incomplete/nonfinite rows."""
    if not rows:
        raise ValueError("At least one per-image stain metric row is required")
    keys = tuple(key for key in rows[0] if key != "dab_reference_tissue_pixels")
    if any(set(row) != set(rows[0]) for row in rows):
        raise ValueError("Stain metric rows have inconsistent fields")
    output = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite stain metric: {key}")
        output[key] = float(values.mean())
    output["dab_reference_tissue_pixels_total"] = int(
        sum(row["dab_reference_tissue_pixels"] for row in rows)
    )
    return output
