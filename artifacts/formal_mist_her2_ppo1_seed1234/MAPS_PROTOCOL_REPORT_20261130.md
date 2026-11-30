# MAPS-GAN Protocol Metrics: Formal PPO1 Checkpoint

## Evaluation

- Dataset: official MIST HER2 `valA/valB`, 1,000 paired images.
- Geometry: native 1024x1024 RGB; no resize, crop or flip.
- Checkpoint: final PPO joint checkpoint, format 11, RL group 46,420; SHA-256 `62fcca2ffeff559a84613c56e79c3a6d87c737b7f4b47626b7421ea3d11b2e6f`.
- Sampling: FP32 four-step Euler; deterministic PPO mean action; pair-specific noise from base seed 1234.
- Metrics and aggregation match the repository's MAPS-GAN comparison evaluator: per-image RGB PSNR/SSIM; InceptionV3 FID between generated IHC and real IHC; `Rc` is mean per-image Pearson correlation between generated grayscale IHC and source H&E; `Rp` is Pearson correlation across images between direct Fiji whole-image H-DAB `Colour_2` IntDen values for generated and real IHC; `Rave=(Rc+Rp)/2`.
- Fiji macro returned exit code 1 for each cohort, but wrote completion markers and 1,000 rows. Exact IDs, 1024x1024 dimensions, 8-bit depth and row counts were validated. The nonzero Fiji exit is retained as a warning.

## Results

| Metric | Result | Direction |
|---|---:|---|
| PSNR | 11.3050 | higher |
| SSIM | 0.0383 | higher |
| FID | 330.8026 | lower |
| Rc | 0.6324 | higher |
| Rp | 0.2063 | higher |
| Rave | 0.4194 | higher |

The same run's regional diagnostics are reported separately in `../official_test_20261130/REPORT.md`; they are not substitutes for these MAPS comparison metrics.

## Interpretation

These numbers provide the requested MAPS-style comparison view. PSNR, SSIM, `Rc`, and `Rp` have known limitations for serial-section cross-stain pairs and do not prove cell-level correspondence or clinical HER2 scoring validity. The low `Rp` indicates weak image-level agreement in whole-image Fiji DAB intensity. `Rave` is a project-specific average of `Rc` and `Rp`, not a calibrated clinical score.

This is a final PPO-checkpoint evaluation only. No same-cohort Flow-only ablation was run, so these results cannot establish that PPO improves the model. Direct comparison to an earlier MAPS-GAN result also requires matching checkpoint provenance and noise-seed protocol; do not infer a ranking from non-identical evaluation runs.

## Provenance

Checkpoint/config/manifest hashes and prediction hashes are in `comparison_metrics_summary.json` and the archived `predictions/prediction_provenance.json` locally. The Git archive contains metrics, Fiji CSVs/logs and evaluator sources only; generated images and weights remain on D:.
