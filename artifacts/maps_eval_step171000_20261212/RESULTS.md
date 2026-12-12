# MAPS-style evaluation: latest checkpoint during training

## Tested checkpoint

- Checkpoint step: 171,000; 4,642 training pairs per epoch gives 36.84 epoch-equivalents. The training log labels this checkpoint in epoch 37.
- SHA-256: `203b682818f96956b2a41b419ba74e37df096f1cc9cbfeeb71709ad591a09f2d`
- Training source commit: `194f05f0d9dab91045bced99485c4376d48e2551`, branch `fix/flow-dab-weight-0125-20261209`.
- Configuration: MIST-HER2, seed 1234, batch 1, FP32, joint Flow+PPO; `flow_dab_spatial_weight=0.125`, `policy_dab_spatial_weight=0.25`.

This was the latest complete checkpoint when the evaluation snapshot was taken. Training continued concurrently and had saved step 172,000 by the end of evaluation (about 37.05 epoch-equivalents / 50 epochs). The step-172,000 checkpoint was not used for these metrics.

## Evaluation

All 1,000 official MIST-HER2 test pairs were evaluated at native 1024×1024 using the same evaluator source and metric settings as the previous checkpoint screen. Noise seeds are derived per pair. Fiji Rave is the mean of Rc and Rp from direct Fiji IntDen measurements.

| Metric | Step 171,000 (~36.84 epochs) | Step 126,000 (~27.14 epochs) | Change |
|---|---:|---:|---:|
| SSIM ↑ | 0.199517 | 0.160598 | +0.038919 |
| PSNR ↑ | 14.403998 | 13.366172 | +1.037826 |
| FID ↓ | 79.928096 | 78.799040 | +1.129057 |
| Rave ↑ | 0.742851 | 0.779915 | -0.037063 |

Step 171,000 Rave components: Rc 0.836406, Rp 0.649297. Tissue white fraction: 0.000688 across 1,000 evaluable pairs. Compared with step 126,000, SSIM and PSNR improved; FID rose slightly and Rave fell. The result is mixed across metrics.

## Integrity and limitations

- Generated 1,000 unique RGB PNGs, all 1024×1024, with filenames matching the official input basenames. Per-image metrics and prediction provenance cover all 1,000 pairs.
- Direct Fiji returned code 1 for both reference and generated batches. Both completion markers equal 1,000; each table has 1,000 unique matching filenames, 1024×1024 geometry, 8-bit depth and finite IntDen values. The Fiji return codes are retained in `summary.json` and the logs.
- The official test cohort has been evaluated repeatedly during model development. These are interim diagnostics, not a blind final estimate. The final-checkpoint admission gate was omitted because this is not the 50-epoch checkpoint; the cohort and metric implementation match prior interim evaluations.
- Prediction images remain local; this archive contains the metrics, logs, Fiji tables and provenance, not weights or image files.

Local predictions: `D:\2222\morphoflow_latest_maps_eval_20261212\results\predictions`
