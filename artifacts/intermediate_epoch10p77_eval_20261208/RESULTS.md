# Intermediate checkpoint evaluation near epoch 10 (2026-12-08)

## Scope

This is an intermediate diagnostic using the MAPS metric implementation on the 1,000-pair MIST-HER2 official test cohort. The final epoch-50 checkpoint guard was not enabled, so this is not the locked final MAPS protocol result. The requested checkpoint was not exactly at epoch 10: the nearest available saved snapshot was step 50,000, equivalent to **10.7712 epochs** (50,000 / 4,642). Its SHA-256 is `d1568f635c2e4263393a7a127b9a79a604b69b8347e60d3dfc98611334a8b6ba`.

## Metrics

| Metric | Result |
|---|---:|
| SSIM | 0.193159 |
| PSNR (dB) | 13.3044 |
| FID (2048-D) | 194.9442 |
| Rave | 0.026661 |
| Rave Rc | -0.089091 |
| Rave Rp | 0.142413 |
| Tissue white fraction | 0.001167 (0.1167%) |
| DAB global mean absolute error | 0.236220 |
| DAB global signed error | 0.005163 |

These values have no same-pass baseline in this evaluation, so they do not establish an improvement. Rc is negative while Rp is positive; the combined Rave is close to zero.

## Integrity and execution

- 1,000 prediction PNGs were generated, all 1024×1024 RGB.
- Per-image metrics contain 1,000 unique pairs. Direct Fiji measurements contain 1,000 generated and 1,000 reference rows; both completion markers record `1000`. Fiji dimensions and bit depth are 1024×1024 and 8-bit for all rows. Prediction and measurement names were matched by stem because generated files use PNG while references use JPG.
- The generated-image Fiji process returned exit code 1 despite producing the complete CSV and passing the row-count, completion-marker, size, and bit-depth checks. This remains recorded as an execution anomaly. Fiji calibration was `Uncalibrated OD`.
- Inference used FP32 without TF32 on RTX 5070 Ti, PyTorch 2.7.1+cu128 and CUDA 12.8, with per-pair deterministic noise seeds.
- The model was trained with the 4,642-pair training cache, seed 1234, batch 1, FP32, all-channel PPO and full-path counterfactual trajectory mode.

## Files and provenance

`paired_metrics_pseudonymized.csv` contains per-pair SSIM/PSNR, DAB diagnostics, and paired Fiji measurements. Pair identifiers are replaced with stable run-scoped SHA-256 pseudonyms. `summary.json` records the configuration, checkpoint and evaluation provenance hashes. Predictions and weights remain on the local D: drive and were not uploaded.

Local prediction directory: `D:\2222\formal_morphology_anchored_flow_fp32_seed1234_20261208\evaluation_epoch10p77_nearest_20261208\metrics_attempt_003\predictions`.
