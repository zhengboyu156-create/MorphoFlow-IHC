# Epoch-43 interim MAPS evaluation — 2026-12-06

## Status and scope

Interim diagnostic on the official MIST HER2 1,000-pair cohort, native 1024×1024. This cohort had been evaluated at earlier checkpoints and is not a blind final test; the result is descriptive and not suitable for clean model selection.

Checkpoint step 200,500 (43.19 epoch-equivalents of 50), RL stage, seed 1234, FP32 with TF32 disabled, four Euler steps, deterministic mean PPO actions with policy enabled. Checkpoint SHA-256: `a9b648472a986ad0307fb433bc0c41803b87ac88fcf589d1985c51adfe3a5008`.

The run resumed the per-sample soft-quality correction at step 66,500. The checkpoint is part of a mixed-rule continuation, not a fresh run using the corrected rule from initialization. The epoch-50 final-evaluation gate was not used.

## Metrics

| Metric | Prior interim (step 191,000) | This snapshot (step 200,500) | Change |
|---|---:|---:|---:|
| SSIM ↑ | 0.203271 | 0.207167 | +0.003897 |
| PSNR dB ↑ | 13.597145 | 14.213404 | +0.616259 |
| FID ↓ | 101.874822 | 115.720190 | +13.845368 (worse) |
| Rave ↑ | 0.515102 | 0.534961 | +0.019859 |
| Rc | 0.900517 | 0.903774 | +0.003256 |
| Rp | 0.129687 | 0.166149 | +0.036462 |

The two checkpoints use the same 1,000-pair cohort, evaluator, seed and per-pair SHA-256 noise policy. Metrics move in mixed directions; this is not uniform improvement. Tissue white fraction: `6.6199e-7` over 1,000 evaluable pairs.

## Integrity and provenance

- 1,000 predictions and 1,000 unique paired metric rows.
- Both direct Fiji tables contain 1,000 unique rows, 1024×1024 images, 8-bit depth and exact `1000` completion markers.
- Fiji exit codes were `[0, 1]` for reference and generated measurements. The nonzero generated exit remains an execution anomaly; the evaluator validated table completion and geometry before accepting it.
- Manifest SHA-256: `bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`.
- Prediction provenance SHA-256: `6ad47cca86596e32b3ca2fc942189b2e01e351b253ecaad336cf202520bb2026`.
- Per-image metrics SHA-256: `8468c3ad8c03cf80dbae574af5826c95940f4d520406a68a3decc0b6aebb2854`.
- Evaluator `scripts/evaluate_maps.py` SHA-256: `d1bf5c358c1d6965eb482eef990742c676d44f10e485a28b6e9670f2f950dbef`.
- Fiji metric: H-DAB Colour_2, 8-bit, uncalibrated OD, whole-image IntDen.

The archived Fiji CSVs remove only blank lines between macro output records. The source output remains unchanged in the local evaluation directory. This archive includes metrics and provenance only, not checkpoint weights or prediction images.
