# Epoch-41 interim MAPS evaluation — 2026-12-06

## Status and scope

Interim diagnostic from the active DAB-axis run on the official MIST HER2 1,000-pair cohort, native 1024×1024. The official test cohort was already viewed at earlier checkpoints; these are not a blind final test and must not be treated as an unbiased final generalization estimate.

The evaluated snapshot is checkpoint step 191,000 (41.15 epoch-equivalents of the 50-epoch schedule), RL stage, seed 1234, FP32 with TF32 disabled, four Euler inference steps, policy enabled. Checkpoint SHA-256: `26a86b8f7fc23bd97212f8f5e214d5d1dd6ec5d1a3c579b9cdda0324a3039996`.

The run resumed the per-sample soft-quality-weight correction at step 66,500. Therefore this remains a mixed-rule continuation, not a fresh run with that correction from initialization. The strict epoch-50 `--maps-protocol` completion gate was not used.

## Metrics

| Metric | Previous interim (step 161,500) | This snapshot (step 191,000) | Change |
|---|---:|---:|---:|
| SSIM ↑ | 0.226843 | 0.203271 | -0.023573 |
| PSNR dB ↑ | 14.084646 | 13.597145 | -0.487501 |
| FID ↓ | 122.496334 | 101.874821 | -20.621513 (better) |
| Rave ↑ | 0.468565 | 0.515102 | +0.046538 |
| Rc | 0.817405 | 0.900517 | +0.083112 |
| Rp | 0.119724 | 0.129687 | +0.009963 |

Both checkpoints use the same 1,000-pair cohort, evaluation implementation, seed 1234 and per-pair deterministic noise-seed policy. The metrics move in different directions: FID and Rave improve while SSIM and PSNR decline. Do not summarize this as uniform image-quality improvement. Tissue white fraction is 0.000021433 across 1,000 evaluable pairs.

## Integrity and provenance

- 1,000 predictions, 1,000 unique paired metric rows.
- Direct Fiji reference and generated tables each have 1,000 unique entries, all 1024×1024 and 8-bit, with exact `1000` completion markers.
- Fiji returned exit codes `[0, 1]` for reference and generated measurements. The nonzero generated exit is retained as an execution anomaly; the evaluator validated the completed table before accepting its values.
- Manifest SHA-256: `bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`.
- Prediction provenance SHA-256: `9eadffa7106afaa1b52a854302ba4a79d0e6dd698fba86c967289157cb6e2c06`.
- Per-image metrics SHA-256: `f10448b1549c16d17749440d537ff15e3690b167ae193c89006dce27689e1571`.
- Evaluator: `scripts/evaluate_maps.py`, SHA-256 `d1bf5c358c1d6965eb482eef990742c676d44f10e485a28b6e9670f2f950dbef`; direct Fiji H-DAB Colour_2, 8-bit uncalibrated OD, whole-image IntDen.

The Fiji CSVs in this archive have only inter-record blank lines removed; the source measurements remain unchanged in the local evaluation directory. The archive contains metrics and provenance only, without weights or generated images.

