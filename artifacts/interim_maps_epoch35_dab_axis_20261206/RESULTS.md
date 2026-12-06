# Epoch-35 interim MAPS evaluation — 2026-12-06

## Status and scope

This is an interim diagnostic from the actively training DAB-axis run, evaluated on the official MIST HER2 1,000-pair cohort at native 1024×1024. The official test cohort had already been inspected at earlier checkpoints; these numbers are not a blind final test and must not be used as a clean final generalization estimate.

The frozen checkpoint is step 161,500 (34.80 epoch-equivalents of a 50-epoch schedule), RL stage, seed 1234, FP32 with TF32 disabled, four Euler inference steps, deterministic mean PPO actions. Policy is enabled. Checkpoint SHA-256: `17b1cebacb9f21d4e258485f6b19606dda08a2746c6e142dde13e57333ac4e45`.

Training was still running during evaluation. The run resumed the corrected per-sample soft-quality formula at step 66,500, so this checkpoint continues a mixed-rule run: the earlier portion used the old batch-mean scaling. It is not equivalent to a fresh run with the corrected rule from initialization. No strict `--maps-protocol` final-epoch gate was used because this is an intermediate checkpoint.

## Metrics

| Metric | Earlier checkpoint (step 88,000) | This checkpoint (step 161,500) | Change |
|---|---:|---:|---:|
| SSIM ↑ | 0.182605 | 0.226843 | +0.044238 |
| PSNR dB ↑ | 12.779322 | 14.084646 | +1.305324 |
| FID ↓ | 109.701631 | 122.496334 | +12.794704 (worse) |
| Rave ↑ | 0.417492 | 0.468565 | +0.051073 |
| Rc | 0.768635 | 0.817405 | +0.048771 |
| Rp | 0.066348 | 0.119724 | +0.053376 |

The comparison uses the same 1,000-pair cohort, evaluation code, per-pair deterministic noise-seed policy and direct Fiji H-DAB measurement. SSIM, PSNR and Rave increased; FID worsened. This mixed movement does not establish that every aspect of image quality improved. Tissue white fraction was 0.000002376 (1,000 evaluable pairs).

## Integrity and provenance

- 1,000 unique predictions and 1,000 paired metric rows.
- Direct Fiji reference and generated tables each contain 1,000 unique rows, all 1024×1024 and 8-bit, with exact `1000` completion markers.
- Fiji returned exit code 1 for both measurement stages. The evaluator accepted the measurements only after the completion marker, row count, unique identifiers, dimensions and bit depth passed validation; the nonzero process result remains an execution anomaly.
- Manifest SHA-256: `bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`.
- Prediction provenance SHA-256: `c99e5789f7dfce2a205d9fc8a588d563b168ced47980521a8ae4f32d36ba9902`.
- Per-image metrics SHA-256: `b58c0363a8a9b3707591a768d4d230c9c36003b870b8dc35fbae32f9e189b435`.
- Evaluator: `scripts/evaluate_maps.py`, SHA-256 `d1bf5c358c1d6965eb482eef990742c676d44f10e485a28b6e9670f2f950dbef`; Fiji H-DAB Colour_2, 8-bit, uncalibrated OD, whole-image IntDen.

The archive contains metrics and provenance only. Checkpoint weights and generated images are not included.

The Fiji macro emitted blank lines between records; the archived CSV copies remove only those empty lines. The source measurement outputs remain unchanged in the local evaluation directory.
