# MAPS interim evaluation: checkpoint step 34000

## Result status

This is an interim evaluation on the fixed MIST-HER2 official test split (1,000 pairs, native 1024 x 1024), using deterministic per-pair noise seeds. It is **not** the epoch-50 final evaluation.

The requested exact epoch-7 checkpoint was not retained: the rolling checkpoint had overwritten the earlier step-32,000 file. The nearest retained snapshot was step 34,000 (`stage=rl`), equal to 7.324 training epochs at 4,642 pairs per epoch (the training log labels it epoch 8). Do not report these values as an exact epoch-7 checkpoint result.

## Metrics

| Metric | Result |
|---|---:|
| SSIM | 0.196503 |
| PSNR | 12.973585 dB |
| FID (2048-d, pytorch-fid 0.3.0) | 88.840167 |
| Rave | 0.580002 |
| Rc | 0.885767 |
| Rp | 0.274236 |
| Tissue-white fraction | 0.000164 (0.0164%) |

The full machine-readable evaluation summary is in `summary.json`.

## Provenance and checks

- Checkpoint SHA-256: `9a6a05738c64e0c89dcb60b6fef3b83f05559e39261030c164af6ae278288dcd`
- Checkpoint step/stage: `34000` / `rl`
- Evaluation seed: `1234`; inference: FP32, TF32 disabled; policy enabled
- Test manifest SHA-256: `bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`
- Matched image-stem SHA-256: `a47a9ac7f92f668788afc9110d85c67cff02df068181f6e43b8e57446d5e11f5`
- Prediction PNGs: 1,000; per-image metric rows: 1,000
- Fiji reference/generated CSV rows: 1,000 each; unique filename stems: 1,000 each; completion markers: 1,000 each
- Fiji launcher returned exit code 1 for both calls, but each result passed the evaluator's completion-marker, row-count and unique-stem checks. Reference JPEG and generated PNG names were matched by stem.

This archive contains summary metrics and provenance only; it does not include model weights, predictions, or raw per-image filenames. No baseline was evaluated in this run, so these values alone do not establish an improvement.
