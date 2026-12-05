# Interim MAPS evaluation: DAB-axis checkpoint, 2026-12-05

## Status and interpretation

This is an **interim diagnostic**, not the final epoch-50 result. The checkpoint was evaluated on the 1,000-pair official MIST HER2 valA/valB cohort while training continued. This intentionally exposes the official test results before training is complete, so these results must not be used to select hyperparameters or described as a still-blind final test.

The model was at the **10th epoch checkpoint (about 18.3% of the 50-epoch schedule)**. Evaluation used native 1024x1024 RGB pairs and the repository MAPS evaluator. No prediction images or weights are stored in this artifact directory.

This checkpoint predates the batch-size-one soft-quality-weight fix. In the evaluated training code, any positive per-sample quality penalty received the same `exp(-1)` weight at batch size one. This correction was made after the evaluation, so these results do not measure the corrected weighting behavior.

## Metrics

| Metric | Value | Direction |
|---|---:|---|
| SSIM | 0.1707231872 | Higher is better |
| PSNR (dB) | 10.64870402 | Higher is better |
| FID | 274.3881808 | Lower is better |
| Rave | 0.4128697016 | Higher is better |
| Rc | 0.6647582214 | Higher is better |
| Rp | 0.1609811819 | Higher is better |
| Tissue white fraction | 0.0001248969 | Diagnostic |

Rave was calculated as (Rc + Rp) / 2. Fiji used the H-DAB Colour Deconvolution Colour_2 output, converted to 8-bit with uncalibrated OD, and whole-image IntDen without threshold or ROI. Both Fiji tables contain 1,000 unique rows and exact completion markers; dimensions and bit depth passed evaluator validation. The generated Fiji launcher returned exit code 1 after writing a complete, valid table; this execution anomaly is recorded and the values were accepted only after completeness checks.

## Provenance

- Cohort: official MIST HER2 valA/valB, 1,000 pairs.
- Checkpoint: stage rl, epoch 10 checkpoint, internal step 42500, policy enabled.
- Checkpoint SHA-256: 971289311ceea29899d3e9327d5c0ec498a948e94a5599badd6bead7cb1bf5c8.
- Training source commit: 483e1dd9e116aa067f66280ce24767fdb3237496.
- Inference seed: 1234 base seed with per-pair SHA-256 noise seeds.
- Inference: FP32 without TF32, 4-step Euler, native 1024x1024.
- Environment: NVIDIA GeForce RTX 5070 Ti, PyTorch 2.7.1+cu128, CUDA 12.8, pytorch-fid 0.3.0, scikit-image 0.26.0, Fiji H-DAB macro.
- Evaluation protocol source commit: 38074ab423a69401a4f4aa8885b01d6250b1a054.

## Historical context (not a matched ablation)

The older endpoint-CFM Flow40 report on the same 1,000-pair cohort recorded SSIM 0.1288980198, PSNR 12.19735357, FID 335.0258764, and Rave 0.0972237513. The current interim checkpoint has higher SSIM, lower PSNR, lower FID, and higher Rave. This is only descriptive: the checkpoints, training objectives, code paths, and per-image noise policies are not matched, so these differences cannot be attributed to DAB-axis PPO alone.

## Files

- summary.json: aggregate metrics, evaluation backend, cohort and checkpoint provenance.
- per_image_metrics.csv: per-pair SSIM/PSNR, stain diagnostics and Fiji IntDen pairs.
- prediction_provenance.json: pair, input image and prediction hashes.
- reference_fiji.csv and generated_fiji.csv: direct Fiji measurements; accompanying .done files record exact counts.
- eval.stdout.log and eval.stderr.log: evaluator console output.
