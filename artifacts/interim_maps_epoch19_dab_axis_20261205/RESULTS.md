# Interim MAPS evaluation: latest DAB-axis checkpoint, 2026-12-05

## Result status

This is an interim diagnostic on the official MIST HER2 valA/valB 1,000-pair cohort while the 50-epoch training run continued. The official test results had already been viewed at the earlier checkpoint, so this result is not a blind final test and must not be used for hyperparameter selection.

The evaluated checkpoint is from epoch 19 (internal checkpoint step 88,000; 18.96 epoch-equivalents, about 37.9% of the schedule). Inference used the repository MAPS metric evaluator, native 1024x1024 RGB pairs, FP32 without TF32, four Euler steps, deterministic mean policy actions, and the same per-pair SHA-256 noise seeds as the earlier epoch-10 interim evaluation. The strict `--maps-protocol` completion gate was not used because this is not an epoch-50 checkpoint; metric computation and Fiji macro are the same.

## Metrics

| Metric | Epoch-10 interim | Epoch-19 interim | Change |
|---|---:|---:|---:|
| SSIM (higher is better) | 0.170723 | 0.182605 | +0.011882 |
| PSNR dB (higher is better) | 10.648704 | 12.779322 | +2.130618 |
| FID (lower is better) | 274.388181 | 109.701631 | -164.686551 |
| Rave (higher is better) | 0.412870 | 0.417492 | +0.004622 |

Rave components changed in opposite directions: Rc increased from 0.664758 to 0.768635, while Rp decreased from 0.160981 to 0.066348. The nearly unchanged Rave therefore hides a large Rp drop. Tissue white fraction is 0.000001412 across the current cohort.

The comparison uses the same checkpoint lineage, official cohort, evaluation script and per-pair noise-seed policy, but is still only a repeated look at the official test set. It is descriptive of these checkpoints; it does not establish a blind final result or isolate the effect of the soft-weight correction.

## Fiji integrity

Fiji H-DAB Colour Deconvolution `Colour_2` was converted to 8-bit and measured with uncalibrated OD using whole-image IntDen without threshold or ROI. Both reference and generated tables contain 1,000 unique IDs, exact `1000` completion markers, 1024x1024 geometry and 8-bit depth. The generated Fiji process returned exit code 1 after writing a complete table; the evaluator validated the table before using it.

## Training-history caveat

The run resumed with the per-sample soft-quality-weight fix from checkpoint step 66,500. The earlier part of this run used the old batch-mean normalization; subsequent updates use `exp(-(support_regression + white_regression))`. Thus the full 50-epoch run is a mid-run corrected continuation, not a run that used the corrected formula from initialization. This checkpoint is after the correction had been active for roughly 4.6 epoch-equivalents.

## Provenance and files

- Current checkpoint SHA-256: `2a368e4eaeb05e87cd13d45701f436d056b683300f8f813141926342938ed3f9`.
- Training code commit: `70a6f93f1ce66a0ed30ad62dc5f55a602a3b755b`; prior training portion used `483e1dd9e116aa067f66280ce24767fdb3237496`.
- Evaluator protocol-source commit: `38074ab423a69401a4f4aa8885b01d6250b1a054`.
- Environment: NVIDIA GeForce RTX 5070 Ti, PyTorch 2.7.1+cu128, CUDA 12.8, pytorch-fid 0.3.0, SciPy 1.17.1, scikit-image 0.26.0.
- No model weights or prediction images are included in this artifact directory.
- `summary.json`: aggregate scores, environment and checkpoint identity.
- `per_image_metrics.csv`: 1,000 paired metric rows and Fiji IntDen values.
- `prediction_provenance.json`: input and prediction hashes per pair.
- Fiji CSV and `.done` files: direct reference and generated measurements with coverage markers.
- `eval.stdout.log` and `eval.stderr.log`: evaluator output.
