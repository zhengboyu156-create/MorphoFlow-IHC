# Formal MIST HER2 PPO1 Evaluation - 2026-11-30

## Protocol and provenance

- Official MIST HER2 test cohort: `valA/valB`, 1,000 paired native 1024x1024 images.
- Final checkpoint: PPO joint checkpoint, stage `rl`, step 46,420; SHA-256 `62fcca2ffeff559a84613c56e79c3a6d87c737b7f4b47626b7421ea3d11b2e6f`.
- Locked config SHA-256: `0777613a2697e6398cabb3f69f95651beac45739edf05b4b5dc7183d05af560e`.
- Official manifest SHA-256: `bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`.
- Inference: FP32, four-step Euler, deterministic PPO mean action, pair-specific noise derived from base seed 1234 and pair ID.
- No checkpoint selection or parameter changes were made using the official test results.

## Results

| Metric | Mean | Median | SD |
|---|---:|---:|---:|
| 32 px regional DAB support-fraction MAE (lower is better) | 0.2687 | 0.2217 | 0.1273 |
| 128 px reward-scale DAB support-fraction MAE (lower is better) | 0.2377 | 0.1918 | 0.1263 |
| DAB total relative error within reference tissue (lower is better) | 0.4822 | 0.4759 | 0.2596 |
| Predicted RGB clipped fraction | 0.0416 | 0.0404 | 0.0225 |
| Reference tissue fraction | 0.8930 | 0.9824 | 0.1613 |

Mean predicted tissue DAB concentration was 0.1457, versus 0.3895 in the reference, consistent with an under-staining tendency under this decomposition metric.

## Interpretation limits

This is an evaluation of the final PPO checkpoint on the locked official cohort. It does not establish that PPO improves over the Flow-only model because no Flow-only ablation was included in this locked test. Regional support and stain concentration are image-level proxies; they do not establish pixel registration, cell-level HER2 agreement, or clinical scoring validity. The test cohort must not be reused to tune the model.

## Files

- `summary.json`: cohort, checkpoint, protocol and aggregate metrics.
- `per_image_metrics.csv`: one row for each of the 1,000 unique pairs.
- `evaluation_official_test_ppo1_metrics_20261130.log`: progress and final machine output.
- `evaluate_flow40.py`: evaluator used for these metrics.

No checkpoints, source images, cache files or generated image outputs are included.
