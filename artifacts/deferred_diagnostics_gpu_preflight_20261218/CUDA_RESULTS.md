# Deferred training diagnostics GPU preflight, 2026-12-18

## Summary

The change batches several detached Flow and PPO logging scalars into fewer host transfers. It preserves the loss and policy update paths in the source diff. The focused CPU regression tests passed, and four RTX 5070 Ti short runs completed. A reproducible end-to-end speedup was not demonstrated in these paired runs.

## Paired setup

- Baseline code: `04084975acf92b06f10f0b7e7afb488d8d82f46e`
- Candidate code: `e6b4ef74568388f7755ea4de19febaa152e138a7`
- GPU: NVIDIA GeForce RTX 5070 Ti, driver 591.74
- PyTorch: 2.7.1+cu128
- Cache: 4,642 MIST-HER2 training pairs, index SHA-256 `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`
- Identical config hash, seed 1234, FP32, batch 1, workers 4, retain-flow-activations 2, MAPS protocol
- Each run completed 100 joint updates. Generator/critic skipped-update counts and logged nonfinite-gradient counts were zero. Stderr files were empty.

## Wall time

| Pair order | Baseline | Candidate | Apparent candidate change |
|---|---:|---:|---:|
| Baseline first, candidate second | 95.55 s | 85.65 s | 10.4% faster |
| Candidate first, baseline second | 86.05 s | 86.15 s | 0.1% faster |

The first pair's result is sensitive to run order and warmup. In the reverse-order warmed pair, the difference is about 0.1%, within normal short-run variation. Treat overall speedup as **not established**. This result does not show that training is faster over a full epoch or 50-epoch run.

## Code-level caveat

The new aggregation removes several per-field `.item()` calls from endpoint diagnostics and combines PPO summary reductions. The `phase_regional_od_state_detail` bridge diagnostics still call `.item()` for `flow_expression_weight_max` and `flow_expression_weight_above_one_fraction`. KL decisions, finite checks, and periodic training logging may also synchronize. Therefore this is a partial reduction in synchronization points, not elimination of per-update synchronization.

## Validation limits

- Focused tests rerun on the candidate: 18 passed. The reported 265-test suite was not independently rerun here.
- Logged loss/checkpoint differences are not evidence of changed efficacy. Repeated same-mode runs also differ, and stochastic sampling/GPU execution prevents attributing small trajectory variations to this logging change.
- No FID, Fiji Rave, generated-image review, or 50-epoch training was performed.
- Checkpoints are represented by SHA-256 only and are not included.
- GPU memory values are spot samples from `nvidia-smi`, not true peak-memory instrumentation.

See `gpu_comparison_summary.json`, `training_runs.csv`, and `logs/` for run-level evidence.
