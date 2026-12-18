# CUDA reciprocal-alignment batch preflight, 2026-12-18

## Result

The batched path preserves reciprocal-alignment outputs within measured floating-point tolerance and improves the isolated 512x512 GPU target-preparation microbenchmark. It did not produce a measurable steady-state speedup for the full joint training update in this short test. This is an engineering check only. It says nothing about FID, Rave, or HER2 membrane quality.

## Setup

- Code commit: `7821760cac7bf0362194cbbfab0d90b147797265`
- GPU: NVIDIA GeForce RTX 5070 Ti, driver 591.74
- PyTorch: 2.7.1+cu128
- Official training cache: 4,642 pairs, index SHA-256 `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`
- Same seed 1234, FP32, TF32 disabled, batch 1, workers 4, retain-flow-activations 2, MAPS protocol, 100 joint updates per run
- The two effective training configurations were identical except `dab_alignment_batch_directions` (`false` for separate and `true` for batched).
- Two runs per mode were arranged in opposite orders. All runs reached 100 updates, with zero generator/critic skips and zero logged nonfinite gradients. Each logged PPO update covered four rollout observations. Stderr files were empty.

## Full-update timing

| Pair and order | Separate path | Batched path | Apparent change |
|---|---:|---:|---:|
| First, separate then batched | 99.212 s | 88.543 s | batched 12.05% faster |
| Reverse, batched then separate | 88.085 s | 88.000 s | batched 0.10% slower |

The first pair is confounded by cold-start and cache order. The warm reverse-order pair is effectively tied. Therefore this comparison does **not** establish a full-training speedup. It is consistent with the reciprocal target-preparation kernel being a small fraction of the joint update, where U-Net work dominates.

## Isolated CUDA target-preparation benchmark

Eight 512x512 crops from the official training cache, batch 1, 64 timed repetitions per mode, after warmup with alternating crop order.

- Median preparation time, including RGB-to-DAB conversion: **5.203 ms separate**, **4.620 ms batched**, a **12.61%** reduction.
- Mean preparation time: **5.271 ms separate**, **4.624 ms batched**.
- Measured peak CUDA allocated memory: **78,541,312 bytes** for both. Peak reserved memory was **100,663,296 bytes** for both.
- Across the eight crops, maximum absolute differences were 0 for aligned DAB and shift, `1.49e-8` for confidence, 0 for loss, and `9.10e-13` for loss gradient.

The median saving is about 0.58 ms per crop. Against roughly 0.88 s per full joint update in the warmed run, that is a very small share of end-to-end time.

## Interpretation and limits

The implementation appears numerically faithful at the target-preparation level and locally faster on this GPU. Full-joint logs and checkpoints differ between runs, including repeated runs with the same configuration. Stochastic operations and GPU numerical behavior mean those loss differences cannot be attributed to the batch flag. The four whole-run checkpoints were hashed for provenance but are not included.

The sampled `nvidia-smi` readings during full updates ranged from 11,553 to 11,776 MiB used. These are spot samples, not instrumented peak VRAM. No FID, Fiji Rave, image review, or full 50-epoch run was performed.

## Files

- `gpu_comparison_summary.json`: full setup, run timing, hashes, logged metrics, and numerical summary.
- `cuda_alignment_microbenchmark.json`: crop-level CUDA timings, memory, and numerical differences.
- `training_runs.csv`: per-run timing, final log values, and checkpoint hashes.
- `logs/`: all four non-empty stdout logs. Empty stderr logs are summarized in the JSON.
- `configs/`: exact base and batched configurations.
- `test_results.txt`: focused CPU test command and outcome.
- `UPLOAD_SHA256SUMS.csv`: hashes for included files.
