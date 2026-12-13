# Spatial DAB alignment preflight results

Date: 2026-12-13 (Asia/Shanghai)

## Revision and checks

- Candidate: `fix/spatial-structure-dab-20261213` at `bbb1c9653410f3cdd9e4e3ef7c77e7087062c387`; includes alignment fix `3df7338c975d148ee904f16527815e71c1e7cd8c`.
- Worktree reported clean by the training profiler.
- Python 3.12.4; PyTorch 2.7.1+cu128; CUDA 12.8; NVIDIA GeForce RTX 5070 Ti.
- Candidate config assertions, `compileall`, and `git diff --check`: passed.
- Full regression suite: **146 passed, 0 failed** in 20.72 s. This local count is 146; the earlier note saying 145 is outdated.
- The source manifest hash matched the cache index. Cache split: 4,642 train, 0 validation, 1,000 official test. Training consumed the 4,642-pair train cache; no official test images were used.
- Candidate config SHA-256: `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`.
- Cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`.
- Cache manifest SHA-256: `bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`.

## CUDA smoke and checkpoint

The joint Flow/PPO smoke completed **100 updates**, approximately **0.0215 training epoch** at batch 1, using seed 1234, FP32, and the 50-epoch MAPS schedule. It reached `target_reached` in 128.61 s. Training records were emitted at updates 1, 25, 50, 75, and 100.

- Peak CUDA memory: 3.84 GB allocated and 4.32 GB reserved (3.58/4.02 GiB).
- All logged losses and diagnostics were finite; zero AMP overflows, zero non-finite generator/critic gradients, zero skipped generator/critic updates, zero alignment fallbacks, and zero FP64 clip recoveries.
- No traceback, CUDA error, exception, or write error appeared in the captured log.
- PPO: signal was present at all 100 updates; 200 optimizer passes were accepted; no KL rollback occurred. This shows the update path ran, not that PPO improved image quality.
- Checkpoint step 100 loaded successfully. Flow, critic, and policy Adam states were restored and checked for matching tensor shapes and finite moments; state-entry counts were 235, 13, and 6 respectively.
- Checkpoint SHA-256: `0ea39c55bfc749437e2d2d321d8408b120309fe2ec07ee443139169d6e1a01c0`.

## Alignment diagnostics and limits

Across the five logged update records, mean alignment confidence ranged from **0.0098 to 0.0192**; confident fraction was **0.0** at all five records. Boundary-mass estimates ranged from **0.2039 to 0.2392**. These values are retained as diagnostics; no samples were dropped. Synthetic alignment regressions and the full suite pass, but the real-crop confidence remains low and does not establish precise cell-level correspondence.

The five sparse loss snapshots fluctuate and are not evidence of convergence. FID/Rave and visual quality were **not evaluated**; 100 updates cannot establish stripe reduction, membrane detail, or image-quality efficacy. No formal 50-epoch training was started. The checkpoint, raw log, generated images, private paths, and identifiers are not included in this branch.

## Decision

Engineering preflight passed for this candidate: full tests, CUDA execution, logging, and checkpoint/optimizer restoration completed. This is a code-path and recoverability result only. Image-quality efficacy remains unverified; this preflight does not authorize or start the formal training run.
