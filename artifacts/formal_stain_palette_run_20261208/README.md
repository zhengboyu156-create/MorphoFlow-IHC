# Formal palette run: interruption and recovery

The initial corrected run was not manually stopped. It exited after the step-10,000 checkpoint because FP32 generator-gradient clipping raised on a nonfinite total norm. The last scalar losses were finite, so the old traceback did not identify which gradient tensor or loss component caused the norm failure. The old stderr and complete stdout are included here; the checkpoint and weights stay on D:.

The step-10,000 checkpoint and all optimizer states were verified finite. Replaying 1,000 updates from that checkpoint with the old code reached step 11,000 without reproducing the failure. The precise offending batch therefore remains unconfirmed.

Commit `bfdacfcc85aa5fbe1ebb488ae6568555b938c88a` adds a numerically stable FP64 global CFM/auxiliary projection, a double-precision clipping fallback for finite gradients whose FP32 norm overflows, and explicit handling for true NaN/Inf gradients. The affected optimizer update is skipped and logged, a safe checkpoint is written, and three consecutive skipped batches stop the run. The three generator losses, their weights, the locked palette config, and the 50-epoch 40+10 schedule are unchanged.

Verification: **108 tests passed**, `compileall` and `git diff --check` passed. A resumed one-update smoke reached step 11,001 with finite losses, all optimizer states present, and zero numerical fallbacks. The full run was relaunched under the guarded code from that checkpoint; the recovery manifest and process snapshot record its exact command and hashes.

At the 2026-12-08 22:31 +08:00 snapshot, the recovery process was active and had written checkpoint step 12,001: two complete epochs plus 58.5% of epoch 3. All losses were finite, the effective config hash matched, all three optimizer states were present, stderr was empty, and the cumulative numerical-safety counters were zero. The next progress record is in [`recovery_progress_20261208.json`](recovery_progress_20261208.json); raw recovery logs and checksums are included alongside it. PPO's logged reward difference is a training diagnostic only and has varied in sign across checkpoints.

Files in this directory contain text logs, hashes, scalar diagnostics, and launch provenance only. Model weights, optimizer tensors, the data cache, and generated images remain on `D:\\2222`.
