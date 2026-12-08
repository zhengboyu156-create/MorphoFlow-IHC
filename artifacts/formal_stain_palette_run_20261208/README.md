# Corrected formal run launch snapshot

- Branch: `fix/morphology-anchored-flow-20261207`
- Code commit at launch: `65fd0384e3030dd62ed84f762d2b9b7f46e8331b`
- Run: fresh FP32 MAPS protocol, seed 1234, 50 epochs (40 constant + 10 decay), 4,642 training pairs, batch 1; no time limit and no resume checkpoint.
- Exact command, config hash, cache hashes, and process ID: [`launch_manifest.json`](launch_manifest.json).
- First finite update: [`first_training_update.json`](first_training_update.json).
- Point-in-time process/GPU snapshot: [`status_snapshot.json`](status_snapshot.json).

At the captured snapshot, epoch 1 had started and only its first of 4,642 updates had been logged (0.00022 epoch equivalents). The process was active with CUDA work. Checkpointing is configured every 1,000 updates, so no formal checkpoint was expected at this point. The first PPO signal was nonzero, but the policy's mean output change was negligible. These are execution diagnostics, not an image-quality result or proof that the method is effective.

Weights, optimizer state, cache files, and generated images remain on `D:\2222`; only text provenance and scalar diagnostics are committed here.
