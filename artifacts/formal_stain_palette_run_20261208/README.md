# Corrected formal run launch and first checkpoint

- Branch: `fix/morphology-anchored-flow-20261207`
- Code commit at launch: `65fd0384e3030dd62ed84f762d2b9b7f46e8331b`
- Run: fresh FP32 MAPS protocol, seed 1234, 50 epochs (40 constant + 10 decay), 4,642 training pairs, batch 1; no time limit and no resume checkpoint.
- Exact command, config hash, cache hashes, and process ID: [`launch_manifest.json`](launch_manifest.json).
- Initial cold-start update: [`first_training_update.json`](first_training_update.json).
- First periodic checkpoint update: [`first_checkpoint_update.json`](first_checkpoint_update.json).
- Point-in-time process/GPU/checkpoint snapshot: [`status_snapshot.json`](status_snapshot.json).

At the latest captured point, epoch 1 is **21.5% complete** (1,000 of 4,642 updates); zero full epochs have completed. The process was active with CUDA work and stderr was empty. The 1,000-update checkpoint embeds the locked effective configuration and contains generator, critic, and PPO optimizer states. Its SHA-256 is recorded in the status snapshot; the checkpoint itself remains on D: and is not uploaded.

The first checkpoint arrived about 13.6 minutes after launch. A straight-line estimate from this early rate is roughly **53 hours total** for 50 epochs. This is preliminary; revise it after a full epoch because startup and data-loading throughput may differ. The finite losses and nonzero PPO diagnostics are training checks only. They do not establish improved stain style or final metrics.

Weights, optimizer state, cache files, and generated images remain on `D:\\2222`; only text provenance and scalar diagnostics are committed here.
