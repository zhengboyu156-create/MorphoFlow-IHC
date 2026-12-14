# Formal no-palette spatial-DAB candidate launch (2026-12-15)

## Launch status

The formal candidate was launched from a fresh initialization at 2026-12-15 01:50 China time. It is running on the local RTX 5070 Ti. The first joint update is logged; the target is 50 epochs, or 232,100 outer updates (4,642 train pairs per epoch).

The prior efficacy screen was inspected before launch. Its PPO seed 1234 arm completed one cache pass and stopped at step 4,642 because the command specified both --epochs 50 and --groups 4642. Its optimizer schedule was configured as 50 epochs, but the run itself was capped at one pass. That checkpoint was not resumed. The other five screen arms never started. No training process was active when the formal run began.

A first launch attempt was blocked before any update because the sparse checkout omitted the tracked datasets/MIST_HER2/manifest.csv. The tracked manifest was restored from Git and its SHA-256 verified against the cache manifest. The failed attempt created no checkpoint and contributed no training updates. The same locked command was then launched successfully.

## Locked inputs and settings

- Source code commit at launch: 2ca13e0b51920aef26a0df9ff98cdda4684fe54d; the launch record is a later documentation-only commit.
- Config: configs/mist_her2_spatial_dab.json
- Config SHA-256: 635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248
- Effective config SHA-256: 2c6ac8849934d96fa66721e9219206cfc80cfdbe86aa2dcb3c4773d286a894a1
- Palette constraint: false
- Cache index SHA-256: 6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e
- Cache manifest SHA-256: bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc6f5d8c6695571
- Training manifest SHA-256: bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0
- Cache entries: 4,642 official-train pairs; all referenced cache files exist. The same cache index records the official 1,000-pair test split, which is excluded from training.
- Schedule: MAPS protocol, 40 constant-learning-rate epochs plus 10 decay epochs; seed 1234; batch 1; FP32; TF32 disabled; workers 4; retain-flow-activations 2.
- Runtime at launch: PyTorch 2.7.1+cu128, CUDA runtime 12.8, NVIDIA GeForce RTX 5070 Ti, driver 591.74.
- D drive free space at launch: approximately 500 GB.
- Run directory: D:\2222\formal_mist_her2_spatial_dab_seed1234_20261215
- Weights and generated images remain local and are not included in this Git record.

## Exact command

E:\anaconda3\python.exe -u -m morphoflow_ihc train-joint --maps-protocol --cache D:\2222\formal_mist_her2_ppo1_seed1234\cache --config C:\Users\Administrator\.codex\worktrees\palette-projection-risk-20261214\MorphoFlow-IHC\configs\mist_her2_spatial_dab.json --output D:\2222\formal_mist_her2_spatial_dab_seed1234_20261215\formal.pt --device cuda --seed 1234 --batch 1 --workers 4 --amp fp32 --epochs 50 --no-time-limit --save-every 500 --retain-flow-activations 2

## Initial observation

- Python process ID: 41000; hidden launcher PowerShell PID: 6832.
- Target updates: 232,100.
- Initial log event: joint stage, update 0, effective config and cache hashes match the locked values.
- First update: epoch 1; Flow loss 0.7092, PatchNCE 2.2621, critic loss 0.7018, adversarial loss 1.5715.
- First update diagnostics: accepted PPO passes 2; generator/critic skipped updates 0; nonfinite gradients 0; alignment fallbacks 0; FP64 clipping recoveries 0.
- GPU at first-update verification: about 10.8 / 16.3 GB allocated in use, 83% utilization. No OOM observed.
- No held-out image-quality evaluation has been run. These training losses and the update-level reward are not evidence that PPO or the generated image quality is effective.

The local run manifest stores the full effective settings, cache provenance, process IDs, and output paths. It will be updated with periodic progress, checkpoints, interruptions, and final evaluation status.
