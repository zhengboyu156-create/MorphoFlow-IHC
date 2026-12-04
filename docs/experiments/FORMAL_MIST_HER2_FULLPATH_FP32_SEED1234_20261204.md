# Formal MIST HER2 Full-path FP32 Run

## Launch record

- Status: running; startup verified on 2026-12-04.
- Source branch and commit: `formal/mist-her2-fullpath-softdecode-20261204`, `61f4e1c42f87e85355da75b8e06420d260f3b53b`.
- Config: `configs/mist_her2_formal_ppo1.json`, SHA-256 `73ce163fbb9d32f32751891da4ef70c9b0736d9dbe246b20e1331b5db1dc55e0`.
- Protocol: `--maps-protocol`; FP32, TF32 disabled, seed 1234, batch 1, 4,642 official training pairs, 40 constant-learning-rate epochs + 10 decay epochs, Full-path counterfactual PPO.
- Planned updates: 232,100 groups. No time limit was supplied.
- Cache: `D:\2222\formal_mist_her2_ppo1_seed1234\cache`; index SHA-256 `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`; cached manifest raw SHA-256 `bd667a845ddf15071815c6f31a042d190abc353ecf2c14f5cfc5f6d8c6695571`. The MAPS gate compares normalized CSV line endings and verified all 4,642 entries as `official_train`.
- Run directory: `D:\2222\formal_mist_her2_fullpath_fp32_seed1234_20261204`; stdout/stderr logs are stored there, outside Git. Checkpoints are written to `formal.pt` every 500 groups; the first formal checkpoint had not been written at this launch snapshot.
- Runtime: NVIDIA GeForce RTX 5070 Ti, PyTorch 2.7.1+cu128, CUDA available.

## Startup evidence

Preflight on this commit passed all 72 pytest cases, `compileall`, and `git diff --check`. The production cache passed the exact MAPS training-provenance gate with 4,642 official training pairs.

The exact MAPS command completed a separate one-group startup smoke on the same config and cache. It wrote a finite checkpoint and reported `torch.float32`, `tf32=false`, `target=1`, and `full_path_counterfactual`. The formal process then reported `target=232100`, `amp=torch.float32`, and `tf32=false`; the first training group completed with finite losses while the process remained alive and the GPU was active.

At the first group, `flow_loss=0.45715`, `nce_loss=4.30652`, `critic_loss=0.72700`, and `adversarial_loss=0.69039`. PPO reported `signal_fraction=0.0`, reward spread `4.07e-6`, and `mean_minus_zero_reward=0.0`; optimizer passes were accepted, but this first batch did not show a distinguishable policy reward signal. This single batch is only startup evidence, not evidence of policy efficacy or final image quality.

The official test split has not been evaluated or used for tuning. FID, Rave, and 1024×1024 output quality remain unverified until the run completes and the frozen evaluation is performed.
