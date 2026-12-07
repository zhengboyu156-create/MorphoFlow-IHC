# Formal run launch record

Date: 2026-12-08 (Asia/Shanghai)
Status at recording: **running**
Branch: `fix/morphology-anchored-flow-20261207`
Code revision: `d58dac693687bee44f4f3f9b5e5af1d5db2caa2`
Repository head when launched: `e9027182fa73c24e7826fd3be7399da4fa7d45c8`

## Locked run

- Dataset: MIST-HER2 official training cache, 4,642 pairs; cache-index SHA-256 `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`.
- Protocol: `maps-mist-her2-v1`, 50 epochs, seed 1234, batch 1, FP32, TF32 disabled, no time cap; checkpoint save interval 1,000 optimizer updates.
- Config SHA-256: `ed0e22c652cd5659f622cf2c5a425d48287fd76e3dca1f0df3a5c4c59be8f879`.
- Current config uses all-channel policy control and `flow_dab_mass_weight=0.0`; the optional endpoint DAB-mass term is disabled.
- Output directory: `D:\2222\formal_morphology_anchored_flow_fp32_seed1234_20261208\`.
- Checkpoint: `formal.pt`; stdout/stderr and launch manifests are in that directory. Weights and generated images are not uploaded here.

The completed DAB-axis 50-epoch checkpoint is not resumed because it has a different `policy_control_space`; this run starts from random initialization under the current all-channel configuration.

## Runtime check

Process ID `77480` was alive at verification. The start record confirms the expected 50-epoch MAPS protocol and official training cache. Epoch 1 has begun. The first update was finite and wrote the expected PPO/Flow/GAN diagnostics; no checkpoint is expected until the configured save interval or completion. The separate M2PL evaluation process active at launch was left untouched and had exited by the next GPU check.

The first update reported `signal_fraction=0`, median reward spread `3.52e-6`, and mean absolute leave-one-out advantage `4.07e-6`. This is a low-signal observation from one update, not evidence of PPO effectiveness or a code crash; monitor the epoch-level PPO diagnostics and loss curves.

An earlier launch attempt exited before training because the isolated worktree lacked the manifest path required by MAPS protocol validation. A local junction to the canonical manifest was then established, and the retry passed protocol validation and began training. No partial checkpoint from the failed attempt existed.

The full test suite passed 103/103; compileall, diff check, and the FP32 CUDA smoke run passed. The smoke result validates execution and checkpoint state only; final image quality still requires the locked 1,000-pair MAPS evaluation after training and checkpoint/config verification.

Estimated completion is about **49 hours** based on the prior same-GPU 50-epoch run; actual duration may vary with GPU load. Report progress by completed epochs, not internal update count.