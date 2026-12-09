# Training slowdown and attention-gradient recovery

## Run status

The fresh FP32 MAPS 40+10 run used the 4,642-pair official training cache, batch 1, seed 1234, and the spatial-DAB candidate config. It started at 2026-12-09 16:32:19 local time and stopped in epoch 1 at update 943, after 26 minutes 24 seconds. That is about 1.68 seconds per update, or 20.3% of the first epoch. The process stopped after three consecutive generator-gradient failures at updates 941–943. Sixteen generator updates had been skipped in total; critic updates were not skipped. The safe checkpoint is `D:\2222\formal_spatial_dab_cellwise_ppo_fp32_seed1234_20261209\formal.pt`, step 943, SHA-256 `3127C5833D1D0FB689734085623FB5550BDCDC3978D93953F7D97507CCCF145B`.

## Why target reuse did not make this run faster

The optimization in commit `9916c27` reuses paired DAB targets and endpoint projections. It removes repeated target preparation between PPO and CFM, but it does not eliminate the preparation needed by the new spatial-DAB objective. In this candidate, `flow_dab_spatial_weight=0.125` and `policy_dab_spatial_weight=0.25`; the earlier formal palette config had both at zero. Preparing the 512-pixel local alignment target therefore adds work that the earlier run did not perform.

A real 512x512 CUDA crop measured the current step components as:

| Component | Time |
|---|---:|
| Paired target preparation | 0.311 s |
| Full-path PPO rollout | 0.426 s |
| Cellwise PPO optimizer update | 0.090 s |
| Generator and critic update | 0.854 s |
| **Total** | **1.681 s** |

This matches the observed run average. The full-path PPO still needs 10 U-Net velocity calls for a four-step trajectory and its leave-one-step-out counterfactual suffixes. Those calls are part of the selected objective and were not removed by target reuse. A separate M2PL inference process also overlapped this run on the same GPU; its exact utilization during the run was not sampled, so its contribution cannot be quantified.

For context, the earlier 50-update benchmark in `FORMAL_MIST_HER2_FULLPATH_FP32_SEED1234_20261204.md` measured 0.6693 s/update without activation checkpointing and 0.7677 s/update with it. That was a different config and a short benchmark, so it is not a controlled comparison with this full run.

## Gradient failure and recovery

The failing training crop was reconstructed from the deterministic sampler: `25M2102060/25M2102060_16_17.jpg`. Replaying it from checkpoint step 943 reproduced 885,472 nonfinite CFM gradient elements even after disabling the new local-DAB term. Autograd anomaly detection traced the failure to `ScaledDotProductEfficientAttentionBackward0` in the 4096-token middle attention. This PyTorch build reports that it was not compiled with Flash Attention, so FP32 SDPA dispatched to its efficient CUDA backend.

The training attention now uses exact FP32 math SDPA in 256-query chunks for this large-token gradient path. The chunking bounds the score block while preserving the same scaled dot-product equation. On the same checkpoint and crop, the full spatial-DAB generator/critic update completed with finite gradients, zero skipped updates, and a 1.189 s measured update time; peak PyTorch allocation was 2,666 MiB. The original activation-checkpoint setting and all loss/config values were preserved.

The stable attention path measured 1.189 s for generator/critic update versus 0.854 s in the earlier single-crop breakdown. This is a component-level tradeoff, not a measured end-to-end post-fix epoch speed. The remaining full-path rollout and local-target preparation still need to be included in the resumed-run throughput.

Verification: the new output-and-gradient equivalence test passed, the full suite passed (125 tests), compilation and `git diff --check` passed, and the exact failed-crop CUDA update passed. This is a targeted recovery check, not proof that every training sample is numerically safe or that image quality improves. The formal run must resume from step 943 and remain monitored.
