# Formal candidate training launch record

Local launch was completed on 2026-12-18 at 23:22 China time. The process is running on the RTX 5070 Ti from commit `600e5bf330cad422dc328fa5ebbe45b428c2e514` using the locked `mist_her2_spatial_dab.json` configuration and MAPS protocol. The run targets 50 epochs, with 40 constant-rate epochs followed by 10 decay epochs. It uses FP32, TF32 disabled, seed 1234, batch 1, four workers, and two retained Flow activations.

The run uses the existing cache at `D:\2222\formal_mist_her2_ppo1_seed1234\cache`, whose index SHA-256 is recorded in `run_manifest.json`. That index contains 4,642 training pairs and excludes the 1,000 official test pairs from the training entries.

At the first live check, the process had completed its first optimizer update and reported finite Flow, PatchNCE, critic, adversarial, and PPO values. Generator and critic updates were not skipped, and non-finite gradients were zero. GPU utilization was about 90 percent with 11.2 GB memory in use. The full training log and checkpoints remain on D: and will be archived after completion. This startup record does not claim final image quality.

Output directory: `D:\2222\formal_mist_her2_spatial_dab_deferred_diag_seed1234_20261218`.
