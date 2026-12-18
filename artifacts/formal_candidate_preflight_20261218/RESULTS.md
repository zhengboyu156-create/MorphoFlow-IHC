# Formal spatial-DAB configuration smoke

Date: 2026-12-18 (Asia/Shanghai)

## Result

The locked no-palette spatial-DAB configuration started on the local NVIDIA RTX 5070 Ti and completed 5 FP32 joint updates with exit code 0. The run used `--maps-protocol`, 4,642 cached official training pairs, batch 1, four data workers, and two retained Flow activations. This is a startup/engineering smoke, far less than one epoch, and does not establish long-run stability or image quality.

All five updates reported finite Flow, PatchNCE, critic, adversarial, and PPO diagnostics. Generator and critic skips were 0, non-finite gradients were 0, alignment fallbacks were 0, accepted PPO optimizer passes were 10, and KL rollback passes were 0. stderr was empty.

## Provenance

- Code branch: `fix/defer-bridge-diagnostics-20261218`
- Code commit: `460cf403567fa9850b672d596d6179044d3474b9`
- Config: `configs/mist_her2_spatial_dab.json`
- Config SHA-256: `635438cd2305ebb9fc68098b7e9800be7f0c066d3695ebf64ec7e24e9afa1248`
- Effective config SHA-256: `bec52c2585c5409a82fb9bd2dbe8f1ad9cb47bb1c9eb61629c049b21c2942d0d`
- Cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`
- MAPS schedule reported by trainer: 40 constant-rate epochs plus 10 decay epochs
- CUDA output: `D:\2222\formal_candidate_preflight_20261218\joint.pt`
- Checkpoint SHA-256: `5436280cb5087cc525637ad4cf4ca8a5cc3f17deed8acec8e3d34bfeeac71855`
- Raw stdout SHA-256: `ec90dffcd5abea4314cca2af8e4dc7d2ee209641d1df15501fd5cdb29ad59b0a`
- Checkpoint remains on D: and is not included in this artifact.

No 50-epoch training was started by this preflight.
