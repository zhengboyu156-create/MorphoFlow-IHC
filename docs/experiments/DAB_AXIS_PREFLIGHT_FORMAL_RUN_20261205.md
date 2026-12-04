# DAB-axis policy preflight and formal run — 2026-12-05

## Decision

The DAB-axis candidate passed the code and runtime preflight and the fresh formal run was started. The original full-path run was stopped as requested at epoch 4; its checkpoint and logs are preserved in `D:\2222\formal_mist_her2_fullpath_fp32_seed1234_nce1_adv1_groupnorm_20261204` and were not reused because the policy-control configuration differs.

## Candidate and data provenance

- Branch/source commit: `feat/dab-axis-counterfactual-control-20261204` / `483e1dd9e116aa067f66280ce24767fdb3237496`.
- Candidate config: `configs/mist_her2_formal_ppo1_dab_axis_pilot.json`; relative to the formal config, the policy control space is restricted to the DAB stain-basis coordinate. The stain basis order is H, DAB, residual.
- Protocol: official MIST HER2 MAPS setup; 4,642 train pairs, batch 1, 512 crops, 40 constant + 10 linear-decay epochs, seed 1234, FP32, TF32 disabled. Official test images were not used for preflight or selection.
- Training cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`; manifest SHA-256: `bba26774d5047b08607e592c7bd01055106174475e1ba7c82d76c67277098ff0`.
- Dataset manifest was absent from the new sparse worktree at first. The three affected tests failed only on `FileNotFoundError`; materializing the tracked manifest with the exact training hash restored the test environment. No source code change was needed for this environment issue.

## Preflight results

- `pytest`: 77 passed.
- `compileall`, `git diff --check`: passed.
- Fresh FP32 training and checkpoint save/load: passed through 500 training updates (about 0.11 epoch). PPO updates executed; all logged values were finite.
- 1024×1024 CUDA inference from the preflight checkpoint: passed; output was valid RGB PNG.
- PatchGAN same-sample train/eval check at the 500-update checkpoint: maximum logit gap 0.0; generator adversarial penalties matched (1.12474). No running-stat buffers.
- A transient early discriminator saturation was observed at the 100-update checkpoint (training discriminator loss `0.00035`, generator adversarial loss `10.58`; deterministic same-sample diagnostic showed real/fake logits `+11.30/−10.54`). It recovered without code changes by 500 updates (training losses `0.9701/1.1051`; deterministic diagnostic losses `0.5924/1.1247`). Continue monitoring early formal epochs. This is a training-dynamics observation, not a quality result.

## Formal run

A fresh run started at 2026-12-05 01:46 +08:00, PID 47140, using the candidate config and the full 40+10 schedule. Output directory:

`D:\2222\formal_mist_her2_dab_axis_fp32_seed1234_20261205`

The first logged FP32 update completed with finite CFM, PatchNCE, critic, adversarial, and PPO values. The process is active. No FID/Rave or efficacy claim is included here; those require the completed locked evaluation.

Command:

```powershell
python -m morphoflow_ihc train-joint `
  --maps-protocol `
  --cache D:\2222\formal_mist_her2_ppo1_seed1234\cache `
  --config configs\mist_her2_formal_ppo1_dab_axis_pilot.json `
  --output D:\2222\formal_mist_her2_dab_axis_fp32_seed1234_20261205\formal.pt `
  --device cuda --seed 1234 --batch 1 --workers 0 --epochs 50 `
  --amp fp32 --no-time-limit --save-every 500
```

### First formal checkpoint audit — epoch 1

The fresh DAB-axis formal run reached its first saved checkpoint, about 11% into epoch 1. On that training batch, discriminator loss was `0.00203` and generator adversarial loss was `7.339`. A fixed-sample diagnostic on the same checkpoint found real/fake logits of `+12.09/−2.21`; train/eval logits matched exactly (maximum gap `0.0`), with train/eval generator adversarial penalties both `2.404`. This is real early discriminator dominance, not a GroupNorm train/eval mismatch. It differs from the preflight's recovered 500-update checkpoint; the formal run began from a clean fresh seed, while the preflight continued through staged checkpoints. Monitor the next checkpoints before judging persistence.

Using the first formal interval's observed throughput, the 50-epoch schedule projects to about 48.6 hours total, or an estimated completion around 2026-12-07 02:20 +08:00 if throughput stays similar. This is a process-time estimate, not an efficacy result.
