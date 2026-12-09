# PPO / DAB target reuse preflight

Date: 2026-12-09 (Asia/Shanghai)

## Scope and tested revision

- Implementation revision: `9916c2700c8b3926dae9f0ae162bf778c76be389` on `perf/ppo-dab-target-reuse-20261209`.
- The follow-up in this report commit only relaxes one exact-zero FP32 test assertion to numerical zero and removes trailing documentation whitespace; model implementation remains the tested implementation revision.
- The optimization prepares the paired reference DAB map and optional local alignment target once per training batch, then passes the same read-only target object to PPO collection/diagnostics and the CFM generator update. Counterfactual endpoint DAB projections and the shared tissue mask are also reused where their inputs are identical.
- The algorithmically required leave-one-step-out suffix recomputation remains: four Euler steps still require ten velocity-field calls. This change does not remove those calls.

## Regression and static checks

- Full suite: **118 passed** (`python -m pytest -q`).
- `python -m compileall -q morphoflow_ihc scripts tests`: passed.
- `git diff --check`: passed after removing the documented trailing spaces.
- The sparse worktree initially lacked `datasets/MIST_HER2/manifest.csv`; three tests failed only because that fixture was absent. The exact tracked manifest blob was copied into the isolated worktree for the test run (Git blob object ID: `cd35d67cfa918e117d84995d7af19da315d9e493`). It is not staged or included in this report commit.
- One test initially required an FP32 gradient to equal zero exactly. The observed residual was `-3.5013e-10` after RGB/OD projection. The model forward values remained identical; the test now checks numerical zero with `abs(gradient) < 1e-8`. No model implementation was changed to mask this residual.

## CUDA training-path smoke

Environment: Python 3.12.4, PyTorch 2.7.1+cu128, CUDA 12.8, NVIDIA GeForce RTX 5070 Ti.

A single FP32 batch update ran with `configs/mist_her2_spatial_dab.json` at the configured **512×512 crop, batch 1**, using one cached official-training pair. The cache index SHA-256 was `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e` and contains 4,642 training pairs. The smoke prepared shared targets, collected a Full-path PPO rollout, applied one PPO optimizer pass, then ran the generator and critic updates.

| Check | Result |
|---|---:|
| Shared-target preparation | 0.330 s |
| PPO rollout collection | 0.442 s |
| PPO optimizer pass | 0.118 s |
| Flow/generator + critic update | 0.823 s |
| Peak allocated GPU memory | 2,542.2 MiB |
| PPO accepted passes / signal fraction | 1 / 1.0 |
| Flow, NCE, critic and adversarial losses | finite |
| Skipped generator / critic updates | 0 / 0 |

This is one engineering smoke update, not a training result or an efficacy estimate. No checkpoint was loaded or saved.

## Native-size inference shape smoke

A 1024×1024 synthetic image passed through the candidate Full-path policy inference on the same GPU in 0.506 s with 1,545.0 MiB peak allocated memory and finite output. The model had random initialization; this verifies tensor geometry and execution only. It is not an image-quality evaluation.

## Alignment-confidence observation

For one real cached training crop, mean local alignment confidence was 0.0343 and no pixels reached 0.5. A fixed-seed diagnostic on 16 randomly selected training crops found per-image mean confidence 0.0460 (median 0.0440; range 0.0363–0.0584); none had pixels at or above 0.5. This does not indicate a crash or a split problem. It does mean the fine pixel-correspondence term was continuously downweighted across these samples, leaving the coarser local amount/texture term to carry the spatial DAB supervision. The sample is too small to establish population behavior, but the result is a material candidate-design risk that needs review before claiming spatial alignment is effective.

## Training state and decision

The prior formal run is stopped. Process PID `20084` is absent, and no matching Python training process is present. The latest durable checkpoint remains `D:\2222\formal_morphology_stainpalette_dabppo_fp32_seed1234_20261208\formal.pt`, step `76001`, SHA-256 `55168F4F50BC3B813698E1A2B731F2B43D550E29A79D757116A209F09FE6BD88`. Its last log is during epoch 17 (about 16.37 of 50 epochs completed).

The stopped run used `mist_her2_formal_ppo1_stain_palette.json`, where `flow_dab_spatial_weight=0` and `policy_dab_spatial_weight=0`. The tested candidate config changes these to `0.125` and `0.25`. The candidate's shared-target path and one real-data CUDA update passed engineering checks, but this does not validate its output quality. No 50-epoch run, full 1024×1024 real-image evaluation, FID, PSNR, SSIM, or Fiji Rave evaluation was run for this candidate. **Keep formal training stopped until the low alignment-confidence behavior and held-out image quality are addressed.**