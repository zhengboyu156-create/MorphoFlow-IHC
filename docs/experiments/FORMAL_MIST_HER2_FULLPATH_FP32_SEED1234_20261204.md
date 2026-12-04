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

## Progress snapshot

At 2026-12-04 12:36 +08:00, the process was still active on the RTX 5070 Ti. The latest logged and saved point was group 2,000 of 232,100 (about 0.86% of the schedule, within epoch 1); the checkpoint at `formal.pt` loaded successfully with stage `rl`, step 2,000, and Flow, policy, and critic optimizer states. The checkpoint was written at 12:30 +08:00.

Across the first 2,000 groups, 1,999 groups had informative PPO reward signal and there were 2,000 accepted optimizer passes, with no KL rollback. This is training-time signal only and does not establish image-quality benefit. The latest logged group's action reward exceeded its zero-action reward by 0.0317.

Using the first 2,000 groups' roughly 0.84 seconds per group as a provisional rate gives a rough finish estimate around 2026-12-06 evening (+08:00). The estimate is early and may shift with later epochs, checkpoint I/O, or interruptions; update it from subsequent checkpoint timestamps.

## Runtime optimization and resumed progress

At the user's request, the original process was stopped only after verifying a complete step-4,000 checkpoint. That checkpoint was preserved as `formal_step4000_pre_fp32_autograd.pt` in the run directory (SHA-256 `4b2be203792221278b0513baca90e49b97837400e8f1a55496ad35ada3f9a9f7`). No formal data or optimizer state was discarded.

Code inspection found two avoidable costs. First, `StainFlow.velocity` used activation checkpointing in FP32 even though the main memory benefit is unnecessary there; checkpoint backward recomputes the forward network. It now uses ordinary autograd in FP32 while preserving checkpointing under autocast. Second, full-path/counterfactual trajectories repeatedly constructed the same morphology weights; those weights are now computed once and reused. Training objective, FP32/no-TF32 MAPS protocol, crop, optimizer, and schedule were not changed. A proposed cuDNN benchmark mode was not retained because its measured peak allocation approached the 16 GB device limit.

Validation for the optimization commit `1e5d425f327d3f5be4fa30fbcf29d161c07eabe0`: 72 pytest cases passed, compileall and `git diff --check` passed, and the exact `--maps-protocol` FP32 resume path completed one group from step 4,000 and wrote a readable step-4,001 checkpoint with optimizer state.

A 50-group steady-state benchmark, measured with FP32, TF32 disabled, cuDNN benchmark disabled, and workers 0, gave 0.7677 sec/group with activation checkpointing and 0.6693 sec/group without it (about 12.8% lower benchmark time). The optimized benchmark's PyTorch peak allocation was 9.88 GiB versus 2.00 GiB at baseline; this trades memory headroom for speed and was checked on the 16 GB RTX 5070 Ti. The short benchmark is not the ETA basis.

The formal process resumed from step 4,000 at 2026-12-04 13:19:07 +08:00. At step 4,500, after 385 seconds, throughput was 0.770 sec/group. The preceding actual interval from step 2,000 to 4,000 took 1,706 seconds (0.853 sec/group), so the observed resumed interval is about 9.7% faster. The optimized process was subsequently stopped at the user request (PID 4760 exited); the last complete step-4,500 checkpoint SHA-256 is `6fb4f7b1d4be24e5dc23d5e8f975e9e2862ed1212fcb9f9bbe27a231387fa59`. GPU utilization was 70% and total device memory use was 11,283/16,303 MiB at the latest check.

There are 227,600 groups remaining. Extrapolating the observed 0.770 sec/group gives about 48.7 hours remaining, or approximately 2026-12-06 afternoon (+08:00). This is a provisional throughput estimate; later epoch behavior, checkpoint I/O, or interruptions can shift it. The official test split has not been evaluated. This speed work provides no image-quality or innovation-efficacy result.


At 2026-12-04 13:31 +08:00, the user requested that training stop after the optimization and runtime estimate. PID 4760 was terminated after confirming `formal.pt` loaded at step 4,500; the checkpoint SHA-256 remained unchanged. The process is now stopped. Resume only from this verified checkpoint; uncheckpointed work after step 4,500 was not saved. The provisional remaining-time estimate is about 48.7 hours of training after a future restart at the measured 0.770 sec/group rate.

## Generator loss coefficient update

After the step-4,500 run was paused, the formal config was changed from `nce_weight=0.1` and `adversarial_weight=0.1` to `1.0` for both. The generator objective is now `L_CFM + L_PatchNCE + L_adv`. The step-4,500 checkpoint was trained with the previous coefficients, and `train-joint` requires the checkpoint config to match the selected config; the updated objective therefore requires a fresh run rather than resuming that checkpoint. No training was started with the new coefficients in this change.

## Fresh formal run with unit auxiliary-loss weights

The previous run's step-4,500 checkpoint remains preserved under the old 0.1/0.1 auxiliary coefficients. After the config was changed to `nce_weight=1.0` and `adversarial_weight=1.0`, a fresh MAPS-protocol run was launched from scratch at 2026-12-04 15:38:02 +08:00, seed 1234, batch 1, FP32, TF32 off, 4,642 official training pairs, 40 constant + 10 decay epochs. Run directory: `D:\2222\formal_mist_her2_fullpath_fp32_seed1234_nce1_adv1_20261204`; process PID 83148. The production target is 232,100 groups; checkpoints are scheduled every 500 groups, so no formal checkpoint had yet been written at the first logged group.

Preflight: 72 tests passed; the exact new-config one-group MAPS/FP32 smoke completed and wrote a readable checkpoint. The formal run's first batch also completed with finite values: flow 0.45715, raw PatchNCE 4.30652, raw adversarial 0.69039. PPO reward spread was 4.07e-6 (below the configured 1e-5 signal scale), so this first batch showed no informative PPO signal; it is startup evidence only, not efficacy evidence. The official test split remains untouched.

## Progress snapshot: unit auxiliary-loss run

At 2026-12-04 20:18 +08:00, the fresh run was active as PID 83148. Its last saved checkpoint was step 22,500 of 232,100 (9.69%, epoch 5), written at 20:15:22; checkpoint SHA-256 `35644b59d87fef6733f3ed676c3268a51eec2ee6a7dae23f35b4eec62119a3f1`. The checkpoint loads with `nce_weight=1.0`, `adversarial_weight=1.0`, and Flow, PatchGAN, and policy optimizer states present. GPU utilization was 96%, with 11,527/16,303 MiB in use; stderr was empty.

Elapsed launch-to-checkpoint time was 16,640 seconds, or about 0.740 sec/group. The resulting estimate is about 43.0 hours for the remaining 209,600 groups, approximately 2026-12-06 15:23 +08:00 if throughput holds. This remains provisional.

At the latest logged group, Flow loss was 0.04427, raw PatchNCE 0.04816, and adversarial loss 0.000271 (coefficients 1.0 each). Across groups observed so far, 99.90% had informative PPO signal; at group 22,500 the action reward exceeded zero-action by 0.0681 and fine support score by 0.1021. These are training diagnostics, not held-out image-quality evidence. The official test split has not been evaluated.

## Module and loss-log audit at step 26,000

The process remained active as PID 83148, with the step-26,000 checkpoint (SHA-256 `36d69b029ca900e0256caaf33edebc664770b3fc1c48e33403e46222bf65ec12`) loading the configured 1.0/1.0 coefficients and all three optimizer states. The stdout log contained 53 finite training records through group 26,000; stderr was empty. Comparing the step-1 smoke checkpoint with step 26,000 showed parameter changes in all stored tensors for the Flow network (189/189), PatchNCE encoder (42/42), PatchGAN critic (22/22), and PPO policy (6/6). The optimizer step counters were 26,000 for Flow and PatchGAN and 52,000 for PPO. This confirms optimizer activity, not each module's causal image-quality benefit.

Flow loss fell from 0.457 at the first batch to 0.0105 at group 26,000 (median 0.0319 over logged groups 5,001–26,000). PatchNCE fell from 4.307 to 0.0541 (median 0.0650 over the same interval). At group 26,000, the scalar generator-loss terms were approximately 0.01047 CFM, 0.05408 PatchNCE, and 0.000641 adversarial; thus the raw weighted scalar split was about 16.1%, 83.0%, and 1.0%. This is a loss-value ratio, not a gradient-norm ratio; it shows PatchNCE dominates the scalar objective under the new coefficients, while the adversarial scalar contribution is currently small.

PatchGAN needs follow-up: over logged groups 5,001–26,000, median discriminator loss was about 1.37e-5 and median generator adversarial loss about 3.54e-4. Its final BatchNorm layer's running-variance RMS rose from 0.836 at step 1 to 34.15 at step 26,000 (max 70.40); the preceding BatchNorm layer RMS was 9.09. All critic parameters changed, so it is not inactive, but these scales and tiny losses are consistent with possible saturation or train/eval-statistics mismatch. The critic is trained in train mode and the generator adversarial term is evaluated after switching it to eval mode. These logs do not prove failure; inspect real/fake logit distributions and the train/eval gap before claiming PatchGAN effectiveness.

PPO showed informative reward differences in 99.91% of observed groups, 52,000 accepted optimizer passes, and no KL rollback events. The 52 logged policy-versus-zero reward comparisons after startup were positive; at group 26,000 the difference was +0.133 reward and +0.161 fine-support score, with output RGB MAE 0.054. This establishes that the policy changes outputs and improves its training reward on those batches, not held-out or MAPS image-quality efficacy. No NaN/Inf, stderr error, or checkpoint/optimizer-state issue was found.

### Follow-up at group 26,500

The next checkpoint repeated the low PatchGAN-loss pattern: discriminator loss `1.69e-5`, generator adversarial loss `1.06e-3`; the latest 5,001–26,500 median losses are `1.43e-5` and `3.80e-4`. The CFM loss for this individual batch spiked to `0.299` after `0.0105` at group 26,000, while remaining finite; this is a per-batch fluctuation and should be judged by a moving window, not one record. With unit coefficients, the scalar loss split at group 26,500 was about 84.4% CFM, 15.3% NCE, and 0.3% adversarial. This confirms the loss-value fractions are highly batch-dependent. The PatchGAN warning remains open; no image-quality or isolated module-effect test has been run.

## PatchGAN train/eval mismatch: reproduced and repaired

The earlier preflight missed a required adversarial consistency gate. On the old step-27,000 checkpoint and one fixed cached training pair/noise, the same fake image produced mean critic logits `-11.58` in train mode and `+8.33` in eval mode; its softplus generator penalty changed from `11.58` to `0.000332`. This reproduces the sign flip and confirms that the logged low generator adversarial loss was not a reliable measure of the discriminator's training-mode judgment. The cause was PatchGAN BatchNorm running statistics: the discriminator update used train mode, then the generator adversarial loss used eval mode.

PatchGAN now uses GroupNorm, whose outputs do not depend on train/eval running statistics. Loading old checkpoints drops only the critic BatchNorm running buffers while retaining convolution and affine weights. Because the normalization changed, the old critic Adam moments are reset on the first migrated resume; Flow and PPO model/optimizer state remain intact. The migration is recorded in the run metadata.

Validation: all 74 tests passed, compileall and `git diff --check` passed. The regression test asserts identical train/eval logits and verifies old checkpoint/optimizer migration. `scripts/check_critic_mode_consistency.py` on the migrated step-27,500 checkpoint reported maximum mode gap 0.0; the same check on a step-27,600 checkpoint after the 100-group migration smoke also reported 0.0. The 100-group FP32 MAPS resume smoke completed, with finite losses at its last group (CFM 0.0827, PatchNCE 0.3316, adversarial 0.4821, critic 0.8515). This validates the code path and mode consistency, not image-quality efficacy.

The formal process was stopped at the complete step-27,500 checkpoint while this issue was repaired. The original file is preserved as `formal_step27500_pre_groupnorm_migration.pt` in the D-drive run directory (SHA-256 `728fde60685aaeaf04ec564410dd9b451afd659a096f195f7a43ed104407df80`). The full run should resume from that checkpoint under the repaired code, with only critic Adam state reset. The official test split remains untouched.

## Formal continuation after PatchGAN repair

After the GroupNorm migration and 100-group resume preflight passed, the formal process resumed from the preserved step-27,500 checkpoint at 2026-12-04 21:31:08 +08:00 (PID 91052), using code commit `b213e4005a3ed59fa229b00b8fd3af2bbaa8065f`. Flow and PPO optimizer states were restored; the critic optimizer was reset because its moments were trained with the old BatchNorm behavior. The process writes the next checkpoint at group 28,000; until then, the source checkpoint remains step 27,500. The pre-migration backup is preserved separately in the run directory.

## Clean formal restart with repaired PatchGAN

The diagnostic continuation from step 27,500 was stopped before a new formal checkpoint was written. The pre-migration step-27,500 checkpoint remains preserved and the prior BN run is marked superseded. To keep the full 40+10 result consistent, the corrected formal experiment now starts from scratch in `D:\2222\formal_mist_her2_fullpath_fp32_seed1234_nce1_adv1_groupnorm_20261204`, using GroupNorm throughout. It started at 2026-12-04 21:34:12 +08:00 as PID 73336, seed 1234, FP32/no-TF32, 4,642 official training pairs, with NCE/adversarial weights 1.0/1.0.

The repaired preflight included 74 passing tests, compilation and diff checks, a fresh-initialization one-group MAPS smoke, a mode-consistency check with zero logit gap, an old-checkpoint migration check, and a 100-group resumed smoke. The fresh formal first group had finite losses (CFM 0.4572, NCE 4.3065, discriminator 0.6869, generator adversarial 1.3914). Its PPO reward spread was below threshold, as expected for a single startup batch; this does not establish PPO efficacy. Checkpoints for this clean run will be saved every 500 groups. The official test split remains untouched.

For future preflight, run `python scripts/check_critic_mode_consistency.py --checkpoint <checkpoint> --cache <cache> --device cuda`; it compares real/fake critic logits in train and eval modes on the same cached pair and fails if the maximum logit gap exceeds `1e-5`.

### Runtime verification at clean-run step 5,500

The clean GroupNorm formal run remains active as PID 73336. The step-5,500 checkpoint loaded with the expected 1.0/1.0 coefficients. The added `check_critic_mode_consistency.py` was run against this checkpoint and one deterministic cached pair: real train/eval logits matched exactly, fake train/eval logits matched exactly, maximum logit gap was 0.0, and both generator adversarial penalties were 0.67570. At that training record, discriminator loss was 0.69166 and generator adversarial loss was 0.67687; the previous near-zero/mode-flip pattern did not recur. The checkpoint had finite tensors and stderr remained empty. This confirms resolution of the specific train/eval-statistics bug in the current run, not image-quality efficacy.

### Current log review at group 6,000

PID 73336 remains active. The step-6,000 checkpoint passed the same-pair PatchGAN mode check with maximum train/eval logit gap 0.0; train/eval generator adversarial penalties were both 0.76254. Across 13 logged records through group 6,000 there were no nonfinite values and stderr was empty. Median logged losses were CFM 0.0758, PatchNCE 0.0850, PatchGAN discriminator 0.6937, and generator adversarial 0.6769. PPO informative-signal fraction was 99.63% cumulatively, with 12,000 accepted passes and no KL rollbacks; the latest policy-versus-zero reward difference was +0.0451. These are training diagnostics only.

One isolated GAN spike occurred at group 500 (critic loss 0.00537, adversarial loss 4.3712). It did not persist in later records, where the two losses returned near 0.69/0.68. Keep monitoring moving-window statistics; this single early batch is not evidence of sustained instability. The previous train/eval running-statistics sign flip has not recurred.


### Module log review at epoch 2

The clean GroupNorm run is active at epoch 2. Across 16 logged records, Flow loss median was 0.0477 (latest 0.0248), PatchNCE median 0.0906 (latest 0.0963), discriminator loss median 0.6934 (latest 0.6959), and generator adversarial loss median 0.6766 (latest 0.8601). No logged loss was nonfinite and stderr is empty. The single early adversarial spike remains isolated; the latest adversarial value is elevated relative to its median but not accompanied by a discriminator collapse.

The latest checkpoint was rechecked with the same cached sample and fixed crop/noise seeds: real and fake critic train/eval logits matched exactly (maximum gap 0.0), and train/eval generator adversarial penalties both equaled 0.85990. PPO has informative signal in 99.987% of groups cumulatively, mean informative fraction 99.697%, 15,000 accepted optimizer passes, and no KL rollbacks. This supports healthy execution of the inspected paths; it does not establish image-quality benefit.

### Superseded run stop record — 2026-12-05

The previous clean GroupNorm run was stopped at the user's request to switch to the DAB-axis candidate. It stopped at epoch 4. The last complete checkpoint remains in `D:\2222\formal_mist_her2_fullpath_fp32_seed1234_nce1_adv1_groupnorm_20261204\formal.pt` (SHA-256 `1f5bb61fb8c26e9fe8832786992e98c370665b87bfb889d803d6656fc02792aa`); its log and stderr file were preserved. It is not used to initialize the DAB-axis run because the policy-control configuration differs. The new fresh run is recorded in the candidate branch report.
