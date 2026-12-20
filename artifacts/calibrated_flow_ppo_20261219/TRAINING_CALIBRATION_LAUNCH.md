# Training stop, calibration, and restart record — 2026-12-19

## State

- The previous formal process was stopped after saving its latest complete checkpoint at step 65,000 (about 14.00 epochs at 4,642 training pairs per epoch). The preserved checkpoint is on local D: with SHA-256 `2cd24b1ac4c4f0b74df81074db84fff30d5043b21eb85788c4685a46d61c68b8`.
- New code is exactly commit `4b4ad0994776f8baff93aba04d7fa8330a43763c`.
- No prior checkpoint was loaded into the new training run. The old checkpoint was used only for offline scale calibration.
- Calibration inputs were 32 deterministic 512×512 paired crops sampled without replacement from the cache's 4,642 `split=train` entries. The cache index SHA-256 is `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`. No test entries were included.

## Calibrated coefficients

Generator coefficients from median shared-U-Net gradient norms were spatial DAB `0.0179146857`, PatchNCE `0.8469410656`, and adversarial `0.0740432300`. The measured median norms were bridge `0.3167408765`, spatial `17.6805153796`, NCE `0.3739821924`, and adversarial `4.2777830799`.

PPO auxiliary coefficients from paired full-path and step-2-zeroed counterfactual endpoints were spatial DAB `0.2047948123` and color style `6.3011846781`. Median absolute changes were mass `0.0094465381`, spatial `0.0461268425`, and color `0.0014991686`.

The color coefficient is relatively large because the measured color-distance change was small. These ratios equalize measured component scales on this 32-crop sample. They do not establish that the weights are optimal or improve FID/Rave. Calibration used a trained step-65,000 checkpoint while the restarted run uses random initialization, so early-training gradient and action distributions may differ from the calibration point.

## Preflight

- Targeted calibration regression tests: 12 passed.
- One CUDA joint update with the calibrated config: completed, checkpoint saved and reloaded by inference.
- No generator or critic update skips, no non-finite gradients, no PPO KL rollback. PPO reported signal fraction `0.8828` and KL `3.78e-6` in that single update.
- Single-image 1024×1024 CUDA inference completed and returned an RGB image of the expected dimensions.
- This smoke test is one update, about `0.00022` epoch, and is an engineering check only. It is not a quality or PPO efficacy result.

## New formal run

- Started 2026-12-19 at approximately 15:51 local time from random initialization.
- Dataset: official MIST-HER2 train split, 4,642 paired images; the 1,000-image official test split is excluded from training.
- MAPS protocol, 512×512 paired random crops, batch 1, FP32, TF32 disabled, 50 epochs (40 constant-LR + 10 decay), seed 1234.
- Runtime flags: `--workers 4 --retain-flow-activations 2 --save-every 500 --no-time-limit`.
- Effective configuration SHA-256: `4eddd376951333eca6ae2b3433e77d024bdfec3d80b74e8e2a2c3d29244d024d`.
- Local process PID at launch: 35760.
- Local output and rolling checkpoint: `D:\2222\morphoflow_calibrated_ppo_20261219\formal\`.
- At launch, another CycleGAN inference process was using the same GPU. The RTX 5070 Ti showed roughly 12.7 GB / 16.3 GB memory and 88% GPU utilization shortly after launch. This may reduce throughput and leaves less VRAM headroom.

The live training log and final checkpoint will be archived after completion. This record does not claim image-quality improvement.

## First checkpoint progress

At 2026-12-19 16:00 local time, the new run reached step 500 of 232,100 (0.108 epoch-equivalent) and saved a checkpoint. SHA-256: `b79901a4a962e8fef325441f779e4aedb5d17e50273f0fc1e2be66c0f097acef`. The checkpoint reload succeeded. The logged update had PPO signal fraction 0.9375 and KL `4.10e-10`; generator/critic skipped updates, non-finite gradients, and gradient-alignment fallbacks were all zero.

The first 500 updates took about 561 seconds, or 1.12 seconds per update. A linear estimate is roughly 72 hours remaining at that observed rate. The estimate includes concurrent GPU inference and is provisional. The two printed loss observations are too sparse and sample-dependent to establish convergence.

## Progress and anomaly review at step 8,000

At 2026-12-19 18:03 local time, PID 35760 was still active. The latest checkpoint is step 8,000 of 232,100, equal to 1.7234 epoch-equivalent. Its SHA-256 is `864a17e9ada0fa0cc88d955b70a28371dbe30bfcae7ae8cdeef6239ad46a4ae3`. From launch to this checkpoint, the measured mean was about 0.962 seconds per update, giving a provisional remaining estimate near 60 hours, or around 2026-12-22 06:00 local time if speed holds.

Across 17 logged points, flow loss moved from 0.4028 to 0.0869 and NCE from 2.2621 to 0.0669. Adversarial and critic losses fluctuate, as expected for alternating GAN updates. These sparse sampled losses do not prove convergence. No logged generator/critic skipped updates, non-finite gradients, gradient-alignment fallbacks, or KL rollbacks were found. PPO signal fraction remained high.

Two efficacy warnings deserve follow-up. DAB alignment confident fraction was zero at every logged point, and mean alignment confidence stayed low (0.0077–0.0256). At the latest logged group, the policy-on reward was 0.00915 below zero-action, with DAB absolute error 0.2449 versus 0.2069. Five of 17 logged policy-on versus zero-action reward differences were negative. These are training-batch diagnostics and do not by themselves establish validation-set failure, but they show PPO benefit is not consistently positive yet. No training stop was triggered by this review.

## Interruption and recovery on 2026-12-20

The foreground-launched training process was no longer present after the previous Codex turn ended. The training log contains no traceback, CUDA out-of-memory message, non-finite-gradient event, skipped optimizer update, or target-reached event. The rolling checkpoint and final log record agree on step 28,500. The immediate cause is consistent with the training process being tied to the foreground command session. This was a process-launch persistence issue, not a model/runtime exception found in the log.

Before recovery, `joint.pt` was copied to `joint_pre_resume_step28500.pt` with SHA-256 `9706955622fb11b8a5be1f03a3d9a10856a38ef27ac0442d1931a7eac73ee7aa`. A hidden persistent PowerShell process restarted the same command, config, cache, seed, precision, worker count, and activation-retention setting with `--resume` from that checkpoint. Startup log confirms it loaded step 28,500 and retained the 232,100-update target with the same effective configuration SHA-256 `4eddd376951333eca6ae2b3433e77d024bdfec3d80b74e8e2a2c3d29244d024d`. At 00:47 local time the resumed Python PID 496 was active on CUDA.

## Progress snapshot at step 101,000

At 2026-12-20 16:23 local time, the resumed background process remained active. The latest saved checkpoint is step 101,000 of 232,100, or 21.76 epoch-equivalent. The last ten logged flow-loss values had median 0.00855 and NCE median 0.06055. GAN losses continued fluctuating. No skipped generator/critic updates, non-finite gradients, alignment fallbacks, or KL rollbacks were logged. PPO signal fraction was 0.992 at the latest sample. The last ten policy-minus-zero reward differences had median +0.0342, with two negative samples.

The registration-confidence warning persists. Confident fraction remains zero and latest mean confidence is 0.0140. This indicates weak local registration-derived confidence even though runtime training is stable. Since resume, observed throughput averages about 0.77 seconds per update, which implies roughly 28 hours remaining if sustained. This ETA is provisional.
