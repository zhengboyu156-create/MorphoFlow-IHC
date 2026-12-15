# Formal training resource audit (2026-12-15)

## Scope and provenance

This audit measures the live no-palette spatial-DAB MIST-HER2 run without changing its objective or configuration. The exact checkpoint at step 35,000 was copied before pausing the process; training then resumed from the original checkpoint at the same step.

- Code: `4a58289fda998c82a3b2267ac9ba271da75c29a2`
- Checkpoint: `D:\2222\formal_mist_her2_resource_audit_20261215\checkpoint_step35000.pt`
- Checkpoint SHA-256: `E83801C3ABC84102C691C4B13E958C777428C634BD950F345E11C17BE5B3D0E3` (source and copy matched)
- Effective config SHA-256: `2c6ac8849934d96fa66721e9219206cfc80cfdbe86aa2dcb3c4773d286a894a1`
- Training cache index SHA-256: `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`
- Device: NVIDIA GeForce RTX 5070 Ti; FP32, TF32 disabled, 512 px crop, batch 1, 4 workers, 4 Euler steps.

The process was paused after the 35,000-update checkpoint was saved. An 8-pair policy screen and a 12-repeat alignment timing were run on the checkpoint copy. The formal run resumed from step 35,000 with the same command settings and config hash; its resume log is `D:\2222\formal_mist_her2_spatial_dab_seed1234_20261215\resource_audit_resume.stdout.log`.

## Findings

### Per-update compute

Source-path accounting gives 15 logical U-Net velocity evaluations in an ordinary PPO training update:

- Full-path PPO rollout: 4 full-path steps plus 6 recomputed suffix steps for its four leave-one-step-out counterfactuals, totaling 10.
- Generator update: one independent CFM bridge evaluation plus the four-step inference-equivalent generated path, totaling 5.
- The every-500-update policy-on/zero diagnostic adds 8 more velocity evaluations at that report point. Averaged across training, that is 0.016 evaluations per update, about 0.1% of the ordinary 15-call count.
- Activation checkpoint rematerialization adds 2 calls at retention 3, for 17 actual velocity forward invocations per ordinary update. The earlier retention-2 path uses 19. This matches the existing speed-ret-test accounting.

The same-GPU speed retest measured 0.83438 seconds/update at retention 3. A live 500-update interval from step 34,500 to 35,000 took about 430 seconds, or 0.86 seconds/update. These readings agree within run-to-run variation. GPU utilization during the live run was 82–96%, so the run is compute-bound rather than waiting on data workers.

### Spatial DAB registration cost

On one 512×512 cached training crop, the registration target builder was timed with two warmups and 12 CUDA-event repeats:

| Path | Median time | Confidence mean |
|---|---:|---:|
| 16 px RGB shift search, 49 tiles | 3.155 ms | 0.0088 |
| Search disabled (`max_shift=0`) | 0.583 ms | 1.0 by definition |
| Estimated incremental search cost | 2.572 ms | — |

The search accounts for about 81.5% of this target-building function, but only about 0.31% of a 0.834-second training update. The training log also reports zero pixels with alignment confidence at or above 0.5. This makes the search a low-confidence component, but removing it would save little end-to-end time and would change the spatial target; it is not a useful speed fix by itself.

### PPO policy-on versus zero-action

At the exact same step-35,000 checkpoint, policy-on, zero-action and equal-norm shuffled actions were compared using identical noise on eight cached training pairs. The screen took 11.8 seconds. It found a median policy-on versus zero-action reward difference of `+0.0134` in magnitude, median RGB01 MAE `0.0060`, median DAB MAE `0.0165`, and a median raw action-to-exploration-scale ratio of `5.77`. All eight training-pair reward differences favored policy-on. Repeated rendering with the same inputs and noise was byte-stable at the measured RGB8 level.

This confirms that the checkpoint's policy changes the output and is not numerically identical to zero-action. These are training images, only eight pairs; the screen is in-sample and descriptive, not evidence of held-out image-quality benefit.

The six periodic training-batch diagnostics from steps 32,500–35,000 tell a less favorable, noisy story: policy-on reward exceeded zero-action in 1/6 reports, with mean difference `−0.0189`. That conflicts with the eight-pair in-sample screen and prevents a claim that PPO is reliably helping. A frozen held-out cohort of at least 100 pairs is needed to judge value. Because PPO accounts for 10 of the 15 logical velocity evaluations, it is the largest potential runtime reduction if a matched evaluation later shows no benefit; disabling it now would change the formal method and is not justified by these diagnostics alone.

## Recommendation

No component was proven to be pure wasted work. The DAB search is measurable but too small an end-to-end cost to prioritize. PPO full-path counterfactual collection is the major cost center and currently has mixed reward diagnostics. Keep the locked training run unchanged; use a frozen, non-training cohort to decide whether PPO earns its compute before changing the algorithm in a future run. Retain the current 4 workers and activation retention 3 settings: the GPU is already highly utilized and the measured retention-3 path is faster.

This audit does not evaluate FID, SSIM, PSNR, Fiji Rave, or visual quality. The 8-pair comparison is not a held-out efficacy result.
