# PPO tissue-white guard

The prior PPO reward compared 128 px regional DAB support and amount. It had no term for saturated output channels. In the frozen development recheck, policy-on output increased the fraction of reference-tissue pixels with any RGB channel at 255 by 1.46 and 2.08 percentage points for the two seeds.

`Config.policy_white_tolerance` defaults to `0.01`, matching the screening limit. During PPO candidate scoring, the code measures the fraction of reference tissue pixels with any generated RGB channel that rounds to 255 in the evaluator’s uint8 conversion. It computes the candidate-minus-zero-action difference for the same H&E, reference IHC and noise. Differences within tolerance do not change reward. Above tolerance, the reward is reduced by the excess divided by the tolerance. This makes the existing one-percentage-point limit visible to group ranking without adding a tunable loss coefficient.

The zero-action rollout adds one final trajectory per training sample. Policy diagnostics now log `mean_minus_zero_tissue_white_fraction` and `mean_minus_zero_guarded_reward` alongside the raw regional reward.

This change affects PPO learning only. It does not alter an already saved policy. Train a new joint checkpoint before evaluating the guard. Verify tissue-white fraction alongside SSIM, PSNR, FID and Fiji Rave on an untouched development batch before advancing the run.
