# MAPS comparison at epoch 9

Both checkpoints are from the end of epoch 9 at 41,778 training groups. They use seed 1234, the same 4,642-pair training cache, the same 50-epoch schedule, and the same 1,000-pair official MIST-HER2 evaluation cohort. Evaluation used native 1024 x 1024 images, deterministic per-pair noise, FP32 with TF32 disabled, the same evaluator code, and policy enabled.

| Metric | Previous version | Fresh sensitivity version | New minus previous |
|---|---:|---:|---:|
| SSIM, higher is better | 0.210883 | 0.200245 | -0.010639 |
| PSNR dB, higher is better | 13.906741 | 13.884275 | -0.022467 |
| FID, lower is better | 97.894212 | 112.099831 | +14.205619 |
| Fiji Rave, higher is better | 0.581600 | 0.568071 | -0.013529 |

The new sensitivity version scores lower on SSIM, FID, and Rave at the same epoch. PSNR is nearly unchanged, lower by 0.0225 dB. The Rave components also declined slightly. Rc changed from 0.877469 to 0.854188, and Rp changed from 0.285732 to 0.281954. Tissue white fractions were very small in both runs, 0.00000330 and 0.00000536.

The previous checkpoint used the default exact counterfactual estimator. The fresh checkpoint uses `frozen_flow_cv` with a 0.25 exact-correction probability. All core data, seed, schedule, and loss settings match. The previous launch used `--retain-flow-activations 2`; the fresh launch used `--retain-flow-activations 3`. That optimization is intended to preserve model updates, but it is another implementation difference in this comparison.

This is a single-seed diagnostic on the official test cohort that has already been used for checkpoint monitoring. It describes these two epoch-9 checkpoints and does not establish statistical significance or generalization to an untouched cohort. Fiji returned code 1 for each evaluation, while both table completion markers and the 1,000-row image coverage checks passed.

The training run was resumed after evaluation from step 42,000. The archive contains metrics, prediction provenance, Fiji tables, and stdout logs. It excludes model weights and prediction images.

Local prediction folders are `D:\\2222\\morphoflow_epoch09_samecohort_comparison_20261216\\previous_version_epoch09\\results\\predictions` and `D:\\2222\\morphoflow_epoch09_samecohort_comparison_20261216\\fresh_sensitivity_epoch09\\results\\predictions`.
