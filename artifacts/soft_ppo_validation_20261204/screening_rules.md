# Frozen engineering screening rules

Frozen before this run's evaluation, using the execution document dated 2026-12-03. Metrics are compared separately for seeds 1234 and 5678; do not pool seeds to hide a per-seed failure. Each contrast is directional and uses the evaluator's existing definitions, identical 123-pair frozen pilot-dev set, and inference seed 1234.

For each declared contrast (PPO training arm with policy disabled vs zero-action; each PPO checkpoint policy-on vs policy-off; Full-path vs guarded under policy-off and policy-on), the treated condition must satisfy all of:

- Fiji Rave increase >= +0.010.
- Rc decrease <= 0.010 and Rp decrease <= 0.010.
- SSIM decrease <= 0.005.
- PSNR decrease <= 0.20 dB.
- FID increase <= 2.0.
- Reference-tissue white saturation fraction increase <= 0.010 absolute (1 percentage point).
- H&E edge cosine decrease <= 0.005.

These are exploratory engineering gates, not clinical thresholds. A contrast passes only if each applicable seed satisfies every bound. Results from this repeatedly inspected 123-pair/16-prefix development set are diagnostic only and cannot authorize formal 50-epoch training or official-test tuning.
