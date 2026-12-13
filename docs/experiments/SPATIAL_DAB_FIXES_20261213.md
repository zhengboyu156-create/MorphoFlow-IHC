# Corrective follow-up: spatial DAB and stripe diagnostics

## Evidence from the completed run

The archived step-232100 run used code from `194f05f`, before the candidate
changes in this branch. Its paired-image alignment confidence averaged about
`0.0046`, and roughly `0.65` of the match probability landed on the configured
search boundary. The run limited local alignment to 4 RGB pixels. This is
direct evidence that the matcher was frequently censored by its search range;
it is not evidence that wider alignment alone will improve generated images.

The exploratory stripe report found excess row energy around 7–9 px and a
deficit around 24–40 px. That pattern does not support attributing the artifact
to the 32 px PPO region lattice. The U-Net already used an anti-alias option,
but that option only averaged 2x2 cells, a weak stride-2 low-pass filter.

## Changes in this follow-up

1. **U-Net downsampling:** add a fixed separable 3-tap binomial low-pass
   before the existing 2x2 average in the candidate profile. The average
   keeps the prior half-pixel sampling phase and feature geometry; the fixed
   filter adds no parameters or checkpoint keys. Configurations without the
   new `antialias_filter` field retain the prior box filter, so old checkpoints
   do not silently change their sampling operator.
2. **Local DAB registration:** search to 16 RGB pixels in the candidate profile
   using a coarse 4 px grid and local refinement at 2 px spacing. This covers
   the wider search with a small correlation set instead of 289 sequential
   offset evaluations. Configuration validation now measures the shift margin
   in pooled-image pixels and verifies that the matcher retains an 8 px pooled
   interior.
3. **Expression-weighted CFM:** keep the regional signed-mean objective intact
   and apply bounded expression weights only after squaring the pixel-detail
   error. This avoids cancelling positive and negative residuals by applying a
   spatial weight before regional pooling.
4. **PPO field:** the candidate returns to the legacy regional policy field.
   The completed-run frequency evidence did not implicate its 32 px action
   lattice, while a dense per-pixel policy greatly increases PPO action and
   likelihood tensors. Dense policy mode remains an opt-in code path and is
   not selected by the candidate training profile.
5. **Stripe probe:** retain edge measurements and add 7, 9, 24, 28, 36, and
   40 px periods around the bands seen in the exploratory report.

The generator still has the same three top-level losses. No new loss or
hard rejection gate was added. Existing local DAB spatial distance remains the
same intensity-plus-edge formula shared by the flow path and the PPO reward.

## Validation status

The added tests cover: 12 px synthetic paired-image translation recovery;
configuration geometry; reduced period-4 alias energy while preserving
constant fields; expression-weighted pixel-error arithmetic; and stripe
periods 7, 9, 24, and 40 px plus existing edge/32/64 px cases.

This workspace does not include PyTorch or TorchCFM, so runtime tests and CUDA
profiling cannot be executed here. Static compilation, JSON parsing, and Git
whitespace checks are required before publishing. Passing those checks does
not establish lower FID, higher Fiji Rave, or reduced stripes on MIST-HER2.
The modified filter and matcher need one short local CUDA preflight and a
matched fixed-input evaluation before the candidate is used for a new formal
run. Existing checkpoints were trained with the old downsampling filter and
4 px alignment configuration; this code change is not an inference-only fix
for those weights.
