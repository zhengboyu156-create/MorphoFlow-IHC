# Corrective follow-up: spatial DAB and stripe diagnostics

## Evidence from the completed run

The archived step-232100 run used code from `194f05f`, before the candidate
changes in this branch. Its paired-image alignment confidence averaged about
`0.0046`, and roughly `0.65` of the match probability landed on the configured
search boundary. The run limited local alignment to 4 RGB pixels. Boundary probability depends on the number of available offsets.
A high value alone cannot establish the true displacement or the benefit
of a wider search.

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
   using the complete 2 px lattice described below. The paired matcher uses
   hematoxylin structure. The configuration must retain an interior of at
   least eight pooled pixels after both shift margins.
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

## Reproducing the preflight failures

The [first local preflight](https://github.com/zhengboyu156-create/MorphoFlow-IHC/blob/2536d5b9f62d592cecc4550ba50b00cd938fd927/artifacts/spatial_structure_dab_preflight_20261213/RESULTS.md)
tested `b60ac28`. Both failures reproduced with PyTorch 2.7.1 on CPU.

- The true translation was `(x, y) = (-10, 12)` RGB pixels. The 4 px grid
  omitted it. The best of 81 coarse candidates was `(8, 16)` with a
  correlation of 0.04956. The eight local refinements missed the true peak,
  whose direct correlation was 0.9999998. The soft estimate was
  `(1.11198, 1.06010)`, a maximum coordinate error of 11.11198 px.
  On the injected pattern the old target assigned a *lower* spatial error
  to displaced DAB (0.20435) than correctly positioned DAB (0.27786).
- The CLI test inherited a 16 px radius on a 32 px crop, leaving zero
  interior pixels. The spatial fixture now uses a 64 px crop and checks the
  16 px radius in the saved checkpoint. The production crop remains 512 px.

## Repair in `3df7338`

Paired H maps get a reflected binomial filter before 2× pooling. This
reduces sensitivity to whether a shift lands on a pooled sample. A grouped
convolution computes all 17 × 17 centered cosine scores per tile at once.
The target patch variance is computed from within-row and between-row
variances, so flat patches produce zero correlation. The overlap stride is
bounded by the valid tile interior to avoid gaps on small tiles.

The softmax receives Fisher-transformed correlations with endpoints clipped
by FP32 epsilon. This separates very strong neighboring matches while keeping
weak correlations close to their raw values. The peak and uniqueness
statistics still use raw correlations. The expected offsets are combined
across tiles by confidence and raised-cosine weights. The algorithm samples
DAB once using that displacement field, avoiding a broad mixture of shifted
DAB images when scores are diffuse. Pixels without support retain their
original pooled target. The matcher only prepares training targets for Flow
and PPO. The repair changes neither the candidate JSON nor the loss weights.

## Verification on CPU

Code revision `3df7338c975d148ee904f16527815e71c1e7cd8c`, Python 3.12.16,
PyTorch 2.7.1+cpu, pytest 9.2.0. Compilation, config checks, Git whitespace
checks and the full suite passed (145 tests). The original 2 px tolerance
is intact. The recovered coordinates were `(-10.000001, 12.000000)`.
Correctly positioned DAB now scores about `1.3e-14` error and displaced DAB
scores `0.54092`.

- On each of two 128 px synthetic textures (seeds 9 and 9527) we translated
  a paired H pattern and a rectangular DAB ring by every integer offset
  from -16 through 16 along both axes. All 1,089 shifts per texture were
  within tolerance. Maximum absolute coordinate errors were 0.293 px and
  0.202 px. The suite includes the seed-9527 sweep on CPU and, if available,
  CUDA, plus direct checks against centered cosine and flat targets.
- Four locally cached training pairs supplied 512 px crops with crop seeds
  1234–1237 per pair. For a known-shift check, we took the measured H&E
  hematoxylin map, rendered synthetic IHC with DAB concentration 0.4, and
  applied reflected shifts of `(-10,12)`, `(15,9)`, `(-16,16)` and `(0,0)`.
  All 64 crop/shift combinations were within 2 px (maximum 0.303 px).
- On the 16 actual paired crops, without synthetic shifts, mean alignment
  confidence was 0.01528. No pixel reached 0.5. Mean search-boundary
  probability was 0.21663. Confidence still favors the softer local comparison.
  These four pairs lack known correspondence. They cannot establish that
  membrane positions in different sections are correct.

### Joint update and resume

Both processes ran from the clean code commit on the four-pair training
cache with the unchanged `mist_her2_spatial_dab.json` profile, FP32, batch
one and seed 1234. We started fresh with `--groups 1` and resumed that
checkpoint with `--groups 2` into a second file. Both reached their targets.
The short CPU check used the ordinary joint CLI without `--maps-protocol`,
which requires the full training cache.

| Cumulative groups | Flow | Local DAB | Critic | PPO optimizer passes in process | Generator / critic skips |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.693313 | 0.428355 | 0.700287 | 2 | 0 / 0 |
| 2 | 0.525483 | 0.334749 | 0.669827 | 2 | 0 / 0 |

The resumed input hash matched the first output. Adam steps advanced from
1 to 2 for Flow and the critic, and from 2 to 4 for the policy. All three
networks changed parameters. Both checkpoints loaded with finite Adam
moments of the expected shapes. No nonfinite generator or critic gradients
were reported.

| Local artifact | SHA-256 |
| --- | --- |
| Candidate JSON, LF | `8004e9b64729fe041c99d983fb191c4faf0ee62e916950a16db548f13e3bb03b` |
| Four-pair cache index | `ff89de88a7fdbe78ce0995613a18a22a6bf3c753cf93afe40fd3d152eb4383e0` |
| Group 1 | `b17df43441e815fc4c68943a197e0c3ab8e58ca0418171664b1ebab01ae21483` |
| Group 2 | `70c58fcab1aa3be486ce603142c684894f3b976aa05afe5f98aea9d65a99bda1` |

The Windows preflight JSON hash (`635438cd…`) is reproduced by converting
the LF checkout to CRLF. Weights and images stay outside the repository.
The 100-group CUDA run, native-image quality, stripe reduction, FID and
Fiji Rave remain unverified for this repair.

[Local Codex CUDA preflight](LOCAL_CODEX_SPATIAL_STRUCTURE_DAB_PREFLIGHT_20261213.md)
