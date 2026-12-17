# Local shift structure pilot

The previous cross-stain recheck found low hematoxylin similarity. A larger
confidence score alone cannot establish correspondence. This opt-in pilot
keeps the existing three generator objectives and changes the local DAB
distance used by Flow and PPO. It compares OD and its spatial derivatives
over a 5x5 pooled neighborhood at nine bounded offsets. A displacement
penalty favors zero offset. The maximum offset is 4 RGB pixels per axis.
This does not recover anatomical registration or certify membrane localization.

## CPU checks

On four locally available training pairs, two fixed 512px crops per pair
were used. DAB maps were perturbed directly, with no trained generator.
Mean interior distances are shown below.

| Perturbation | Pointwise structure | Local shift structure |
|---|---:|---:|
| Identity | 0 | 0 |
| 4px shift per axis | 0.090741 | 0.001967 |
| 24px shift per axis | 0.147984 | 0.096202 |
| Constant mean | 0.097719 | 0.054819 |
| Pixel shuffle | 0.280813 | 0.227803 |

These are controlled perturbations of reference maps. They establish bounded
tolerance in this sample, not better predicted images. The local score can
also forgive incorrectly positioned staining within its search radius.

The full CPU test suite passed 236 tests, including a small joint update
with the new metric. Compilation and diff checks passed. A standalone
256x256 CPU forward/backward timing was approximately 71 ms for the local
metric and 7 ms for pointwise structure, one thread. GPU speed and memory
remain unmeasured. This is not an end-to-end training timing.

The pilot profile is `configs/mist_her2_spatial_dab_local_shift_pilot.json`.
It is opt-in and changes the training objective. The existing checkpoint
migration tool only accepts the earlier stability profile and intentionally
rejects this changed objective. No active training was modified. The pilot
has no measured FID or Rave improvement.
