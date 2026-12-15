# State conditioned Flow detail

The previous Flow detail weights used the paired IHC endpoint. At a fixed
time, intermediate state, H&E and marker, different conditional target
velocities can have different weights. Weighted regression can then prefer
a velocity different from the conditional mean required by the sampled
probability path.

The candidate computes the DAB detail weights from the intermediate state
and time. It interpolates between uniform weights at time zero and the
state based expression weights at time one. Regional RGB OD and weighted
centered stain detail remain the two parts of the bridge objective.

For fixed conditioning information `c = (t, x_t, H&E, marker)`, the bridge
loss has the form `E[(v - u)^T M(c) (v - u) | c]`. If `M(c)` is positive
definite, fixed with respect to the model parameters, and the expectations
exist, the unconstrained minimizer is `E[u | c]`. The conditional mean
property concerns the bridge regression. Endpoint DAB supervision, PatchNCE,
adversarial training, policy updates and gradient projection change the
full training problem. The interpolation in time is a design choice and
has no proven advantage for image quality.

The new profile `mist_her2_spatial_dab_state_detail.json` is opt in. It does
not change existing profiles. The synthetic regression test checks the
conditional mean property and shows a case where endpoint weighting shifts
it. Run the regression suite and compare fresh runs using the preceding
stain detail profile and the new profile with matched cache, seed and
budget. The screen procedure is in `LOCAL_CODEX_CENTERED_DAB_SCREEN_20261215.md`.
Record FID, Fiji Rave, Rc, Rp and runtime. The screen is exploratory.
