# Separate auxiliary gradient projection

The candidate keeps the three generator losses and their configured weights.
On the shared U-Net parameters it obtains the flow, PatchNCE and adversarial
gradients. For each auxiliary gradient `a` and nonzero flow gradient `f`, it
removes the component opposing `f`:

`P_f(a) = a - min(0, dot(a,f)) / dot(f,f) * f`

It sums the projected auxiliary gradients and applies the existing norm cap
before adding the flow gradient. This prevents an opposing component of one
auxiliary loss from being hidden by the other before projection. The combined
auxiliary update can still contain conflicts between the two auxiliary losses.
The projection is in Euclidean gradient space. AdamW momentum, preconditioning
and weight decay can change the direction of the actual parameter update.
The flow gradient includes the configured endpoint DAB term.

This is an optional adaptation of gradient projection ideas, with flow as the
reference direction. It changes the update rule. It does not establish a
globally optimal solution or guarantee better image quality. It adds one
PatchNCE gradient pass through the shared generator when both auxiliary
losses are active. GPU time and memory have not been measured.

The profile `mist_her2_spatial_dab_separate_gradients.json` enables the mode.
Existing profiles retain combined projection. To screen it, follow
`LOCAL_CODEX_CENTERED_DAB_SCREEN_20261215.md` with the relative objectives
profile as the first arm and the separate gradients profile as the second.
Use fresh matched runs, the same frozen pilot cache, split, seed and budget.
Record runtime, peak memory, FID, Fiji Rave, Rc and Rp. Keep the ongoing
formal run on its original configuration. A short screen is exploratory.
