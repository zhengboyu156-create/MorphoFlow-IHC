# Relative generator objectives

The candidate retains the centered OD flow objective and the OD structure
distance. PatchNCE weights each off-diagonal negative by
`1 / (1 + max(0, cosine(source_i, source_j)))`. The source descriptors are
detached. Weights remain between 0.5 and 1, keeping every negative in the
contrastive denominator. Similar tissue can still contain distinct cells.

The adversarial candidate uses relative logits. The critic compares each
real logit with the mean fake logit and each fake logit with the mean real
logit. The generator reverses the relative classification objective and
retains the gradient through the fake mean. Critic label smoothing remains
configured as before. The generator requires one additional real critic
forward per update. The effect on throughput and image quality is unmeasured.

The three generator terms and their outer weights remain unchanged. Existing
profiles retain uniform PatchNCE negatives and the non-saturating adversarial
objective. The new profile is `mist_her2_spatial_dab_relative_objectives.json`.
It requires a fresh run for a matched comparison with
`mist_her2_spatial_dab_structure.json`.

Run the CPU regression suite and compile check. For an exploratory GPU screen,
follow `LOCAL_CODEX_CENTERED_DAB_SCREEN_20261215.md` using the structure profile
for the first arm and the relative objectives profile for the second. Use the
same frozen pilot cache, development split, seed, group budget and inference
noise. Report FID, Fiji Rave, Rc and Rp, and inspect matched images for depth,
membrane detail and bands. Record runtime and peak GPU memory. A short screen
does not establish a full training improvement. Avoid changing a running
experiment's objective on resume.
