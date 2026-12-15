# Flow detail in stain coordinates

The previous centered objective transforms a stain velocity error by the
stain basis before computing detail. The result is RGB optical density, so
weighting its second channel weights green OD rather than DAB. The candidate
keeps the regional error in RGB OD and computes centered detail in the
original H, DAB and residual stain coordinates. Only the DAB detail receives
the expression weights. Each window uses its weighted mean for centering.

The endpoint spatial distance, PatchNCE, adversarial objective and PPO are
unchanged from the preceding candidate. The two Flow components use different
coordinate metrics, so their sum is not a decomposition of a single RGB MSE.
Stain coefficients can be sensitive to the choice of stain basis. This change
does not establish improved membrane localization or image quality.

The opt-in profile is `mist_her2_spatial_dab_stain_detail.json`. Existing
profiles retain their previous objective. Run the regression suite and use
the screen described in `LOCAL_CODEX_CENTERED_DAB_SCREEN_20261215.md` with
`mist_her2_spatial_dab_separate_gradients.json` as the first arm and the new
profile as the second. Use fresh runs with matched cache, seed and budget.
Record FID, Fiji Rave, Rc, Rp, runtime and peak GPU memory. Keep official test
images out of selection. Do not resume a running experiment with this profile.
