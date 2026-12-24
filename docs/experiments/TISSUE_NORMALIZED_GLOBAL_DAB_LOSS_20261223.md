# Tissue-normalized global DAB loss candidate

## Motivation

The evaluated step-165000 checkpoint showed heterogeneous DAB amount errors. The existing run configuration had `flow_dab_mass_weight=0` and no tissue-normalized endpoint amount term. The local contour-area term remains useful for regional amount and structure, while a complementary global amount term can target per-image staining depth.

This is an unvalidated candidate. It does not establish that the added term improves image quality, policy efficacy, FID, or Fiji Rave. It must be trained and evaluated as a separate run.

## Objective

Let `d_pred` and `d_ref` be the DAB optical-density maps from the already-generated endpoint and paired IHC. Select each image’s tissue pixels with its own fixed mask, obtained from the corresponding H&E or IHC image. For marker scale `s`, transform the nonnegative DAB optical densities with `asinh(d/s)`, sort each image’s tissue values and compare 32 equally spaced midpoint quantiles with a symmetric smooth-L1 penalty. Average quantile errors within each image, then average valid images.

```text
q_pred = quantile_32(asinh(d_pred[M_HE] / s))
q_ref  = quantile_32(asinh(d_ref[M_IHC] / s))
L_global,i = mean_q(smooth_l1(q_pred - q_ref, beta=1))
L_global = mean_valid_images(L_global,i)

L_flow = L_CFM + 1.0 * L_spatial_DAB + 1.0 * L_global
L_generator = L_flow + 1.0 * L_PatchNCE + 1.0 * L_adversarial
```

The default `beta=1` is applied to the dimensionless transformed difference. The candidate uses the configured per-marker scale (`HER2=0.35`). The penalty is symmetric around the reference distribution and smooth near zero. It compares intensity distributions within each image and cannot cancel weak and strong tissue pixels through one mean. It is permutation-invariant and cannot locate membrane staining. Existing local spatial and contour supervision is retained.

## Reuse and runtime

The loss reuses the four-step generated endpoint, its existing DAB decomposition, and the cached reference DAB target. H&E and IHC tissue masks are prepared once per paired batch and reused by PPO white-fraction diagnostics. No additional U-Net forward, flow trajectory, or critic pass is introduced. The added arithmetic consists of tissue-mask reductions, `asinh`, and smooth-L1. GPU runtime impact has not yet been measured.

## Compatibility

The new `flow_dab_global_weight` setting is separate from the historical `flow_dab_mass_weight` setting. Existing configurations retain their old behavior. The new candidate keeps the existing local DAB, CFM, PatchNCE, adversarial, and PPO settings and sets only `flow_dab_global_weight` to `1.0`.

Candidate configuration: `configs/mist_her2_local_depth_global_mass_pilot.json`.

Do not resume a checkpoint trained without this objective as if it had used the new objective. This candidate has not been run as a GPU preflight or a quality experiment.


## Per-image and within-image cancellation review

The mean-only version allowed weak and strong tissue regions inside one crop to cancel before the robust penalty. The revised term samples a fixed 32-point quantile grid after sorting each image’s transformed DAB tissue values. Each valid image receives its own nonnegative distribution error before batch reduction. This detects same-mean distributions in regression tests. At batch size one, every training update evaluates one image. The term does not guarantee all images fit, and it is spatially permutation-invariant. Measure per-image tail performance and local membrane structure after training.
