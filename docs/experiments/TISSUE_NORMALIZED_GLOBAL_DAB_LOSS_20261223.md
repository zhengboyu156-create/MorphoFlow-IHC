# Tissue-normalized global DAB loss candidate

## Motivation

The evaluated step-165000 checkpoint showed heterogeneous DAB amount errors. The existing run configuration had `flow_dab_mass_weight=0` and no tissue-normalized endpoint amount term. The local contour-area term remains useful for regional amount and structure, while a complementary global amount term can target per-image staining depth.

This is an unvalidated candidate. It does not establish that the added term improves image quality, policy efficacy, FID, or Fiji Rave. It must be trained and evaluated as a separate run.

## Objective

Let `d_pred` and `d_ref` be the DAB optical-density maps from the already-generated endpoint and paired IHC. Compute each mean within its own tissue mask, obtained from the corresponding H&E or IHC image. For marker scale `s`, compare the transformed means with a symmetric smooth-L1 penalty.

```text
m_pred = sum(M_HE * d_pred) / max(sum(M_HE), 1)
m_ref  = sum(M_IHC * d_ref) / max(sum(M_IHC), 1)
z_pred = asinh(m_pred / s)
z_ref  = asinh(m_ref / s)
L_global = mean_batch(smooth_l1(z_pred - z_ref, beta=1))

L_flow = L_CFM + 1.0 * L_spatial_DAB + 1.0 * L_global
L_generator = L_flow + 1.0 * L_PatchNCE + 1.0 * L_adversarial
```

The default `beta=1` is applied to the dimensionless transformed difference. The candidate uses the configured per-marker scale (`HER2=0.35`). The penalty is symmetric around the reference amount and smooth near zero. Existing multi-scale local amount and contour supervision is retained. The new term only adds whole-tissue amount calibration to avoid duplicating the local area terms.

## Reuse and runtime

The loss reuses the four-step generated endpoint, its existing DAB decomposition, and the cached reference DAB target. H&E and IHC tissue masks are prepared once per paired batch and reused by PPO white-fraction diagnostics. No additional U-Net forward, flow trajectory, or critic pass is introduced. The added arithmetic consists of tissue-mask reductions, `asinh`, and smooth-L1. GPU runtime impact has not yet been measured.

## Compatibility

The new `flow_dab_global_weight` setting is separate from the historical `flow_dab_mass_weight` setting. Existing configurations retain their old behavior. The new candidate keeps the existing local DAB, CFM, PatchNCE, adversarial, and PPO settings and sets only `flow_dab_global_weight` to `1.0`.

Candidate configuration: `configs/mist_her2_local_depth_global_mass_pilot.json`.

Do not resume a checkpoint trained without this objective as if it had used the new objective. This candidate has not been run as a GPU preflight or a quality experiment.
