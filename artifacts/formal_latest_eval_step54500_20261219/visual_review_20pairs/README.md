# 20-pair visual review

The 20 examples are a deterministic random sample, four from each quintile of real-reference Fiji IntDen among the 1,000-pair step-54,500 evaluation. Selection seed: 20261219. Every panel shows paired HE, real IHC, and prediction. Rows report the generated-vs-real Fiji IntDen percentage and 4x4 DAB block MAE.

This stratified sample is for visual review, not an unbiased estimate of full-cohort image quality. In the complete 1,000-pair per-image table, generated Fiji IntDen was below the real-IHC value in 800 cases, above it in 200 cases, with median relative difference -42.8%. Fiji IntDen is an image-level intensity statistic, not cell-level HER2 membrane scoring. Paired sections may have local registration differences.

Prediction checkpoint: step 54,500, SHA-256 `406c17c522e0d5ff26deba4fd3b5aa7ed95fd4485a06824d27fb0ad032b82c18`.

Standalone generated PNGs are included under predictions/. IMAGE_MANIFEST.csv maps each PNG to its paired HE/IHC file, records all three SHA-256 hashes, and includes the per-image Fiji/DAB diagnostics. Full cohort evaluation summary, per-image table, provenance and evaluation logs are archived in the parent step-54,500 artifact.
