# Training log and loss-curve archive

This archive contains analysis for the completed 50-epoch MorphoFlow-IHC spatial-DAB sensitivity run, seed 1234.

- `TRAINING_LOG_ANALYSIS.md` summarizes logged loss behavior and anomalies.
- `loss_curves_and_anomalies.png` and `.pdf` plot five training losses plus PPO KL and reward diagnostics.
- `loss_curve_points.csv` contains 466 deduplicated log records.
- `summary_stats.json` contains machine-readable counts and extrema.
- `logs/` contains all eight non-empty training stdout segments. Corresponding stderr logs were empty.
- `run_manifest.json` records the effective config, data/cache hashes, run schedule and final checkpoint SHA-256. The checkpoint itself is excluded.
- `UPLOAD_SHA256SUMS.csv` hashes every included artifact.

The training launcher did not record the source-code commit in the captured stdout. The manifest states this explicitly rather than inferring code provenance from the archive branch. No weights, prediction images, or feature arrays are included.
