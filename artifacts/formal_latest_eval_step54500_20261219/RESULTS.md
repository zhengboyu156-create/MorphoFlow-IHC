# Interim official MIST-HER2 evaluation, step 54,500

- Checkpoint snapshot SHA-256: `406c17c522e0d5ff26deba4fd3b5aa7ed95fd4485a06824d27fb0ad032b82c18`
- Checkpoint step: `54500` (epoch 12 in progress)
- Official MIST-HER2 test pairs: `1000`
- Prediction files present: `0`
- Fiji Rave was computed by the installed Fiji executable. Rc = `0.909977707794633` and Rp = `0.284655673087308`.
- Metrics: SSIM `0.170536380755372`, PSNR `13.5296337041769`, FID `72.1192974499369`, Fiji Rave `0.597316690440971`.
- Evaluation ran concurrently with training. The checked-out evaluation script validated full Fiji CSV coverage and completed the metric summary, though Fiji returned exit code 1 for each batch. This return-code anomaly is retained in the logs and summary.
- This is an intermediate checkpoint measurement, not the final epoch-50 MAPS evaluation. The official test result must not be used to tune the model.
- Prediction directory remains on D: at `D:\2222\formal_latest_checkpoint_eval_20261219\results\predictions`. Images and model weights are not included in this Git artifact.

Additional DAB distribution metrics and software/checkpoint provenance are in `summary.json`. Per-image rows are in `per_image_metrics.csv`.

