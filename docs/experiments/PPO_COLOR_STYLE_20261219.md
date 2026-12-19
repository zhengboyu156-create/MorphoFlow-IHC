# PPO color-style candidate

The candidate adds an opt-in color distance to the existing regional DAB and spatial DAB reward. Generator losses, policy action space, Euler steps and U-Net calls are unchanged. Existing configs retain the previous reward with `policy_color_style_weight=0`.

## Objective

`R = 1 / (1 + D_mass + w_spatial D_spatial + w_color D_color)`.

Color is measured in normalized CIE Lab after 4x area downsampling. Reference-derived tissue and background masks are fixed for both images. At 32-pixel, reward-region and whole-image scales, the distance compares each class's regional Lab means and standard deviations using a smooth absolute error. The class weights are normalized per image, and scales are averaged. This is a moment-based approximation to color style, not a full histogram or Wasserstein distance.

The same additive color error map is included in the spatial counterfactual credit calculation. Color statistics are computed once for the reference crop and reused for endpoint evaluations. No extra model forward is introduced. The additional color conversion and pooling still cost time and memory.

The DAB-only policy can directly affect DAB-related color. It cannot independently control hematoxylin or the residual color axis. Reference sections may be misaligned, and color statistics can miss localized artifacts. The template leaves the color weight at zero until calibration. The calibration uses the ratio of median absolute paired changes in the existing DAB distance and the color distance. This equalizes their typical distance changes on the supplied training pairs; it does not establish an optimal reward or guarantee quality.

## Run

The template `configs/mist_her2_contour_color_ppo_pilot.json` keeps color disabled. Generate a JSONL manifest of training-only paired rollout crops. Each line has `split` set to `train`, a unique `pair_id`, and paths `he`, `reference`, `full`, `counterfactual` relative to the manifest. Optionally include `marker`. Full and counterfactual images must share input and noise and differ only by the selected zeroed action. Use the same crop geometry and reference protocol as training.

```bash
python -m scripts.calibrate_ppo_color_style --config configs/mist_her2_contour_color_ppo_pilot.json --manifest train_pairs.jsonl --output-config calibrated.json --report calibration.json
```

The output config enables the measured weight. Retain the report and use training pairs only. Existing checkpoints and running processes do not automatically adopt the new objective.

```bash
python -m pytest -q tests/test_ppo_color_style.py tests/test_ppo_color_calibration.py tests/test_balanced_ppo_reward.py
```

CPU regression and a synthetic full-path policy update exercise the implementation. GPU throughput and image-quality gains have not been established. Use the existing evaluation protocol for FID, Rave and paired color/depth review before claiming improvement.
