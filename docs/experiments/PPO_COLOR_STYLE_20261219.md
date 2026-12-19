# Calibrated generator and PPO candidate

The template `configs/mist_her2_contour_color_ppo_pilot.json` is a starting point for calibration, not a validated training recipe. Its spatial and color reward weights and generator spatial weight are zero. The inherited NCE and adversarial weights remain at one until gradient calibration. The candidate removes the previous 1.5 underestimation multiplier by setting it to one. Existing configurations and checkpoints are unchanged.

## Generator calibration

Use paired training crops and a compatible project checkpoint. The script runs differentiable rollouts and measures raw gradient norms on the shared U-Net for the CFM bridge, spatial DAB, NCE and adversarial objectives. It writes the ratio of median bridge norm to each other median norm. No optimizer updates are performed. This costs additional offline computation and may require substantial GPU memory.

```bash
python -m scripts.calibrate_generator_gradients --config configs/mist_her2_contour_color_ppo_pilot.json --checkpoint checkpoint.pt --manifest train_pairs.jsonl --device cuda --output-config generator_calibrated.json --report generator_calibration.json
```

Each manifest line has `split: "train"`, a unique `pair_id`, `he`, `reference`, and optionally `marker`. Paths are relative to the manifest. Images must be paired crops of the configured size. Paths may point to PNGs or `.pt` RGB tensors in [-1, 1]. The model uses FP32, eval mode and a fixed seed. Generator auxiliary gradient alignment and clipping still change effective updates after calibration. Equal raw norms are a starting assumption, not evidence of optimal weights.

## PPO calibration

For each training crop, export full and single-action-zeroed endpoints using the same input and noise. Add `full` and `counterfactual` image paths to the manifest. Use `.pt` tensors of shape CHW or 1CHW in [-1, 1] to preserve FP32 differences. PNGs are supported, but quantization can obscure small policy effects.

```bash
python -m scripts.calibrate_ppo_color_style --config generator_calibrated.json --manifest train_pairs.jsonl --output-config calibrated.json --report ppo_calibration.json
```

The script measures regional DAB mass, spatial DAB and color distance changes independently. Each auxiliary weight is the median absolute mass change divided by the median absolute change of that component. Zero or nonfinite scales fail calibration. The report records scales and input hashes. Training-only split labels are checked as declared in the manifest; verify the actual data provenance separately.

## Reward and limitations

`R = 1 / (1 + D_mass + w_spatial D_spatial + w_color D_color)`.

Color uses normalized CIE Lab regional means and standard deviations at multiple scales with reference-derived tissue/background masks. The same color map enters spatial counterfactual credit. The DAB-only policy cannot independently adjust hematoxylin. No extra U-Net forward is added to ordinary training for these statistics, although they cost time and memory.

Calibration matches typical scales. It does not establish optimality or image-quality gains. The positive/negative balance, spatial metric internals, PPO clipping, KL target, learning rates and signal thresholds remain design choices requiring evidence. Existing running processes do not adopt the new config automatically.

## Tests

```bash
python -m pytest -q tests/test_ppo_color_style.py tests/test_ppo_color_calibration.py tests/test_generator_gradient_calibration.py
```
