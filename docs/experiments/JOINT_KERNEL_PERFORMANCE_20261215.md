# Joint training kernel optimization

Base commit: b3d57306a0aa909427c5d19a3767d2e2ce72bb45.

## Changes

- The OD structure distance computes its five derivative maps with one convolution and one reflected pad. The kernels retain the original coefficients. The structure metric no longer computes unused target Sobel maps.
- Auxiliary gradient projection combines the scalar projection coefficients before applying the flow direction. FP64 accumulation, the norm cap, invalid-gradient handling and the separate/combined modes are retained. The normal path uses one host validity check.
- Training configurations, loss weights, rollout length, PPO rewards and sampling schedules are unchanged.

Floating-point evaluation order changes. GPU kernels can differ in rounding, so this does not guarantee bitwise equality or equal long-run image metrics.

## Local checks

CPU-only PyTorch, one thread, synthetic inputs. The full suite passed 194 tests. Regression tests compare structure values and gradients and both projection modes against the previous formulas, including small gradients and invalid values.

A standalone kernel benchmark on this environment gave the following medians in milliseconds. These are kernel timings, not whole-update speedups.

| Kernel | Legacy | Optimized |
| --- | ---: | ---: |
| Structure forward and backward, 256 x 256 | 25.647 | 6.156 |
| Projection, combined, 1M elements | 34.615 | 27.961 |
| Projection, separate, 1M elements | 44.775 | 32.826 |

## GPU check

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "."
python -m pytest -q tests/test_joint_performance_equivalence.py
python scripts/benchmark_joint_kernels.py --device cuda --size 256 --parameters 1000000 --iterations 20
```

The script synchronizes the device for each measurement and checks numerical closeness. Test with the same PyTorch/CUDA version and precision settings as training. To estimate training throughput, time warmed-up joint updates with the same configuration, batch size, activation retention, data and GPU load. Record peak memory and compare fixed-input outputs and gradients. Avoid running a second training process alongside the formal run on the same GPU.

This change has not been tested on CUDA in this environment. It does not reduce the number of PPO counterfactual U-Net rollouts, which remain a major cost. No FID or Rave quality equivalence has been established.
