# Spatial DAB confidence and cellwise PPO verification

Date: 2026-12-09 (Asia/Shanghai)

## Revision and environment

- Reviewed revision: `d47c040bdb5facc071a25a0466d7497864cbb9d4` on `fix/spatial-dab-confidence-20261209`.
- The connected execution host in this run has Python 3.12.4, PyTorch 2.7.1+cu128, CUDA 12.8, and an NVIDIA GeForce RTX 5070 Ti. This differs from the report that the current environment has no CUDA.
- Formal training remained stopped. No checkpoint was loaded, written, or resumed.

## Code and regression checks

- Full suite: **124 passed** (`python -m pytest -q`).
- `python -m compileall -q morphoflow_ihc scripts tests`: passed.
- `git diff --check HEAD^ HEAD`: passed.
- Reviewed the changed paths for match confidence, spatial endpoint credit, per-cell PPO ratios, and checkpoint objective tagging. The confidence combines best similarity, best-versus-second-best margin, and soft probability mass at the search boundary. The cellwise reward map preserves the scalar reward difference as its grid mean. Full-path suffix recomputation remains at ten velocity calls for four Euler steps.

## CUDA training-path smoke

Using `configs/mist_her2_spatial_dab.json` and one 512×512 crop from the cached official training split (4,642 training pairs; cache index SHA-256 `6819928e5488259264fbf99ac99169f1204aa1bbbcf81dd7e7c35387c763187e`), one FP32 Full-path rollout, one cellwise PPO optimizer pass, and one generator/critic update completed on the RTX 5070 Ti. The model used random initialization; no checkpoint or test-split image was read.

- Target preparation 0.311 s; PPO rollout 0.426 s; PPO update 0.090 s; generator/critic update 0.854 s.
- Peak allocated memory: 2,542.3 MiB.
- PPO update accepted; all PPO and generator/critic values were finite; neither generator nor critic update was skipped.
- Spatial advantage map shape: `[4, 1, 1, 16, 16]`. Its mean was `4.6626037e-6`; the scalar LOO advantage mean was `4.6626046e-6`.
- The checkpoint run metadata tags this target as `factorized_cellwise_credit_v1`, so old scalar-objective Full-path checkpoints are rejected for a nonzero-action resume.

## Alignment-confidence diagnostic

For 16 fixed-seed random crops drawn only from the official training cache, mean pixel-alignment confidence averaged `0.00464` (median `0.00462`; range `0.00349–0.00691`). None of the 16 crops had pixels with confidence at least 0.5. Mean probability mass on search-boundary offsets was `0.646`.

This is consistent with the new conservative confidence gate reducing fine pixel-correspondence supervision on these crops; the coarse local amount/texture path remains active. It is a small diagnostic subset and does not estimate final model performance.

## Native-size shape smoke and limits

A random-initialized model passed a direct `sample_rgb` policy inference smoke at 1024×1024 in 0.543 s with 1,545.0 MiB peak allocated memory and finite output. This checks tensor geometry only; it is not checkpoint inference or image-quality evaluation.

No full training, FID, PSNR, SSIM, Fiji Rave, or other image-quality evaluation was run. The smoke establishes that this code path executes on the available GPU; it does not establish visual benefit. Formal training remains stopped.