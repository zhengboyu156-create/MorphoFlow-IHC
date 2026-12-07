# Frozen screening rules

Source: `docs/experiments/LOCAL_CODEX_FINAL_PREFLIGHT_20261208.md` at commit `0f26e08fdc8c47ae9f089dd631dddc92c3689075` (SHA-256 `a0d130c31e7049352e7258ea501ee2086ee6bd6fd9bddc85b6cc5a330715c384` without the display-space; exact file hash is in `summary.json`). These gates were frozen before any results from this preflight.

## Eligibility gate

- Development cohort: at least 2,049 image pairs and 20 source prefixes not previously exposed to evaluation/tuning.
- Training/development split by source prefix; no official test images may be read, generated, or scored.
- If eligibility is unmet, stop before candidate training and report evidence insufficient.

## Candidate comparison

Only `flow_dab_mass_weight=0.5` versus `0.0`; same source-level split, code, seed, sample order, crop, batch, FP32 schedule, noise, and evaluator. No parameter search or gate relaxation.

For each seed independently, candidate must achieve FID at least 2.0 lower and Rave at least 0.010 higher than control; source-cluster bootstrap intervals must exclude zero in the favorable direction. Neither Rc nor Rp may regress by more than 0.010. Generated strong-group Fiji IntDen median must exceed weak-group median and Rp must be positive. White saturation increase must be at most 1 percentage point; stripe/adjacent-brightness diagnostics may not worsen by more than 10%. Fiji coverage, dimensions, bit depth, hashes, finite gradients, and training stability must all pass. Both seeds must pass before considering the formal run.

No candidate/control training or metric result was produced in this preflight because the eligibility gate failed.
