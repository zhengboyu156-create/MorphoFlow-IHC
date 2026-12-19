# Color consistency review

Checkpoint: step 54,500, SHA-256 `406c17c522e0d5ff26deba4fd3b5aa7ed95fd4485a06824d27fb0ad032b82c18`.

The same 20 deterministic, intensity-stratified pairs were used. Tissue was defined from paired HE using maximum optical density >= 0.1, then mean CIE Lab was computed for real IHC and prediction within that tissue mask. Differences below are prediction minus real IHC.

Across the 20 examples, median ΔL* = +4.12, Δa* = -1.05, and Δb* = -4.60. This indicates a generally lighter, less red/magenta, cooler/bluer prediction on this sample. The effect varies by reference intensity. In the highest-reference-IntDen quintile, mean ΔL* = +20.30, Δa* = -4.32, Δb* = -9.44, consistent with the visible loss of strong brown membrane staining. The lowest quintile is mixed and includes over- and under-staining.

This sample was selected randomly within reference-IHC intensity quintiles, so the 20-pair Lab differences are descriptive. The complete 1,000-pair Fiji IntDen analysis separately found prediction below real IHC in 800 pairs. Fiji IntDen is not a cell-level membrane score.

## Code/config observations

The evaluated configuration has `stain_palette_constraint=false`. Stain-coordinate decoding uses fixed H/DAB vectors, while the residual stain coordinate is not cone-projected. This leaves room for a cool residual color component. The active objectives supervise regional optical density, DAB distribution/structure, PatchNCE and adversarial appearance. They do not directly enforce a per-image IHC Lab/palette match. This is a plausible code/config mechanism for the observed color cast, not proof of a unique cause.

Do not treat enabling the existing palette projection as an established fix. A previous audit found a measurable redward Lab shift from that projection. The current result supports investigating stain-basis calibration and color-distribution supervision separately from DAB amount, followed by a fixed development-set evaluation.
