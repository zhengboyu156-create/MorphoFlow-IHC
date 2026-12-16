# Representative virtual IHC predictions before epoch 9

This archive contains 20 native-resolution predictions from the new sensitivity-control scheme at the completed epoch-8 checkpoint (step 37,136). The images were generated with the same 20 official-test pairs used for the epoch-9 comparison.

Selection was fixed by sorting the 1,000-pair cohort on reference Fiji IHC integrated density, splitting into 20 equal-count strata, and selecting the median-rank pair in each stratum. This gives weak-to-strong reference staining coverage without selecting by prediction quality.

Checkpoint SHA-256: `9E930B982F68715C9802B18866D7A60AFDAA08BD2A920AF55259F3349863313B`

Images retain their original prediction filenames. `selection_manifest.csv` records pair IDs, intensity stratum, reference Fiji IntDen, and each PNG SHA-256. No model weights are included. The 20-image subset is for visual inspection and is not a full-cohort metric estimate.
