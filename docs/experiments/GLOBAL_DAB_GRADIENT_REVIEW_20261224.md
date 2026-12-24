# Global DAB gradient and tissue-mask review

Based on 793cf885b195e6a8f610af2621f138c7569b3612. Candidate loss values and explicit weights remain unchanged.

When cfm_anchor is active, compute the local endpoint and global DAB gradients separately. Project and cap the local gradient against CFM, then project the global gradient against CFM and the retained local direction. Project auxiliary gradients against those directions, then cap the combined correction. Log raw and retained gradient norms. These are pre-AdamW gradient properties, subject to floating point rounding. They do not guarantee improvement of any objective after AdamW.

The global term continues to use fixed H&E and IHC tissue masks independently. Log both coverage fractions and the fraction of pairs with nonempty masks. An empty mask makes the corresponding global term zero. No fallback fabricates a target. Tissue composition can differ across serial sections, so these logs do not establish mask correspondence. Global means cannot identify membrane location. The spatial term remains necessary.

Reject configurations that combine the historical unmasked mass loss with the new global or spatial objectives. Existing valid configurations remain unchanged.

The additional gradient evaluation may increase backward cost and memory. No additional U-Net forward is introduced. GPU runtime and image quality have not been evaluated.


## Per-image supervision update

The global DAB objective now compares 32 sorted tissue-intensity quantiles per image. This prevents within-image weak/strong intensity mixtures from disappearing into one scalar mean, and image errors are nonnegative before batch averaging. The objective remains spatially permutation-invariant, so it cannot ensure membrane localization. Quantile sorting and interpolation add operations, with no extra U-Net forward. Runtime and image quality have not been measured.

## Membrane width and edge profile

The contour-area local DAB objective now also compares the DAB edge-gradient magnitude profile against the paired target. At uncertain registration, a one-pixel local maximum tolerance is used on both prediction and target profiles. This term is inside the existing local DAB scalar and has unit contribution. It does not add a generator loss or a U-Net forward.

Synthetic ring tests compare identical thin rings, shifted rings, broken rings, filled regions, diffuse rings and granular patterns across three radii and three widths. The ordering tests pass after the edge term. These are synthetic mechanism checks. No real-image improvement, membrane topology correctness, or GPU speed claim follows from them. A one-pixel tolerance can still hide very narrow edge shifts, and low registration confidence remains a limitation.
