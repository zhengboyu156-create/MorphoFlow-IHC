# Real-crop CPU recheck

The stability profile was tested on four paired images from the existing local
real-training smoke cache. Two fixed 512px crops per pair were taken at (0,0)
and (256,256) from native 1024px images. Both estimators used the same crops.
This is a small convenience sample and not the audited full training cache.

| Mean over 8 crops | Adjacent peak | Separated peak |
|---|---:|---:|
| Similarity | 0.120264 | 0.120264 |
| Peak margin | 0.009013 | 0.022055 |
| Confidence | 0.016437 | 0.033628 |
| Fraction above 0.5 | 0 | 0 |
| Boundary mass | 0.215005 | 0.215005 |
| Mean absolute DAB warp | 0.024855 | 0.001462 |

The new mode increases the margin and suppresses displacement at low
confidence. The confidence remains low on all eight crops. There are no
landmark labels, so this does not establish more accurate alignment. The
comparison changes both peak selection and displacement shrinkage. It does
not establish image quality or justify claiming the registration is fixed.

The focused CPU suite passed 40 tests. The previous full suite passed 231.
No GPU, audited checkpoint, full cache or FID/Rave evaluation was available.
No live training process was modified.
