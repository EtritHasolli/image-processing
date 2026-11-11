| Method | PSNR (dB) ↑ | SSIM ↑ | NIQE ↓ | PIQE ↓ | BRISQUE ↓ |
|---|---:|---:|---:|---:|---:|
| Nearest | 24.73 ± 3.04 | 0.6186 ± 0.1316 | 10.74 ± 7.40 | 58.44 ± 6.25 | 41.51 ± 4.13 |
| Bilinear | 25.26 ± 3.15 | 0.6373 ± 0.1395 | 7.11 ± 1.33 | 89.00 ± 1.73 | 49.65 ± 5.48 |
| Bicubic | 25.65 ± 3.18 | 0.6602 ± 0.1332 | 6.06 ± 0.63 | 84.00 ± 3.32 | 54.63 ± 4.31 |
| SRCNN | 26.06 ± 3.24 | 0.6909 ± 0.1256 | 5.73 ± 0.96 | 75.45 ± 3.46 | 46.53 ± 4.21 |
| SRResNet | **26.34 ± 3.28** | **0.7092 ± 0.1249** | 5.47 ± 0.95 | 78.49 ± 3.53 | 43.48 ± 4.36 |
| SRGAN | 25.24 ± 3.37 | 0.6627 ± 0.1329 | **3.27 ± 0.68** | **18.88 ± 6.78** | **20.51 ± 8.93** |
| *HR reference* | — | — | 3.14 ± 0.91 | 30.35 ± 9.15 | 19.95 ± 9.55 |

BSD100 x4, n = 100 images; mean ± sample std (ddof = 1) over images. Protocol: LR = provided BSD100_LR_x4 archive, used as-is.
PSNR/SSIM: Y channel (BT.601), 4 px border crop, vs. HR mod-cropped to 4x the LR size. NIQE (niqe_matlab), PIQE, BRISQUE (brisque_matlab): pyiqa, full RGB output, lower is better. Bold = best method per column (the HR reference row is excluded).
Appendix: same HR ground truth, but the archive's LR images (PIL bicubic of the *uncropped* 481×321 HR) are used as input, so outputs are up to ~1 px misaligned with the mod-cropped HR.
