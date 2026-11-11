| Method | PSNR (dB) ↑ | SSIM ↑ | NIQE ↓ | PIQE ↓ | BRISQUE ↓ | Time CPU (ms) ↓ | Time MPS (ms) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest | 25.04 ± 3.07 | 0.6295 ± 0.1298 | 10.71 ± 7.09 | 58.50 ± 6.57 | 41.49 ± 4.19 | 0.101 ± 0.015 | — |
| Bilinear | 25.54 ± 3.20 | 0.6461 ± 0.1386 | 7.11 ± 1.33 | 89.08 ± 1.83 | 49.62 ± 5.47 | **0.092 ± 0.017** | — |
| Bicubic | 26.05 ± 3.26 | 0.6714 ± 0.1321 | 6.07 ± 0.63 | 83.91 ± 3.40 | 54.64 ± 4.35 | 0.143 ± 0.006 | — |
| SRCNN | 26.85 ± 3.46 | 0.7094 ± 0.1242 | 5.72 ± 0.95 | 75.61 ± 3.57 | 46.59 ± 4.21 | 122.2 ± 4.1 | **19.10 ± 3.06** |
| SRResNet | **27.56 ± 3.79** | **0.7342 ± 0.1244** | 5.45 ± 0.98 | 78.78 ± 3.28 | 43.42 ± 4.44 | 306.0 ± 5.0 | 38.72 ± 2.39 |
| SRGAN | 26.21 ± 3.73 | 0.6857 ± 0.1329 | **3.26 ± 0.66** | **18.86 ± 6.81** | **20.38 ± 9.22** | 305.1 ± 3.3 | 38.72 ± 0.86 |
| *HR reference* | — | — | 3.14 ± 0.91 | 30.35 ± 9.15 | 19.95 ± 9.55 | — | — |

BSD100 x4, n = 100 images; mean ± sample std (ddof = 1) over images. Protocol: LR = MATLAB-compatible bicubic x1/4 of the mod-cropped HR.
PSNR/SSIM: Y channel (BT.601), 4 px border crop, vs. HR mod-cropped to 4x the LR size. NIQE (niqe_matlab), PIQE, BRISQUE (brisque_matlab): pyiqa, full RGB output, lower is better. Bold = best method per column (the HR reference row is excluded).
Time: wall-clock per image (LR array in memory → SR array in memory), after warm-up; CPU = all six methods on the same CPU, MPS = CNNs on the Apple-silicon GPU (cv2 interpolation has no GPU path).
