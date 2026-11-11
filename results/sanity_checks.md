| Check | Value | Expected | Result |
|---|---:|---|---|
| Bicubic Y-PSNR ≈ 26.0 dB | 26.0505 | 25.7 – 26.3 | PASS |
| Bicubic SSIM ≈ 0.67 | 0.6714 | 0.65 – 0.69 | PASS |
| SRResNet Y-PSNR ≈ 27.5 dB | 27.563 | 27.2 – 27.8 | PASS |
| SRGAN Y-PSNR ≈ 25–26 dB | 26.2143 | 25.0 – 26.5 | PASS |
| SRGAN NIQE clearly better (≥ 1.0 lower) than SRResNet | -2.1933 | ≤ −1.0 | PASS |
| SRCNN clearly above bicubic (≥ +0.4 dB, ~26.5–27) | 0.8032 | ≥ +0.4 dB | PASS |
| PSNR order nearest < bilinear < bicubic | 25.04 / 25.54 / 26.05 | strictly increasing | PASS |

pyiqa PSNR vs independent float64 Y-PSNR: max |diff| = 4.33e-04 dB
