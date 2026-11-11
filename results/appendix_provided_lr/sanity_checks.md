Informational only: the expected ranges are for the paper protocol (main table); this appendix protocol is not expected to meet them.

| Check | Value | Expected | Result |
|---|---:|---|---|
| Bicubic Y-PSNR ≈ 26.0 dB | 25.6479 | 25.7 – 26.3 | FAIL |
| Bicubic SSIM ≈ 0.67 | 0.6602 | 0.65 – 0.69 | PASS |
| SRResNet Y-PSNR ≈ 27.5 dB | 26.3377 | 27.2 – 27.8 | FAIL |
| SRGAN Y-PSNR ≈ 25–26 dB | 25.2401 | 25.0 – 26.5 | PASS |
| SRGAN NIQE clearly better (≥ 1.0 lower) than SRResNet | -2.206 | ≤ −1.0 | PASS |
| SRCNN clearly above bicubic (≥ +0.4 dB, ~26.5–27) | 0.4166 | ≥ +0.4 dB | PASS |
| PSNR order nearest < bilinear < bicubic | 24.73 / 25.26 / 25.65 | strictly increasing | PASS |

pyiqa PSNR vs independent float64 Y-PSNR: max |diff| = 1.69e-04 dB
