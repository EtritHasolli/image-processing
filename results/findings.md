# Findings: BSD100 ×4 super-resolution

All numbers below come from the reported run (`results/run_all.log`). Sources:
`results/metrics_per_image.csv`, `results/metrics_summary.csv`,
`results/appendix_provided_lr/`, `results/runtime_per_image.csv` and
`results/srcnn_train_log.csv`. Values are means over the 100 BSD100 images. "± x" is the standard
deviation across images, which measures content variability, not a confidence interval. Win
counts are paired comparisons on the same 100 images.

**1. Distortion: PSNR and SSIM rank the methods by model capacity.**
- **Order:** SRResNet 27.56 dB / 0.7342 > SRCNN 26.85 / 0.7094 > SRGAN 26.21 / 0.6857 >
  bicubic 26.05 / 0.6714 > bilinear 25.54 / 0.6461 > nearest 25.04 / 0.6295.
- **SRCNN vs bicubic:** SRCNN, trained here on DIV2K in 43 min, beats its own bicubic input on
  **all 100** images (+0.80 dB on average, from +0.11 to +2.85 dB).
- **SRResNet vs SRCNN:** SRResNet beats SRCNN on **all 100** images (+0.71 dB). SRResNet also
  has the best PSNR on every individual image.
- **Caveat:** this gap mixes architecture with training data and budget. The pretrained
  SRResNet was trained on an ImageNet subset by a third party.

**2. SRResNet vs SRGAN (same generator, different loss) shows the perception–distortion trade-off.**
- **Same cost:** both networks have the same architecture and the same runtime (38.7 ms/image on MPS).
- **Distortion side:** switching from MSE to a perceptual + adversarial loss costs
  **1.35 dB PSNR** and **0.049 SSIM**. SRGAN is worse on both on all 100 images.
- **Naturalness side:** NIQE improves from 5.45 to **3.26**, lower on 99/100 images. That is
  close to the HR images' own 3.14.
- **SRGAN vs bicubic:** SRGAN's PSNR is only 0.16 dB above bicubic's, and it beats bicubic
  on just 46/100 images. Yet it beats bicubic on SSIM on 75/100 images.
- **Visual evidence (`figures/comparison_*.png`):** SRGAN restores sharp, high-contrast texture
  (fur, lattice, stripes), but not the true one. The race-car digits "96" come out as sharp but
  wrong glyphs (`comparison_1_21077.png`), while SRResNet renders them blurred but legible.
- **Scatter plot:** in `figures/psnr_vs_niqe.png`, SRGAN is the only method near the HR NIQE
  line, and the MSE-trained methods sit to its right (higher PSNR) but well above it (higher NIQE).

**3. The three no-reference metrics do not agree, and two of them can be gamed by artefacts.**
- **NIQE** ranks the methods in an intuitive order: SRGAN < SRResNet < SRCNN < bicubic <
  bilinear < nearest.
- **PIQE and BRISQUE** both put **nearest-neighbour second-best**, ahead of every MSE-trained
  method:
  - PIQE: nearest 58.50 vs bicubic 83.91 and SRResNet 78.78.
  - BRISQUE: nearest 41.49 vs SRResNet 43.42.
  - PIQE scores nearest better than both bilinear and bicubic on all 100 images, so its blocking
    edges are read as sharpness.
- **SRGAN against the real HR:** PIQE rates SRGAN *better* than the HR on 95/100 images
  (18.86 vs 30.35 on average). On NIQE and BRISQUE, SRGAN is close to HR and beats it on only
  42/100 and 45/100 images.
- **Takeaway:** a low no-reference score means "statistically natural-looking to that model",
  not "faithful". Nearest's NIQE is also heavy-tailed (median 9.08, maximum 52.2, 8 images
  above 15), which inflates its mean of 10.71.

**4. Runtime: the CNNs cost about 3 orders of magnitude more than interpolation.**
- **Same CPU, all six methods:**

  | Method | ms per image |
  |---|---:|
  | Bilinear | 0.092 |
  | Nearest | 0.101 |
  | Bicubic | 0.143 |
  | SRCNN | 122 |
  | SRResNet | 306 |
  | SRGAN | 305 |

- **Apple GPU (MPS):** SRCNN 19.1 ms, SRResNet and SRGAN 38.7 ms each.
- **Why SRCNN is not much faster:** it runs at HR resolution, while SRResNet works mostly at LR
  resolution. So SRCNN is only about 2× faster than SRResNet despite having roughly 27× fewer
  parameters (57k vs 1.55M).
- **Accuracy:** GPU and CPU outputs differ by at most 1 grey level.

**5. The evaluation protocol matters as much as some method gaps (appendix).**
- **Setup:** feeding the archive's provided LR images instead of MATLAB-bicubic LR. These were
  made with PIL from the uncropped 481×321 HR, so they are up to about 1 px misaligned with the
  ground truth.
- **PSNR loss** grows with how sharp the method's output is:

  | Method | PSNR drop |
  |---|---:|
  | Interpolation | 0.29–0.40 dB |
  | SRCNN | 0.79 dB |
  | SRGAN | 0.97 dB |
  | SRResNet | 1.23 dB |

- **NR metrics barely move:** |ΔNIQE| ≤ 0.04.
- **Ranking change:** under that protocol SRGAN drops below bilinear and bicubic in PSNR, and
  SRResNet falls to 26.34 dB.
- **Comparability with papers:** published ×4 numbers are comparable only when LR generation and
  cropping match.

**6. Validity checks.**
- **Sanity checks:** all seven pass (`results/sanity_checks.md`).
- **Reproduction of the reference repo (Lornatang SRGAN-PyTorch README):**
  - SRResNet: 27.56 dB (reference 27.56).
  - SRGAN: 26.21 dB (reference 26.22).
  - Our SSIM values are 0.0025 and 0.0010 lower (0.7342 vs 0.7367, 0.6857 vs 0.6867). We did
    not investigate the cause.
- **PSNR cross-check:** pyiqa's PSNR agrees with an independent float64 implementation to within
  4.3×10⁻⁴ dB.
- **SRCNN training:**
  - Validation PSNR on DIV2K 0801–0810 rose from bicubic's 29.08 dB to a best of **30.13 dB**
    (epoch 25 of 28) and plateaued from epoch 21 (`figures/srcnn_training_curves.png`).
  - The early epochs fluctuated (29.16 dB at epoch 6) while the learning rate was high. The
    reported checkpoint is the best one by validation PSNR.

**Limitations.**
- One test set of 100 images.
- One SRCNN training run. Seeds are fixed, but MPS kernels are not bit-deterministic, and
  seed-to-seed variance was not measured.
- No human perceptual study. NIQE, PIQE and BRISQUE are only proxies, and §3 shows they can
  disagree.
- The pretrained SRGAN-family weights are the renamed upstream files (`*_x4-ImageNet`, see README),
  and they were trained on different data from our SRCNN.
