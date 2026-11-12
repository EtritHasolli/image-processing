# Single-image super-resolution ×4: interpolation vs. CNNs vs. GAN

Course project. Six ×4 super-resolution methods are compared on **BSD100**:

| # | Method | Type | Trained by us? |
|---|---|---|---|
| 1–3 | Nearest, bilinear, bicubic (`cv2.resize`) | classical interpolation | – |
| 4 | **SRCNN** 9-5-5 (64/32 filters), Y channel | CNN, MSE loss | **yes**, on DIV2K |
| 5 | **SRResNet** ×4 | CNN, MSE loss | no (pretrained) |
| 6 | **SRGAN** ×4 | same generator, perceptual + adversarial loss | no (pretrained) |

Metrics: PSNR and SSIM (full-reference, on Y), and NIQE, PIQE, BRISQUE (no-reference), all
from [pyiqa](https://github.com/chaofengc/IQA-PyTorch). Inference time is also measured.

**Results:** [`results/summary_table.md`](results/summary_table.md) ·
[`results/findings.md`](results/findings.md) · figures in [`figures/`](figures/)

## Results (reported run, BSD100 ×4, main protocol)

| Method | PSNR (dB) ↑ | SSIM ↑ | NIQE ↓ | PIQE ↓ | BRISQUE ↓ | Time CPU (ms) ↓ | Time MPS (ms) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest | 25.04 ± 3.07 | 0.6295 ± 0.1298 | 10.71 ± 7.09 | 58.50 ± 6.57 | 41.49 ± 4.19 | 0.101 ± 0.015 | — |
| Bilinear | 25.54 ± 3.20 | 0.6461 ± 0.1386 | 7.11 ± 1.33 | 89.08 ± 1.83 | 49.62 ± 5.47 | **0.092 ± 0.017** | — |
| Bicubic | 26.05 ± 3.26 | 0.6714 ± 0.1321 | 6.07 ± 0.63 | 83.91 ± 3.40 | 54.64 ± 4.35 | 0.143 ± 0.006 | — |
| SRCNN | 26.85 ± 3.46 | 0.7094 ± 0.1242 | 5.72 ± 0.95 | 75.61 ± 3.57 | 46.59 ± 4.21 | 122.2 ± 4.1 | **19.10 ± 3.06** |
| SRResNet | **27.56 ± 3.79** | **0.7342 ± 0.1244** | 5.45 ± 0.98 | 78.78 ± 3.28 | 43.42 ± 4.44 | 306.0 ± 5.0 | 38.72 ± 2.39 |
| SRGAN | 26.21 ± 3.73 | 0.6857 ± 0.1329 | **3.26 ± 0.66** | **18.86 ± 6.81** | **20.38 ± 9.22** | 305.1 ± 3.3 | 38.72 ± 0.86 |
| *HR reference* | — | — | 3.14 ± 0.91 | 30.35 ± 9.15 | 19.95 ± 9.55 | — | — |

The table shows mean ± standard deviation over 100 images. Bold marks the best method in each
column. All seven sanity checks pass ([`results/sanity_checks.md`](results/sanity_checks.md)).
Results for the provided-LR protocol are in
[`results/appendix_provided_lr/summary_table.md`](results/appendix_provided_lr/summary_table.md).

Figures (300 dpi):
- `figures/comparison_{1..4}_*.png`: visual comparison grids for text, zebra stripes, a steel
  lattice and tiger fur.
- `figures/psnr_vs_niqe.png`: PSNR vs NIQE (perception–distortion trade-off).
- `figures/srcnn_training_curves.png`: SRCNN training loss and validation PSNR.
- `figures/runtime.png`: inference time per image.

Slide-ready versions, with large type and every number computed from the CSVs, are in
`figures/presentation/` (made by `presentation.py`, which `run_all.py` also runs):
- `before_after_*.png`: before/after strips.
- `zoom_strip_*.png`: one-row zoom comparisons.
- `fidelity_gain_vs_bicubic.png`: PSNR/SSIM change relative to bicubic.
- `no_reference_metrics.png`: NIQE, PIQE and BRISQUE per method.
- `srgan_vs_srresnet_per_image.png`: the SRGAN vs SRResNet trade-off, per image.
- `srcnn_gain_histogram.png`: per-image SRCNN gain over bicubic.
- `protocol_sensitivity.png`: PSNR lost with the provided LR files.
- `results_table.png`: the results table as an image.

## Try it on your own image

```bash
python sr_image.py photo.jpg                  # photo = original: shrink 4x, restore with all 6 methods, score vs. original
python sr_image.py small.png --mode upscale   # enlarge an already-small image 4x (no original, so no-reference scores only)
```

Outputs go to `results/custom/<name>/`:
- the input and all six outputs as PNGs;
- `metrics.csv`;
- `comparison.png`: the full image with a marked zoom box and crops for every method. The box
  is picked automatically as the most detailed region; set it with `--box X Y SIZE`.
- `before_after.png`.

Large photos are first resized to 960 px on the longest side (change with `--max-side`).
`results/custom/0829` and `results/custom/0826` are examples made from DIV2K photos that were
never used for training or validation.

## Reproduce everything

> **New machine?** See [`SETUP.md`](SETUP.md). It covers where the datasets and weights come
> from, manual downloads, CUDA/MPS/CPU, and how to run everything without retraining.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate   # or: python3.12 -m venv .venv
uv pip install -r requirements.txt                          # or: pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs five stages: **prepare → train → infer → evaluate → figures**. It stops with a
non-zero exit code if a sanity check fails. Useful options:

```bash
python run_all.py --stages infer evaluate figures   # reuse an existing checkpoints/srcnn_best.pth
python run_all.py --reuse-srcnn                     # full pipeline, but skip training if a checkpoint exists
SR_DEVICE=cpu python run_all.py                     # force a device (default: CUDA > MPS > CPU)
```

Each module also runs on its own: `python data.py`, `python train_srcnn.py --help`,
`python infer.py`, `python evaluate.py`, `python figures.py`.

**Tested on:** macOS 26.6, Apple M2 (8 GB unified memory, 10-core GPU via PyTorch **MPS**),
Python 3.12.15, torch 2.15.0, pyiqa 0.1.16. Direct dependencies are pinned in
`requirements.txt`; the full environment is in `requirements-lock.txt`.

**Downloads:** about 4 GB: DIV2K train/valid HR, BSD100, and the SRGAN-PyTorch weights.
**Disk:** about 12 GB, including extracted DIV2K and the SRCNN patch bank.
**Time on the M2:** the reported `python run_all.py` took **47.3 min** with downloads and the
patch bank already cached: 43.4 min SRCNN training, 1.8 min inference, 2.0 min evaluation and
under 1 min for figures. Building the patch bank the first time adds about 6 min.

## Layout

```
run_all.py        one-command pipeline
data.py           downloads, safe extraction, BSD100 mod-crop + LR, SRCNN patch bank, pretrained weights
utils.py          paths, constants, seeding, device, image I/O, MATLAB-style YCbCr
models/srcnn.py   SRCNN 9-5-5 + exact halo-tiled inference
models/srresnet.py SRResNet/SRGAN generator (architecture of Lornatang/SRGAN-PyTorch), strict loading
train_srcnn.py    SRCNN training (logs loss + validation PSNR per epoch, keeps best checkpoint)
infer.py          all six methods on BSD100, PNG outputs, per-image timing
evaluate.py       pyiqa metrics, CSVs, summary tables, sanity checks
figures.py        comparison grids, PSNR-vs-NIQE scatter, training curves, runtime chart
presentation.py   slide-ready visuals (figures/presentation/)
sr_image.py       run all six methods on your own image
results/          sr_images/<method>/*.png, metrics_*.csv, summary_table.md, findings.md, logs
figures/          300-dpi PNGs
data/, third_party/  downloaded data and the pinned SRGAN-PyTorch clone (git-ignored)
```

## Protocol and implementation decisions

### Data
- **Test set: BSD100 ×4, for all six methods.** DIV2K is used only to train and validate
  SRCNN and is never used for evaluation.
- **Mod-crop.** The BSD100 HR images are 481×321 (or 321×481) and the LR images are 120×80, so
  every HR image is cropped to 480×320 (top-left anchored, like MATLAB `modcrop`). Each HR is
  then asserted to be exactly 4× its LR.
- **The provided LR images are not MATLAB bicubic.** `data.py` checks how the archive's
  `BSD100_LR_x4` images were made. All 100 are bit-identical to **PIL bicubic applied to the
  uncropped 481×321 HR** (see `results/data_checks.json`). Two consequences:
  - The kernel is close to MATLAB's: PIL's bicubic is also antialiased with a = −0.5.
  - The geometry is off. Each LR pixel spans 4.008 × 4.0125 HR pixels instead of 4 × 4, so a
    ×4 output is misaligned by up to about 1 px (bottom-right) with the 480×320 ground truth.
    In a pilot measurement this cost SRResNet about 1.2 dB, and the expected sanity values
    (bicubic ≈ 26.0 dB, SRResNet ≈ 27.5 dB) could not be reached.
- **Decision (agreed during the project):**
  - **Main table:** LR = MATLAB-compatible antialiased bicubic ×1/4 of the mod-cropped HR,
    rounded to uint8. This is the paper protocol. It uses `pyiqa.matlab_utils.imresize`,
    S. Son's port of MATLAB `imresize`; cv2 and PIL are not used.
  - **Appendix** (`results/appendix_provided_lr/`): all six methods are also run on the
    archive's LR images as-is, with the same HR ground truth.
- **SRCNN training pairs.**
  - Pairs come from the 800 DIV2K train HR images: mod-crop, then MATLAB-port bicubic ×1/4
    rounded to uint8, then `cv2.INTER_CUBIC` ×4. The upsampling is the same operation used at
    test time, so the train and test inputs match.
  - **320,000 random 33×33 Y patches** (400 per image, fixed seed 0) are cached as float16.
  - Validation uses the full DIV2K valid images 0801–0810, prepared the same way.

### Methods
- **Interpolation:** `cv2.resize` with `INTER_NEAREST`, `INTER_LINEAR` or `INTER_CUBIC`, applied
  to the RGB uint8 LR.
- **SRCNN**
  - Architecture: conv 9×9 (64 filters) + ReLU, conv 5×5 (32) + ReLU, conv 5×5 (1), with
    "same" zero padding.
  - Input and output: Y (BT.601 studio swing, as in MATLAB `rgb2ycbcr`) of the bicubic-upsampled
    LR, scaled to [0, 1]. Cb and Cr are taken from the bicubic image, converted back to RGB, then
    clipped and rounded.
  - Initialisation: He for conv1/conv2, N(0, 10⁻³) for conv3.
  - Optimisation: MSE loss, batch 128, Adam (lr 1e-3 for conv1/conv2 and 1e-4 for conv3, the
    paper's 10× ratio), cosine decay to 1 % over 28 epochs of 2,500 iterations (70k iterations,
    about 9M patch samples).
  - The learning rate was chosen with a short pilot (`results/srcnn_lr_pilot/`).
  - The checkpoint with the best validation PSNR is kept.
- **SRResNet / SRGAN**
  - Source: [Lornatang/SRGAN-PyTorch](https://github.com/Lornatang/SRGAN-PyTorch) at commit
    `da74ea5`, with weights fetched by its `scripts/download_weights.sh`.
  - **Weight names:** the requested `SRResNet_x4-SRGAN_ImageNet` / `SRGAN_x4-SRGAN_ImageNet` were
    renamed upstream (commit `cac140b`, 2025-12-01) to `SRResNet_x4-ImageNet` /
    `SRGAN_x4-ImageNet`. The old Hugging Face repo (`goodfellowliu/SRGAN-PyTorch`) now returns
    HTTP 401, so the renamed files are used, checked by SHA-256. Whether they are bit-identical
    to the old files cannot be verified. With our pipeline they reproduce the repo README's
    BSD100 numbers (see findings).
  - **Preprocessing** matches the repo's `inference.py`/`imgproc.py`: BGR → RGB, float32 / 255,
    NCHW in [0, 1], no mean/std normalisation, and the network clamps its output to [0, 1].
  - Upstream converts the output with `astype(uint8)`, which truncates. Here it is **rounded**,
    like every other method.
  - The upstream loader silently skips mismatched keys. Weights are loaded here with
    `strict=True`, after stripping the `torch.compile` `_orig_mod.` prefix.
  - If `wget` is not installed, the URL is read from `download_weights.sh` and downloaded in
    Python.

### Metrics
- **PSNR and SSIM**
  - Computed with pyiqa on Y (YCbCr BT.601) after cropping **4 px** from each border.
  - pyiqa's `psnr`/`ssim` default to the **YIQ** colour space, so `color_space='ycbcr'` is set
    explicitly.
  - Every PSNR is cross-checked against an independent float64 implementation (`utils.py`) and
    must agree to within 0.01 dB.
- **NIQE, PIQE, BRISQUE:** pyiqa `niqe_matlab`, `piqe` and `brisque_matlab` on the full RGB
  image (no crop), on CPU, since NIQE and BRISQUE use float64, which MPS lacks. They are also
  computed on the HR ground truth as a reference row.
- **Statistics:** mean ± sample standard deviation over the 100 images.
- **Time:** wall-clock per image, from the LR array in memory to the SR array in memory.
  Pre/post-processing and host↔device copies are included, disk I/O is excluded, and warm-up
  runs are discarded.
  - **CPU:** all six methods on the same CPU (same-device comparison).
  - **MPS:** the three CNNs on the Apple GPU (cv2 interpolation has no GPU path).
  - **CPU caveat:** PyTorch 2.15 for macOS arm64 has no oneDNN and lowers convolutions to
    im2col. For SRResNet's final 9×9 conv at 480×320, the ~3.2 GB buffer thrashes an 8 GB
    machine (35–110 s per image). On CPU, that layer and SRCNN are therefore evaluated in
    spatial tiles with a halo of real context, which is mathematically identical (max deviation
    about 4×10⁻⁶).

### Sanity checks (enforced by `evaluate.py`)
For the main protocol:
- bicubic Y-PSNR within 25.7–26.3 dB and SSIM within 0.65–0.69
- SRResNet within 27.2–27.8 dB
- SRGAN within 25.0–26.5 dB, with NIQE at least 1.0 below SRResNet's
- SRCNN at least 0.4 dB above bicubic
- PSNR order nearest < bilinear < bicubic

Results are in `results/sanity_checks.md`.

### Reproducibility notes
- All seeds are fixed (Python, NumPy, torch; seed 0). The patch bank is deterministic.
- MPS convolution kernels are not bit-deterministic, so retraining SRCNN can move its numbers
  slightly. Everything else (interpolation, pretrained networks, metrics) is deterministic.
- `results/findings.md` is the written analysis of the reported run.
