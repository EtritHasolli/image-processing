# Study guide: ×4 super-resolution project

*Read this the evening before or the morning of the meeting with the professor.*
Every number here comes from the project's result files (`results/`) or from the code.

> **Two guides, one project.** [Udhezuesi_i_projektit_SR_x4.pdf](Udhezuesi_i_projektit_SR_x4.pdf)
> is the same material in Albanian (35 pages, 32 questions and answers). This English guide covers
> the same ideas and adds a **code walkthrough**: what every file and important function does, with
> clickable links to the exact lines. The glossary at the end gives the Albanian term for every
> concept, in case the discussion is in Albanian.

---

## How to use this guide

| Time you have | Read |
|---|---|
| **20 minutes** | §1 (the project on one page), §11 (perception–distortion trade-off), §17 (questions) |
| **1 hour** | §1–§12, then skim §17 |
| **The full evening** | Everything, and open each file in VS Code while reading §15 (code walkthrough) |

**Learn by heart:** the 60-second summary and the "10 numbers" box in §1. Everything else you
should *understand*, not memorise.

**Contents**

1. [The project on one page](#1-the-project-on-one-page)
2. [The problem: what ×4 super-resolution is](#2-the-problem-what-4-super-resolution-is)
3. [Images, colour and the Y channel](#3-images-colour-and-the-y-channel)
4. [Interpolation: nearest, bilinear, bicubic](#4-interpolation-nearest-bilinear-bicubic)
5. [Neural network basics](#5-neural-network-basics)
6. [SRCNN: the network we trained](#6-srcnn-the-network-we-trained)
7. [SRResNet: a deep residual network](#7-srresnet-a-deep-residual-network)
8. [SRGAN: same network, different loss](#8-srgan-same-network-different-loss)
9. [Data and evaluation protocol](#9-data-and-evaluation-protocol)
10. [Quality metrics](#10-quality-metrics)
11. [Results](#11-results)
12. [Speed](#12-speed)
13. [Sanity checks, validity and reproducibility](#13-sanity-checks-validity-and-reproducibility)
14. [Limitations and future work](#14-limitations-and-future-work)
15. [Code walkthrough, file by file](#15-code-walkthrough-file-by-file)
16. [How to run it and how to demo it](#16-how-to-run-it-and-how-to-demo-it)
17. [Questions the professor may ask, with answers](#17-questions-the-professor-may-ask-with-answers)
18. [Glossary (English, Albanian)](#18-glossary-english-albanian)
19. [Checklist for the day](#19-checklist-for-the-day)

---

## 1. The project on one page

**The question.** If all we have is a small image, for example 120×80 pixels, how well can we
rebuild the version four times larger (480×320)? Which method does it best, and what exactly does
"best" mean?

**What we did.** We compared **six** ×4 super-resolution methods on the standard test set
**BSD100** (100 natural photos). For each photo we shrank the original 4×, gave the small version to
each method, and compared the result with the original.

| # | Method | Family | How it works, in short | Trained by us? |
|---|---|---|---|---|
| 1 | Nearest neighbour | interpolation | copies the closest pixel | – |
| 2 | Bilinear | interpolation | weighted average of 2×2 pixels | – |
| 3 | Bicubic | interpolation | weighted average of 4×4 pixels with a cubic curve | – |
| 4 | **SRCNN** | CNN, MSE loss | 3 convolution layers, 57,281 parameters | **Yes**, on DIV2K (43 min) |
| 5 | **SRResNet** | CNN, MSE loss | 16 residual blocks, 1.55 million parameters | No, pretrained weights |
| 6 | **SRGAN** | GAN | the *same* network as SRResNet, trained with a perceptual + adversarial loss | No, pretrained weights |

**How we measured.** With two kinds of metric:
- **Fidelity to the original:** PSNR and SSIM, where higher is better (↑).
- **Naturalness without looking at the original:** NIQE, PIQE and BRISQUE, where lower is better (↓).

We also measured the processing time per image.

**The main result in five sentences.**
1. Methods that learn from examples beat fixed formulas. Our SRCNN gains **+0.80 dB** over bicubic
   and SRResNet gains **+1.51 dB**, on every one of the 100 images.
2. SRResNet is the most faithful method: **27.56 dB PSNR, SSIM 0.734**.
3. SRGAN uses the same network with a different loss. It loses **1.35 dB** of PSNR but looks much more
   natural: **NIQE 3.26**, almost the same as real photos (3.14).
4. The metrics don't always agree. Two of the three no-reference metrics rank blocky
   **nearest neighbour second best**.
5. Evaluation details matter. A ~1 pixel misalignment in the ready-made test inputs lowers the score
   by up to **1.23 dB**.

> ### If you remember only 10 numbers
> | Number | Meaning |
> |---|---|
> | **15 of 16** | pixels of the ×4 output don't exist in the input (93.75 %) and must be guessed |
> | **26.05 dB · 0.671** | bicubic, the reference point (PSNR · SSIM) |
> | **26.85 dB (+0.80)** | our SRCNN; better than bicubic on 100/100 images |
> | **27.56 dB · 0.734** | SRResNet, the most faithful method; +1.51 dB over bicubic |
> | **−1.35 dB** | PSNR that SRGAN loses compared with SRResNet (worse on 100/100 images) |
> | **5.45 → 3.26** | NIQE from SRResNet to SRGAN; real photos score 3.14 (better on 99/100) |
> | **57,281 · 1.55 M** | parameters of SRCNN · SRResNet/SRGAN (about 27× more) |
> | **43.4 min · 30.13 dB** | SRCNN training time; best validation PSNR (epoch 25) vs 29.08 dB for bicubic |
> | **0.1 · 19 · 39 ms** | time per image: interpolation (CPU) · SRCNN · SRResNet/SRGAN (Apple M2 GPU) |
> | **7/7 · 27.56 = 27.56** | sanity checks passed; SRResNet exactly reproduces the reference repository's number |

> ### The 60-second summary (you can say this word for word)
> "Super-resolution means rebuilding a large image from a small one. When we enlarge 4 times, 15 of
> every 16 pixels don't exist in the input and have to be guessed. We compared three classical
> interpolation methods, two convolutional networks trained with mean squared error, and one GAN, on
> 100 photos from BSD100. The networks beat interpolation on every image. But the most interesting
> comparison is SRResNet versus SRGAN: the same network, only the loss function changes. SRResNet is
> more faithful to the original; SRGAN looks more natural, but it invents details that are not
> there. This is the perception–distortion trade-off. We also learned that metrics can mislead, and
> that small details of the evaluation protocol can change results by more than one dB."

![Before and after: input, SRResNet, SRGAN, original](figures/presentation/before_after_108005.png)

---

## 2. The problem: what ×4 super-resolution is

### 2.1 Pixels and resolution
A digital image is a regular grid of pixels. Each pixel has three colour values, red, green and blue
(R, G, B), each from 0 to 255 (`uint8`). Resolution is the number of pixels, width × height. More
pixels can show finer detail: thin lines, text, hair, texture.

### 2.2 What "×4" means
**Single-image super-resolution (SISR)** takes one **low-resolution (LR)** image and produces a
**super-resolved (SR)** image. To evaluate it, we compare SR with the **high-resolution (HR)**
original, also called the **ground truth**.

×4 means width and height grow 4×, so the number of pixels grows **16×**:

| | Size | Pixels |
|---|---|---:|
| Input (LR) | 120 × 80 | 9,600 |
| Output (SR) / original (HR) | 480 × 320 | 153,600 |
| Pixels that must be "invented" | 15 of every 16 | 93.75 % |

### 2.3 Why the problem is *ill-posed*
An **ill-posed problem** has no single solution, because the data are not enough to determine the answer.

When an image is shrunk, each LR pixel becomes roughly a weighted average of a ~4×4 block of HR
pixels. Details smaller than that block (thin lines, texture, very sharp edges) are lost. **Many
different HR images give almost the same LR image.** For example, fabric with very fine stripes and a
uniform grey surface can shrink to nearly the same small image.

So there is no single "correct" answer. Every method must bring **prior knowledge** about what
natural images look like:
- **Interpolation** simply assumes the image changes smoothly between pixels.
- **Neural networks** learn this knowledge from thousands of real photos.

### 2.4 The degradation model: how the input is created
The LR image is created artificially from HR by **bicubic ×1/4 downscaling with anti-aliasing**,
like MATLAB's `imresize`. That makes the experiment controlled: we know the original exactly and can
measure how far every result is from it. Real-world small images also have noise, camera blur and
JPEG compression, which we don't model (see §14).

### 2.5 Where super-resolution is used
- digital zoom in cameras and phones
- upscaling old videos or low-resolution streams
- satellite and aerial images
- restoring old photos
- medical images and security cameras. These need special care, because invented details can lead
  to wrong conclusions (see §11.4).

### 2.6 Two goals that conflict
- **Fidelity:** the result is as close as possible to the original, pixel by pixel.
- **Naturalness (perceptual quality):** the result looks like a real, sharp photo.

The project shows **you cannot maximise both at the same time**. That is the central message of the work.

---

## 3. Images, colour and the Y channel

### 3.1 YCbCr
Besides RGB, an image can be written in the **YCbCr** colour space:
- **Y** is **luma** (brightness): how light the pixel is.
- **Cb, Cr** are the **chroma** channels: they carry the colour (blue-difference and red-difference).

The project uses the **ITU-R BT.601 "studio swing"** conversion, exactly like MATLAB `rgb2ycbcr`,
with R, G, B in [0, 1]:

```
Y  = 16  + ( 65.481 R + 128.553 G +  24.966 B)      → Y in [16, 235]
Cb = 128 + (-37.797 R -  74.203 G + 112.000 B)
Cr = 128 + (112.000 R -  93.786 G -  18.214 B)
```

In code this is the matrix `_RGB2YCBCR` in [utils.py:125](utils.py#L125). The inverse conversion
uses the inverted matrix ([utils.py:130](utils.py#L130)).

### 3.2 Why we work on Y
The human eye is **much more sensitive to detail in brightness than in colour**. (JPEG compression
and TV standards exploit the same fact by storing colour at lower resolution.) So:
- **PSNR and SSIM are measured on Y.** This is also the convention in super-resolution papers.
- **SRCNN processes only Y.** The colour channels Cb and Cr come from the bicubic image.

### 3.3 Anti-aliasing
When shrinking an image, very fine detail (finer than the new pixel grid can represent) can turn into
false patterns: wavy **moiré** or jagged edges. This is **aliasing**. An anti-aliased resize
**blurs slightly before sampling** to remove those frequencies. MATLAB's `imresize` does this by
widening the bicubic kernel by the scale factor when downscaling.

### 3.4 Mod-crop
BSD100 HR images are 481×321 (or 321×481). Those sizes are not divisible by 4, so every HR image is
cropped to **480×320**, anchored at the top-left, like MATLAB's `modcrop`
([utils.py:109](utils.py#L109)). Then HR is *exactly* 4× LR, which the code asserts.

---

## 4. Interpolation: nearest, bilinear, bicubic

With interpolation, **each new pixel is a weighted average of the input pixels around it.** A fixed
**kernel** gives the weights, and it is the same for every image. **Interpolation never adds new
information**; it only decides how to spread the existing pixels.

| Method | Neighbours used | Kernel | What the result looks like |
|---|---|---|---|
| **Nearest** | 1 pixel | box: copies the closest value | blocks, staircase edges |
| **Bilinear** | 2 per axis → 2×2 = 4 | triangle: weight falls linearly with distance | smooth but blurry |
| **Bicubic** | 4 per axis → 4×4 = 16 | cubic curve (Keys kernel, parameter *a*) with negative lobes | a bit sharper, slight "halo" at edges |

![Interpolation kernels and their output on a sharp edge](figures/presentation/interpolation_explained.png)

**Top row:** each kernel (weight vs distance). **Bottom row:** the actual OpenCV ×4 output for a sharp
edge going from 0.2 to 0.8. Nearest gives a hard step, bilinear a soft ramp, and bicubic a steeper ramp
with **overshoot** (0.13–0.87).

### 4.1 A worked example (1-D, bilinear)
Two neighbouring input pixels have values 0.2 and 0.8. An output pixel that lies ¼ of the way from the
first to the second gets `0.75 × 0.2 + 0.25 × 0.8 = 0.35`. The closer neighbour gets more weight.
In 2-D, this is done along x, then along y. With nearest, the same pixel would simply copy 0.2.

### 4.2 Bicubic overshoot
The bicubic kernel has **negative parts** (the dips below zero in the figure). They make edges a bit
steeper, but they also cause **overshoot**: next to an edge from 0.2 to 0.8, OpenCV's output dips
slightly below 0.2 (to 0.13) and rises slightly above 0.8 (to 0.87). In an image this shows as a thin
light or dark line along edges, called a "halo" or **ringing**.

### 4.3 Two versions of bicubic, used for two different jobs
| | Kernel parameter | Anti-aliasing | Used for |
|---|---|---|---|
| OpenCV `cv2.INTER_CUBIC` | a = −0.75 | no | the "Bicubic" method being compared, and SRCNN's input |
| MATLAB `imresize` (pyiqa port) | a = −0.5 | yes | **creating** the LR test inputs (downscaling) |

The three interpolation methods in the comparison are `cv2.resize` with `INTER_NEAREST`,
`INTER_LINEAR` and `INTER_CUBIC`, applied to the RGB `uint8` LR image ([infer.py:30-36](infer.py#L30-L36)).

| Strengths | Weaknesses |
|---|---|
| extremely fast: about 0.1 ms per image | cannot restore lost detail |
| no training or data needed | blocky (nearest) or blurry (bilinear, bicubic) |
| predictable: never invents details | lower PSNR than the networks on every image |

**Why we included them:** they are the standard baselines in super-resolution papers and show the
limit of what a fixed formula can do.

---

## 5. Neural network basics

### 5.1 Convolution
A **filter** (or **kernel**) is a small table of numbers, for example 3×3, 5×5 or 9×9. It slides over
the image. At each position it multiplies the pixels under it by its own numbers and sums them into
a single value. That operation is a **convolution**. One filter might detect, say, horizontal edges.
A **convolutional layer** has many filters (e.g. 64), and each produces a **feature map**.

> **Link with interpolation:** interpolation is *also* a convolution, but with fixed weights
> chosen by a human. A **convolutional neural network (CNN)** *learns* its weights from examples.

### 5.2 Activation functions: ReLU and PReLU
- `ReLU(x) = max(0, x)`: negative values become zero, positives stay.
- Without a non-linearity between layers, several convolutions in a row would equal **a single
  convolution**, and the network couldn't learn complicated relationships.
- **PReLU** (parametric ReLU) is like ReLU, but the negative part is multiplied by a **learned**
  coefficient *a*: `PReLU(x) = x` if x > 0, otherwise `a·x`. SRResNet uses PReLU.

### 5.3 Parameters (weights)
The numbers inside the filters, plus one **bias** per filter, are the network's **parameters** or
**weights**. Training changes them. SRCNN has **57,281**; SRResNet has **1,547,350 (≈ 1.55 M)**.

### 5.4 Loss function
The **loss** is a number that measures how far the network's output is from the target. Training
tries to make it as small as possible. The most common loss is the **mean squared error (MSE)**: the
average of the squared difference at every pixel. SRCNN and SRResNet are trained with MSE; SRGAN uses
a different loss (§8).

### 5.5 Training, step by step
1. Give the network a **batch** of examples (for SRCNN: 128 patches).
2. Compute the output and the loss.
3. **Backpropagation** computes the **gradient**: how the loss changes when each weight changes a little.
4. The **optimizer** changes every weight a little, in the direction that lowers the loss.
5. Repeat thousands of times.

| Term | Meaning |
|---|---|
| Iteration | one training step on one batch |
| Epoch | a fixed number of iterations; for our SRCNN, 2,500 |
| Learning rate | how big the weight-change step is |
| Adam | an optimizer that adapts the step size for each weight using averages of recent gradients; fast and stable |
| Cosine decay | the learning rate decreases like half a cosine wave, from its starting value down to 1 % of it: big steps early, small steps at the end |
| He initialisation | random starting weights scaled so the signal neither fades nor explodes through ReLU layers |

### 5.6 Overfitting and validation
**Overfitting** is when a model memorises its training data and performs badly on new data. We detect
it by measuring performance on **validation images** the model never trains on. If training loss
keeps falling while validation gets worse, it's overfitting. We keep the **checkpoint** (saved copy of
the weights) with the best validation PSNR.

### 5.7 Key concept: why an MSE loss gives blurry images
> For the same LR image there are **many possible HR images**. For example, a tiger's hairs could be
> in slightly different positions. A model that minimises MSE learns to output **the average of all
> those possibilities**, because the average has the smallest expected squared error. But the average
> of many sharp textures in different positions is a **smooth, blurry** surface.
> The result: **high PSNR** (small error on average) but an image that **looks soft**. This is
> exactly why SRGAN exists.

---

## 6. SRCNN: the network we trained

**SRCNN** (Super-Resolution Convolutional Neural Network; Dong, Loy, He and Tang, ECCV 2014,
extended in TPAMI 2016) was the first convolutional network for super-resolution. **It does not
enlarge the image itself.** It takes the bicubic-enlarged image and learns to sharpen it.

```
LR 120×80 RGB
   │  cv2 bicubic ×4                                    (fixed step)
   ▼
480×320 RGB ──► convert to YCbCr, take Y (scaled to [0,1])
   │
   ▼
Conv 9×9, 64 filters + ReLU     "patch extraction and representation"    ┐
Conv 5×5, 32 filters + ReLU     "non-linear mapping"                     │ learned
Conv 5×5,  1 filter             "reconstruction" → new Y channel         ┘ (57,281 params)
   │
   ▼
new Y + Cb, Cr from the bicubic image ──► back to RGB, clip, round ──► 480×320 RGB
```

### 6.1 What each layer does
1. **Patch extraction and representation:** 64 filters of 9×9 describe every small region of the blurry image.
2. **Non-linear mapping:** 32 filters of 5×5 turn the description of a *blurry* patch into the
   description of a *sharp* patch.
3. **Reconstruction:** one 5×5 filter combines these into the final brightness value. The authors
   relate this structure to the earlier "sparse coding" method.

"Same" zero padding keeps the output the same size as the input. Each output pixel "sees" 8 pixels in
every direction: `(9−1)/2 + (5−1)/2 + (5−1)/2 = 8`, so a **17×17 receptive field**. That 8 is the
`HALO = 8` constant in [models/srcnn.py:27](models/srcnn.py#L27).

| Layer | Calculation | Parameters |
|---|---|---:|
| Conv1: 1 → 64, 9×9 | 1·64·9·9 + 64 | 5,248 |
| Conv2: 64 → 32, 5×5 | 64·32·5·5 + 32 | 51,232 |
| Conv3: 32 → 1, 5×5 | 32·1·5·5 + 1 | 801 |
| **Total** | | **57,281** |

### 6.2 Training configuration
| Item | Value |
|---|---|
| Data | 320,000 random 33×33 Y-channel patches from 800 DIV2K photos (400 per photo) |
| Loss | MSE |
| Optimizer | Adam, batch 128 |
| Learning rate | 1×10⁻³ for conv1 and conv2; **1×10⁻⁴ for conv3** (10× smaller, as in the paper) |
| Schedule | cosine decay down to 1 % of the starting value |
| Length | 28 epochs × 2,500 iterations = 70,000 iterations ≈ 9 million patches seen (70,000 × 128) |
| Initialisation | He for conv1 and conv2; normal N(0, 10⁻³) for conv3 |
| Seed | 0 (Python, NumPy, PyTorch) |
| Hardware and time | Apple M2 GPU (PyTorch MPS); **43.4 min** (2,605 s), about 90 s per epoch |
| Model selection | checkpoint with the best validation PSNR (DIV2K 0801–0810) |

**Why does the last layer get a 10× smaller learning rate?** The original paper does it. The last
layer directly produces pixel values, and big changes to its weights destabilise the output; a smaller
step makes training more stable.

**How the learning rate was chosen: a pilot experiment.** Before the full run, three short runs
(3 epochs × 1,000 iterations, same data and seed) were compared ([results/srcnn_lr_pilot/README.md](results/srcnn_lr_pilot/README.md)):

| Learning rate (conv1, conv2; conv3 = ÷10) | Validation PSNR after 3,000 iterations |
|---|---|
| 3×10⁻³ | 29.592 dB |
| **1×10⁻³ (chosen)** | **29.672 dB** |
| 3×10⁻⁴ | 29.576 dB |
| bicubic on the same images | 29.080 dB |

### 6.3 Training curves
![SRCNN training curves](figures/srcnn_training_curves.png)

- **Training loss** falls from 0.00290 (epoch 1) to 0.00197 (epoch 28).
- **Validation PSNR** fluctuates early, while the learning rate is high (29.39 dB at epoch 3,
  29.16 dB at epoch 6), then settles around 30.12 dB from epoch 21.
- **Best checkpoint:** epoch 25, **30.131 dB**, i.e. +1.05 dB over bicubic on the same validation photos.
- **No sign of overfitting:** validation PSNR doesn't drop at the end. The model is small (57k
  parameters) compared with 320k patches.

### 6.4 Result on BSD100
SRCNN reaches **26.85 dB, SSIM 0.7094**: +0.80 dB over bicubic, and better than bicubic on **all 100
images** (per-image gain from +0.11 to +2.85 dB).

| Strengths | Weaknesses |
|---|---|
| small and simple; trains on a laptop in 43 min | works at high resolution (480×320), so it's slow for its size |
| consistent improvement over bicubic, on every image | only 3 layers: limited capacity |
| clean test of *learning* vs a *fixed formula* | depends on bicubic upscaling; processes only brightness |

---

## 7. SRResNet: a deep residual network

**SRResNet** comes from the same paper as SRGAN (Ledig et al., CVPR 2017). Unlike SRCNN, it takes
the **small RGB image directly** and enlarges it itself, **at the end**.

```
LR 120×80 RGB
  ▼
Conv 9×9, 64 + PReLU ───────────────────────────┐ (long skip connection)
  ▼                                             │
16 × residual block:                            │
     x ─► Conv3×3 ─► BN ─► PReLU ─► Conv3×3 ─► BN ─► (+x)
  ▼                                             │
Conv 3×3 + BN ──────────────────────────────► (+) 
  ▼                          everything above works at 120×80
Upsample block: Conv 3×3 (64→256) ─► PixelShuffle ×2 ─► PReLU    → 240×160
Upsample block: Conv 3×3 (64→256) ─► PixelShuffle ×2 ─► PReLU    → 480×320
  ▼
Conv 9×9, 64 → 3  ─► clamp to [0, 1] ─► RGB 480×320
```

### 7.1 Residual blocks and skip connections
A residual block doesn't compute its output from scratch. It computes only a **correction F(x)** and
adds it to its input: **output = x + F(x)**. The path that bypasses the block is the **skip
connection**. This makes deep networks easier to train:
- if a block doesn't need to change anything, it only has to learn F(x) ≈ 0;
- gradients flow back easily through many layers.

SRResNet has 16 such blocks, plus one **long skip connection** that adds the first layer's features
after all the blocks. In code: `x + self.rcb(x)` ([models/srresnet.py:30](models/srresnet.py#L30)) and
`self.conv2(self.trunk(conv1)) + conv1` ([models/srresnet.py:59](models/srresnet.py#L59)).

**Batch normalisation (BN)** normalises values inside the network so training is more stable.

### 7.2 Pixel shuffle: learned upscaling
The convolution before each upscaling step produces **4× more channels** (64 → 256). **Pixel shuffle**
rearranges these channels in space: every group of 4 channels becomes a **2×2 block of pixels**.
So 120×80×256 becomes 240×160×64, and the second step gives 480×320. This is also called
**sub-pixel convolution**. The network *learns* how to upscale instead of using a fixed formula
like bicubic.

> **Why it's fast for its size:** most of the work (the 16 blocks) happens at 120×80 = 9,600
> positions, **16× fewer** than the 153,600 positions where SRCNN works. So SRResNet has 27× more
> parameters but is only about 2× slower (§12).

### 7.3 The pretrained weights and how we load them
- **Source:** the GitHub repository Lornatang/SRGAN-PyTorch, pinned to commit `da74ea5`. The
  repository's author trained the weights with MSE, on 96×96 HR patches from ImageNet.
- **Weight names:** the requested files (`SRResNet_x4-SRGAN_ImageNet`, `SRGAN_x4-SRGAN_ImageNet`)
  were renamed upstream on 2025-12-01 to `SRResNet_x4-ImageNet` and `SRGAN_x4-ImageNet`, and the old
  Hugging Face repository now returns HTTP 401. We used the renamed files, **verified with SHA-256**.
  We can't prove they are bit-identical to the old ones, but they **reproduce the repository's
  published BSD100 numbers**.
- **Preprocessing** matches the repository: BGR → RGB, ÷255, values in [0, 1], no mean/std
  normalisation. The network clamps its output to [0, 1].
- **Rounding instead of truncation:** the repository converts the output with `astype(uint8)`, which
  *cuts off* the decimals (lowering values by up to 1 grey level). We **round**, like every other method.
- **Strict loading:** the repository's loader silently skips keys that don't match, which could hide
  a bug. We load with `strict=True`, after removing the `_orig_mod.` prefix that `torch.compile` adds.

### 7.4 Result
SRResNet is the most faithful method: **27.56 dB and SSIM 0.7342**, which is +1.51 dB over bicubic and
+0.71 dB over SRCNN. It beats SRCNN on all 100 images and has the highest PSNR on **every single image**.

> **Careful when comparing SRCNN with SRResNet:** the 0.71 dB gap mixes three things: architecture
> (much deeper), training data (ImageNet vs DIV2K) and training budget. You can't say the whole gap
> comes from the architecture alone.

| Strengths | Weaknesses |
|---|---|
| best PSNR and SSIM | textures come out smooth (the MSE averaging effect) |
| efficient, because it works mostly at low resolution | we didn't train it; it was trained on other data |
| same generator as SRGAN, which allows a clean comparison | 27× more parameters than SRCNN |

---

## 8. SRGAN: same network, different loss

**SRGAN** (Ledig et al., 2017) keeps the SRResNet network **unchanged** and changes only **what the
network learns to do**, i.e. the loss function.

### 8.1 What a GAN is
A **GAN** (Generative Adversarial Network) has two networks trained against each other:
- The **generator** creates images. Here it is the SRResNet network.
- The **discriminator** tries to tell real photos from images the generator made.

The generator is rewarded when it fools the discriminator. **Analogy:** a counterfeiter and a bank
expert. The better the expert gets, the better the fakes must become. In the end the generator
produces images that "look real".

### 8.2 SRGAN's loss
| Component | What it measures | Weight |
|---|---|---|
| Pixel loss | MSE between result and original | 1.0 |
| Content (perceptual) loss | difference between **VGG19** features of a deep layer, for the result and for the original | 1.0 |
| Adversarial loss | how well the generator fools the discriminator | 0.001 |

The weights are from the training configuration of the repository the weights came from; the original
paper uses the VGG content loss plus 10⁻³ × adversarial loss. SRGAN training **starts from the trained
SRResNet**.

**VGG19** is an image-classification network trained on ImageNet (1,000 classes). Its deep layers
describe **textures and shapes, not individual pixels**. Comparing in that space asks the result to
"look like the same content", not to match every pixel. This lets the network pick a **plausible sharp
texture** instead of the blurry average.

> **At test time only the generator runs.** VGG19 and the discriminator are used only during
> training and then thrown away. So SRGAN has exactly the same architecture and speed as SRResNet:
> 38.7 ms per image on the M2 GPU.

### 8.3 Result
PSNR **26.21 dB**, SSIM **0.6857**, but **NIQE 3.26, PIQE 18.86 and BRISQUE 20.38**: the best on all three
no-reference metrics. Compared with SRResNet: −1.35 dB PSNR and −0.049 SSIM (worse on 100/100
images), but better NIQE on 99/100 images.

| Strengths | Weaknesses |
|---|---|
| sharp textures that look photographic | **invents details** that aren't in the original ("hallucinations") |
| NIQE almost equal to real photos | lower PSNR and SSIM than SRResNet |
| same speed as SRResNet | risky for text, medical or legal images |

**Why we chose it:** it has the same architecture and speed as SRResNet, so **any difference comes
only from the loss**. That is the cleanest way to show the perception–distortion trade-off.

### 8.4 Why these methods and not others
Our rule: **one method per idea** (fixed kernel, small CNN, deep CNN, adversarial loss), each small
enough to run on a laptop.

| Alternative | What it is | Why we didn't use it |
|---|---|---|
| Lanczos and other kernels | fixed interpolation with a wider, sinc-based window | same family as bicubic; bicubic is the standard reference in papers |
| EDSR, RCAN, SwinIR | larger CNNs and transformers with higher PSNR than SRResNet | much larger and slower; SRCNN → SRResNet already shows what depth buys |
| ESRGAN, Real-ESRGAN | improved GANs with a different generator (Real-ESRGAN also models real blur and noise) | different generator from SRResNet, so the effect of the loss would not be isolated |
| Diffusion models (e.g. SR3) | create detail by removing noise step by step | many network passes per image: too slow and memory-hungry for a laptop GPU |

> **The controlled experiment:** in science, to know a factor's effect you change only that factor
> and keep the rest the same. SRResNet vs SRGAN does exactly that: same architecture, same number
> of parameters, same speed, and only the loss function changes. So we can say with confidence that
> the difference comes from the loss.

---

## 9. Data and evaluation protocol

| Dataset | What it contains | What it was used for |
|---|---|---|
| **DIV2K train** | 800 high-quality photos (about 2K) | SRCNN training only |
| **DIV2K valid 0801–0810** | 10 photos | validation during training: choosing the best checkpoint |
| **BSD100** | 100 natural photos, 481×321 or 321×481 | testing all six methods (all reported results) |

### 9.1 Why training and testing use different datasets
If you test a model on the photos it trained on, it can look better than it really is, because it has
"memorised" them. So DIV2K is used **only for training** and BSD100 **only for testing**. The validation
images (0801–0810) only choose the best moment of training and are never used for the final results.
BSD100 is a standard dataset in super-resolution papers, so our numbers can be compared with the
literature.

### 9.2 How the LR inputs are created (main protocol)
- Bicubic ×1/4 downscaling **with anti-aliasing, compatible with MATLAB `imresize`**, applied to the
  mod-cropped HR (480×320).
- The result is rounded to integers 0–255 (`uint8`), like a real image.
- It uses `pyiqa.matlab_utils.imresize` (S. Son's port of the MATLAB function), **not** OpenCV or
  PIL, because this is the protocol of the papers ([data.py:139](data.py#L139)).

### 9.3 A discovery during the data checks: the ~1 pixel trap
The BSD100 archive ships ready-made LR images (`BSD100_LR_x4`). The code checked how they were made
and found ([results/data_checks.json](results/data_checks.json)):
- all 100 are **bit-for-bit identical to PIL bicubic of the uncropped 481×321 HR** (max difference 0);
- compared with our LR (MATLAB from the cropped HR), only 29.8 % of pixels match on average, with a
  maximum difference of 62 grey levels.

**Why that matters:** each provided LR pixel covers `481/120 × 321/80 = 4.008 × 4.0125` HR pixels
instead of 4 × 4. The error grows towards the bottom-right corner, up to about **1 pixel** of shift
against the 480×320 ground truth.

**Decision:** the main table uses our LR (MATLAB bicubic from the cropped HR, the paper protocol).
All six methods were *also* run on the provided LR, with the same HR, and reported as an appendix
([results/appendix_provided_lr/](results/appendix_provided_lr/)).

| Method | PSNR, main protocol | PSNR, provided LR | Loss |
|---|---:|---:|---:|
| Nearest | 25.04 | 24.73 | −0.31 dB |
| Bilinear | 25.54 | 25.26 | −0.29 dB |
| Bicubic | 26.05 | 25.65 | −0.40 dB |
| SRCNN | 26.85 | 26.06 | −0.79 dB |
| SRGAN | 26.21 | 25.24 | −0.97 dB |
| SRResNet | 27.56 | 26.34 | **−1.23 dB** |

- **Sharper methods lose more.** A sharp edge shifted by a fraction of a pixel creates large pixel
  differences; a blurry image barely changes when shifted.
- **The ranking changes:** with the provided LR, SRGAN falls *below* bilinear and bicubic in PSNR
  (25.24 vs 25.26 and 25.65).
- **No-reference metrics barely move** (|ΔNIQE| ≤ 0.04), because they don't compare with the original.

> **Lesson:** protocol details can matter as much as the differences between methods. Published ×4
> numbers are comparable only when LR generation and border cropping are identical.

### 9.4 SRCNN training pairs
1. For each of the 800 DIV2K photos: mod-crop, MATLAB bicubic ×1/4, round to `uint8`.
2. Enlarge back ×4 with `cv2.INTER_CUBIC`, **the same operation used at test time**. That is the
   SRCNN input; the target is HR.
3. From each photo take 400 random 33×33 patches of the Y channel, with fixed seed 0. In total
   **320,000 patches**, stored as `float16` (half precision, to save memory: about 1.5 GB).
4. Validation: the full photos 0801–0810, prepared the same way.

> **Why the same upscaling in training and testing?** The network learns to correct one *specific*
> kind of blur. If the training input is made differently from the test input, the network learns to
> fix the wrong error and performs worse.

---

## 10. Quality metrics

| Kind | Metrics | Needs the original? | Measures |
|---|---|---|---|
| **Full-reference** | PSNR ↑, SSIM ↑ | yes | how close the result is to the original (fidelity) |
| **No-reference** | NIQE ↓, PIQE ↓, BRISQUE ↓ | no | how "natural" the image looks statistically |

### 10.1 PSNR: peak signal-to-noise ratio
```
MSE  = (1/N) · Σ (xᵢ − yᵢ)²
PSNR = 10 · log10( MAX² / MSE )     [dB]
```
x is the result, y the original, N the number of pixels and MAX the largest possible value (255, or 1
for values in [0, 1]). Higher is better.

- **+1 dB** means MSE is multiplied by 10⁻⁰·¹ ≈ 0.794, so about **21 % less error**. **+3 dB** ≈ half the MSE.
- **Intuition:** 26.05 dB (bicubic) means the typical (RMS) error is about **12.7 grey levels**;
  27.56 dB (SRResNet) is about **10.7 grey levels**.
- **Weakness:** every pixel counts equally. A blurry, "safe" result gets a good PSNR even though
  the eye sees it as soft. PSNR doesn't always match human perception.

### 10.2 SSIM: structural similarity
```
SSIM(x, y) = (2·μx·μy + C1)(2·σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2))
```
SSIM (Wang et al., 2004) is computed in small windows around every pixel (typically an 11×11
Gaussian window) and then averaged:
- **μ** are the local means (brightness);
- **σ²** are the variances (contrast);
- **σxy** is the covariance (structure);
- **C1, C2** are small constants that avoid division by zero.

1 means identical images; higher is better. SSIM is closer to how we perceive edges and structure than PSNR.

### 10.3 Why on Y, and why crop 4 pixels?
- **Y channel:** the eye is most sensitive to brightness; it's the papers' convention; and SRCNN
  only processes Y, so comparing on Y is fair for all methods.
- **4 pixels cropped from each border:** methods treat image borders differently (zero padding,
  mirroring and so on). Cropping a band equal to the scale factor (4) removes those effects, which
  have nothing to do with the method's quality. It's also a standard convention.

### 10.4 No-reference metrics
| Metric | How it works | Trained on human ratings? |
|---|---|---|
| **NIQE** (Mittal et al., 2013) | extracts "natural scene statistics" from the image and measures how far they are from a statistical model built on clean, undistorted photos | No (only clean photos) |
| **BRISQUE** (Mittal et al., 2012) | similar statistics, turned into a score by a model trained on human quality ratings | Yes |
| **PIQE** (Venkatanath et al., 2015) | estimates distortion (blockiness, noise) block by block (16×16) and pools it into one score | No (no training at all) |

The "natural scene statistics" are based on **MSCN coefficients** (mean-subtracted, contrast-normalised
pixel values). In clean natural photos they follow a characteristic bell-shaped distribution, and
blur, blocking or noise change its shape.

For all three, **lower is better**. They are used when no original exists, for example when enlarging
a real photo. We also computed them on the original HR photos as a reference: **NIQE 3.14, PIQE 30.35,
BRISQUE 19.95**.

### 10.5 Why both kinds?
A GAN can look natural (low NIQE) while being unfaithful (low PSNR). Using only one kind of metric would
hide this: PSNR would say "SRGAN is almost like bicubic"; NIQE would say "SRGAN is almost like real
photos". **Both are true at the same time.**

### 10.6 How they were computed in practice
- All five metrics come from the **pyiqa** library (IQA-PyTorch).
- **PSNR and SSIM:** `test_y_channel=True`, `crop_border=4` and `color_space='ycbcr'`. This detail
  matters: pyiqa's default is the **YIQ** colour space, not YCbCr, which would give different numbers.
- **NIQE, PIQE, BRISQUE:** `niqe_matlab`, `piqe`, `brisque_matlab`, on the full RGB image without
  cropping, on CPU. NIQE and BRISQUE need float64, which the Apple GPU doesn't support.
- **Independent check:** every PSNR is compared with an independent float64 implementation we wrote
  ([utils.py:149](utils.py#L149)). They must agree within 0.01 dB; the actual maximum difference was
  **4.33×10⁻⁴ dB**.
- **Statistics:** mean ± sample standard deviation (ddof = 1) over the 100 images. The deviation shows how
  different the images are from each other, **not** the uncertainty of the mean. "Wins on X/100" numbers
  are paired, image-by-image comparisons.

---

## 11. Results

| Method | PSNR (dB) ↑ | SSIM ↑ | NIQE ↓ | PIQE ↓ | BRISQUE ↓ | CPU (ms) ↓ | GPU (ms) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest | 25.04 ± 3.07 | 0.6295 | 10.71 | 58.50 | 41.49 | 0.101 | — |
| Bilinear | 25.54 ± 3.20 | 0.6461 | 7.11 | 89.08 | 49.62 | 0.092 | — |
| Bicubic | 26.05 ± 3.26 | 0.6714 | 6.07 | 83.91 | 54.64 | 0.143 | — |
| **SRCNN (ours)** | 26.85 ± 3.46 | 0.7094 | 5.72 | 75.61 | 46.59 | 122.2 | 19.10 |
| SRResNet | **27.56 ± 3.79** | **0.7342** | 5.45 | 78.78 | 43.42 | 306.0 | 38.72 |
| SRGAN | 26.21 ± 3.73 | 0.6857 | **3.26** | **18.86** | **20.38** | 305.1 | 38.72 |
| *Original (HR)* | — | — | 3.14 | 30.35 | 19.95 | — | — |

BSD100 ×4, 100 images, mean ± standard deviation. GPU = Apple M2 (MPS); OpenCV interpolation has no GPU
version. Full table with all ± values: [results/summary_table.md](results/summary_table.md).

### 11.1 How to read the table
Read it in two halves:
- **PSNR and SSIM measure fidelity to the original.** SRResNet wins, then SRCNN, SRGAN and the
  interpolation methods.
- **NIQE, PIQE and BRISQUE measure naturalness without the original.** SRGAN wins all three, and its
  NIQE (3.26) is very close to real photos (3.14).

The standard deviations are large (±3 dB) because some images are much harder than others: bicubic
scores 19.38 dB on the hardest image (167083) and 35.05 dB on the easiest (3096). That's why the paired
comparisons ("wins on X/100 images") are more convincing than the means alone.

### 11.2 Finding 1: fidelity grows with model capacity
- **PSNR / SSIM ranking:** SRResNet 27.56 / 0.7342 > SRCNN 26.85 / 0.7094 > SRGAN 26.21 / 0.6857 >
  bicubic 26.05 / 0.6714 > bilinear 25.54 / 0.6461 > nearest 25.04 / 0.6295.
- **SRCNN vs bicubic:** SRCNN, trained by us in 43 minutes, beats its own bicubic input on **all 100
  images**: +0.80 dB on average, from +0.11 to +2.85 dB.
- **SRResNet vs SRCNN:** SRResNet wins on all 100 images (+0.71 dB) and has the highest PSNR on every
  single image.
- **SSIM change vs bicubic:** SRCNN +0.038, SRResNet +0.063, SRGAN +0.014. Nearest (−0.042) and
  bilinear (−0.025) don't beat bicubic on any image.
- **SRGAN vs bicubic:** SRGAN gains only +0.16 dB and beats bicubic in PSNR on only 46/100 images, but in
  SSIM on 75/100.

![Fidelity gain over bicubic](figures/presentation/fidelity_gain_vs_bicubic.png)

### 11.3 Finding 2: the three no-reference metrics don't agree
- **NIQE** ranks the methods intuitively: SRGAN < SRResNet < SRCNN < bicubic < bilinear < nearest.
- **PIQE and BRISQUE put nearest neighbour second best**, ahead of every MSE-trained method:
  - **PIQE:** nearest 58.50 vs bicubic 83.91 and SRResNet 78.78. PIQE rates nearest better than both
    bilinear and bicubic on 100/100 images. **The hard block edges are read as "sharpness".**
  - **BRISQUE:** nearest 41.49 vs SRResNet 43.42.
- **SRGAN against the original:** PIQE rates SRGAN *better than the real photo* on 95/100 images
  (18.86 vs 30.35 on average). On NIQE and BRISQUE, SRGAN is close to the original and beats it on
  only 42/100 and 45/100 images.
- **Nearest's NIQE has a long tail:** median 9.08, maximum 52.2, 8 images above 15. That inflates its
  mean to 10.71.

> **Lesson:** a low no-reference score means "statistically looks natural *to that model*", not "is
> faithful to the original". You always have to look at the images too.

![No-reference metrics per method](figures/presentation/no_reference_metrics.png)

### 11.4 Finding 3 (the central one): the perception–distortion trade-off
SRResNet and SRGAN have identical architecture, size and speed; only the training loss differs.

| | SRResNet (MSE) | SRGAN (GAN) | Difference | On how many images |
|---|---:|---:|---:|---|
| PSNR ↑ | 27.56 dB | 26.21 dB | −1.35 dB | worse on 100/100 |
| SSIM ↑ | 0.7342 | 0.6857 | −0.049 | worse on 100/100 |
| NIQE ↓ | 5.45 | 3.26 | −2.19 | better on 99/100 |
| GPU time | 38.7 ms | 38.7 ms | 0 | — |

**Blau and Michaeli (CVPR 2018)** proved that **distortion** (error against the original, e.g. MSE) and
**perceptual quality** (how natural the image looks) cannot both be optimised all the way at the same
time: past a certain point, improving one makes the other worse. Our project shows this in practice:
- **MSE loss** pushes the network towards **the average of all possible images**: small error, but a soft image.
- **GAN loss** pushes the network to **pick one believable image**: sharp and natural, but not
  necessarily the true one.

![PSNR vs NIQE: the perception–distortion plane](figures/psnr_vs_niqe.png)

Fidelity (PSNR, right is better) against naturalness (NIQE, lower is better). **No method reaches the
ideal bottom-right corner.** SRResNet is furthest right; SRGAN is lowest, near the real-photo line.

![SRGAN minus SRResNet, per image](figures/presentation/srgan_vs_srresnet_per_image.png)

Each dot is one BSD100 image (SRGAN minus SRResNet). All 100 are left of zero (less faithful) and 99
are below zero (more natural). **The trade-off happens on every image, not just on average.**

### 11.5 Visual examples
| Image | Bicubic | SRCNN | SRResNet | SRGAN | NIQE: SRResNet · SRGAN · original |
|---|---:|---:|---:|---:|---|
| 21077, race car (the text "96") | 24.98 | 25.96 | 27.00 | 25.09 | 4.97 · 2.01 · 2.65 |
| 108005, tiger (fur, whiskers) | 24.86 | 25.61 | 26.28 | 24.85 | 6.41 · 2.72 · 2.88 |
| 223061, glass and steel lattice | 23.92 | 24.30 | 24.75 | 23.84 | 4.64 · 3.64 · 3.32 |
| 253027, zebra stripes | 21.38 | 21.94 | 22.73 | 21.66 | 5.42 · 2.98 · 3.47 |

PSNR in dB for the full image.

![Zoom on the race car's number](figures/presentation/zoom_strip_21077.png)

- **Race car "96":** bicubic and SRCNN stay blurry; SRResNet is soft but the digits are readable;
  **SRGAN produces sharp strokes that are not the real digits.** The network has learned what sharp
  text *looks like*, not what *this* text says.
- **Tiger:** bicubic and SRCNN are soft; SRResNet restores the main stripes but the fur is smooth;
  SRGAN creates sharp, photographic fur and whiskers that don't match the truth pixel by pixel.
- **Steel lattice:** SRResNet gives the cleanest straight lines; SRGAN adds sharp but irregular structure.

> **Practical consequence:** "realistic" doesn't mean "correct". For text, medical, legal or
> security-camera images, a method like SRGAN can invent details that lead to wrong conclusions, so a
> faithful method like SRResNet is preferred. For photos where appearance matters (art,
> entertainment), SRGAN may be the better choice.

---

## 12. Speed

| Method | CPU (ms / image) | Apple M2 GPU, MPS (ms / image) |
|---|---:|---:|
| Nearest | 0.101 ± 0.015 | — |
| Bilinear | 0.092 ± 0.017 | — |
| Bicubic | 0.143 ± 0.006 | — |
| SRCNN | 122.2 ± 4.1 | 19.10 ± 3.06 |
| SRResNet | 306.0 ± 5.0 | 38.72 ± 2.39 |
| SRGAN | 305.1 ± 3.3 | 38.72 ± 0.86 |

- **CPU:** on the same CPU, SRCNN is about **850× slower** than bicubic and SRResNet about **2,100×**,
  i.e. about three orders of magnitude.
- **GPU:** the GPU brings the networks down to 19 ms (SRCNN) and 39 ms (SRResNet, SRGAN).
- **SRResNet and SRGAN** have identical times because they are the same network.
- **GPU vs CPU outputs** differ by at most 1 grey level.

![Runtime per method](figures/runtime.png)

### 12.1 Why SRCNN is only ~2× faster despite 27× fewer parameters
Time depends on the **number of operations**, not just the number of parameters. Each weight is used
once **for every image position** where the filter is applied:
- SRCNN applies all its layers at **high resolution** (480×320 = 153,600 positions).
- SRResNet does most of its work at **low resolution** (120×80 = 9,600 positions, 16× fewer).

A rough count from the architectures gives about **8.8 billion** multiply-adds for SRCNN and about
**21 billion** for SRResNet, a ratio of ~2.4×. That matches the measured times (2.0× on GPU, 2.5× on CPU).

### 12.2 How time was measured
- **What's included:** wall-clock time per image, from the LR array in memory to the SR array in
  memory. Pre- and post-processing and CPU ↔ GPU copies are included; disk reading and writing are not.
- **Warm-up:** warm-up runs are discarded: 3 runs on one landscape and one portrait image per method
  and device (GPU kernels are prepared per image shape).
- **CPU:** all six methods on the same CPU, a fair comparison.
- **MPS:** only the three CNNs on the GPU, because OpenCV interpolation has no GPU version.

> **A technical problem on CPU, and the fix:** PyTorch 2.15 for macOS arm64 has no oneDNN and turns
> convolutions into "im2col" (unfolding every 9×9 neighbourhood into a big matrix). For SRResNet's last
> 9×9 convolution at 480×320, that creates a ~3.2 GB buffer that overloads an 8 GB machine (35–110 s per
> image). **Fix:** on CPU, that layer and SRCNN are computed in **spatial tiles**, each with a "halo" of
> real context around it. This is mathematically identical (maximum deviation about 4×10⁻⁶).

---

## 13. Sanity checks, validity and reproducibility

**Sanity checks** are automatic tests that the results fall in the ranges known from the literature.
If even one fails, `run_all.py` stops with an error code. **All seven passed**
([results/sanity_checks.md](results/sanity_checks.md)):

| Check | Value | Expected | What it proves |
|---|---:|---|---|
| Bicubic Y-PSNR ≈ 26.0 dB | 26.05 | 25.7 – 26.3 | the LR inputs and measurement protocol match the papers |
| Bicubic SSIM ≈ 0.67 | 0.6714 | 0.65 – 0.69 | SSIM is computed as in the literature (Y, 4 px crop) |
| SRResNet Y-PSNR ≈ 27.5 dB | 27.56 | 27.2 – 27.8 | SRResNet's weights and preprocessing are correct |
| SRGAN Y-PSNR ≈ 25–26 dB | 26.21 | 25.0 – 26.5 | SRGAN's weights are correct |
| SRGAN NIQE ≥ 1.0 below SRResNet | −2.19 | ≤ −1.0 | the GAN loss makes the result clearly more natural |
| SRCNN ≥ +0.4 dB over bicubic | +0.80 | ≥ +0.4 dB | our SRCNN training worked |
| PSNR: nearest < bilinear < bicubic | 25.04 / 25.54 / 26.05 | increasing | interpolation behaves as expected |

### 13.1 Other validity checks
- **Reproducing the reference repository** (Lornatang SRGAN-PyTorch README, BSD100 ×4):
  - SRResNet **27.56 dB (reference 27.56)**.
  - SRGAN **26.21 dB (reference 26.22)**.
  - Our SSIMs are 0.0025 and 0.0010 lower (0.7342 vs 0.7367, 0.6857 vs 0.6867). We didn't
    investigate the cause.
- **PSNR cross-check:** pyiqa agrees with our independent float64 implementation within 4.33×10⁻⁴ dB.
- **Data checks:** every HR is exactly 4× its LR, and the origin of the provided LR images was
  verified (bit-identical to PIL).
- **Strict weight loading** (`strict=True`) guarantees every weight lands in the right place.
- **Appendix checks:** for the provided LR, the checks are informational only. Bicubic (25.65 dB) and
  SRResNet (26.34 dB) fall outside the main-protocol ranges, as expected.

### 13.2 Reproducibility
- All seeds are fixed (Python, NumPy, PyTorch; seed 0), and the patch bank is deterministic.
- Library versions are pinned ([requirements.txt](requirements.txt); full freeze in [requirements-lock.txt](requirements-lock.txt)).
- MPS convolution kernels are **not bit-deterministic**, so retraining SRCNN can move its numbers
  slightly. Everything else (interpolation, pretrained networks, metrics) is deterministic.

---

## 14. Limitations and future work

| Limitation | How we would improve it |
|---|---|
| Only one test set, with 100 images | also test on Set5, Set14, Urban100, Manga109 |
| Only one SRCNN training run; seed-to-seed variance not measured (MPS isn't bit-deterministic) | 3–5 runs with different seeds, reporting mean ± deviation |
| No human perceptual study | test with human raters (Mean Opinion Score), since NIQE, PIQE and BRISQUE are only proxies and, as we saw, can disagree |
| No-reference metrics can be fooled by artefacts | add a reference-based perceptual metric such as **LPIPS**, which correlates better with human judgement |
| SRResNet/SRGAN were trained by others, on other data (ImageNet), with a different budget from SRCNN | train SRResNet on DIV2K with the same budget, so the gap comes only from architecture |
| Renamed weights: can't verify they're identical to the old ones | compare with published hashes if they become available again |
| Synthetic degradation (bicubic only, no noise/JPEG) | test with realistic degradations: blur, noise, compression (as in Real-ESRGAN) |
| Only the ×4 factor | repeat for ×2 and ×8 |

---

## 15. Code walkthrough, file by file

This section is for questions like "show me where you do X". Open each file in VS Code while reading.

### 15.1 The big picture
```
run_all.py
  ├─ prepare  → data.py           download, extract, mod-crop, make LR, patch bank, weights
  ├─ train    → train_srcnn.py    trains models/srcnn.py on the patch bank
  ├─ infer    → infer.py          runs the 6 methods on BSD100 (uses models/*.py)
  ├─ evaluate → evaluate.py       pyiqa metrics, tables, sanity checks
  └─ figures  → figures.py, presentation.py
utils.py      shared by everything: paths, constants, seeding, device, image I/O, YCbCr, reference PSNR
sr_image.py   the same six methods on any photo you give it (demo)
```

### 15.2 [run_all.py](run_all.py): one command for everything
- **Arguments:** reads command-line options with `argparse`: `--stages`, `--reuse-srcnn`, `--epochs`,
  `--lr`, `--batch-size`, `--patches-per-image`, `--workers`, `--no-strict`.
- **Stages:** runs the five stages in order and prints elapsed time at each one.
- **Skipping DIV2K:** DIV2K (~4 GB) is downloaded only if training will actually happen.
- **Stopping on failure:** if `evaluate.run_evaluation()` returns `False` (a sanity check failed), it
  **stops with exit code 1** unless `--no-strict` is given.
- **Imports:** each module is imported only inside its stage, so you can run e.g. only `figures`
  without loading training code.

### 15.3 [utils.py](utils.py): shared helpers
| Line | What | Why it matters |
|---|---|---|
| [34](utils.py#L34) | `PROTOCOLS` | the two evaluation protocols: `main` (our MATLAB LR) and `provided` (the archive's LR); same HR, different input, different output folder |
| [42-44](utils.py#L42-L44) | `SCALE = 4`, `SEED = 0`, `CROP_BORDER = 4` | the three key constants |
| [58](utils.py#L58) | `seed_everything` | fixes the random seeds of Python, NumPy and PyTorch → reproducible |
| [65](utils.py#L65) | `get_device` | picks CUDA > MPS (Apple GPU) > CPU; can be forced with the `SR_DEVICE` environment variable |
| [76](utils.py#L76) | `sync` | waits until the GPU has really finished. GPU calls are **asynchronous**, so without it timings would be wrong |
| [94](utils.py#L94) | `read_rgb` / `write_rgb` | OpenCV reads images as **BGR**; these convert to/from RGB so the rest of the code always uses RGB |
| [109](utils.py#L109) | `modcrop` | drops the last rows/columns so height and width are multiples of 4 |
| [115](utils.py#L115) | `to_uint8` | **clip to [0, 255] and round**: used by every method, so they're all treated the same |
| [125-141](utils.py#L125-L141) | `rgb_to_ycbcr`, `ycbcr_to_rgb` | BT.601 conversion exactly like MATLAB (a 3×3 matrix multiply plus an offset; the inverse uses the inverted matrix) |
| [149](utils.py#L149) | `psnr_y_reference` | our own independent PSNR in float64, used to cross-check pyiqa |

### 15.4 [data.py](data.py): getting and preparing data
| Line | Function | What it does |
|---|---|---|
| [36](data.py#L36) | `URLS` | download addresses of DIV2K and BSD100 |
| [44-51](data.py#L44-L51) | `SRGAN_COMMIT`, `PRETRAINED_SHA256` | the pinned repository version and the expected fingerprints of the weight files |
| [67](data.py#L67) | `download` | downloads to a `.part` file and renames it only when complete, so an interrupted download never looks finished. Skips files already present with the right size |
| [94](data.py#L94) | `_safe_member` | **security:** refuses archive entries with absolute paths or `..` so a malicious archive can't write outside the data folder ("path traversal") |
| [139](data.py#L139) | `matlab_imresize` | the MATLAB-compatible antialiased bicubic resize (pyiqa port), then rounding to `uint8` |
| [156](data.py#L156) | `prepare_bsd100` | for each of the 100 images: mod-crop HR to 480×320, assert HR = 4× LR, write our MATLAB LR, and **compare the provided LR with ours and with PIL bicubic of the uncropped HR**. The result is [results/data_checks.json](results/data_checks.json) |
| [215](data.py#L215) | `_lr_bicubic_y` | builds one training pair: HR → MATLAB ↓4 → `uint8` → cv2 bicubic ↑4 → Y. Returns (input Y, target Y) in [0, 1] |
| [227](data.py#L227) | `_patches_from_image` | picks 400 random 33×33 positions with a seeded random generator (`default_rng([seed, idx])`, so each image gets its own reproducible random stream) |
| [241](data.py#L241) | `build_srcnn_cache` | builds the 320,000-patch bank **in parallel** (`ProcessPoolExecutor`) and writes it into a **memory-mapped** `.npy` file (`open_memmap`), so it never has to fit in RAM at once. A `train_meta.json` records the settings; if they match, the bank is reused |
| [279-288](data.py#L279-L288) | `load_srcnn_bank`, `load_srcnn_val` | load the patches as tensors of shape (N, 1, 33, 33), and the 10 validation images |
| [301](data.py#L301) | `fetch_srgan_repo_and_weights` | `git clone` + `checkout` of the pinned commit, downloads the weights (through the repo's script, or directly if `wget` is missing), and **verifies SHA-256** |
| [336](data.py#L336) | `prepare_all` | runs all of the above; `with_div2k=False` skips the big DIV2K download |

### 15.5 [models/srcnn.py](models/srcnn.py): SRCNN
```python
self.conv1 = nn.Conv2d(1, n1, f1, padding=f1 // 2)   # 1 → 64, 9×9
self.conv2 = nn.Conv2d(n1, n2, f2, padding=f2 // 2)  # 64 → 32, 5×5
self.conv3 = nn.Conv2d(n2, 1, f3, padding=f3 // 2)   # 32 → 1, 5×5

def forward(self, x):
    x = self.relu(self.conv1(x))
    x = self.relu(self.conv2(x))
    return self.conv3(x)          # no ReLU on the last layer: it outputs pixel values
```
- **Padding** `f // 2` is "same" padding: 9×9 gets 4 pixels of zeros on each side, so the size doesn't change.
- **Initialisation** ([lines 20-24](models/srcnn.py#L20-L24)): He (`kaiming_normal_`) for the ReLU
  layers, a tiny Gaussian (std 10⁻³) for the last one, zero biases.
- **`srcnn_forward_tiled`** ([line 36](models/srcnn.py#L36)) processes a large image in tiles. Each
  tile is cut out **with 8 extra pixels (the halo) on every side**, processed, and then only the centre
  is kept. Because every output pixel depends only on the 17×17 area around it, the result is
  **identical** to processing the whole image. Zero padding then only happens at the real image
  borders, exactly as in a full pass.

### 15.6 [models/srresnet.py](models/srresnet.py): SRResNet and SRGAN
| Line | Class / function | What it is |
|---|---|---|
| [18](models/srresnet.py#L18) | `_ResidualConvBlock` | conv 3×3 → BN → PReLU → conv 3×3 → BN, then `x + rcb(x)` (the skip connection) |
| [33](models/srresnet.py#L33) | `_UpsampleBlock` | conv 3×3 (64 → 64·2² = 256 channels) → `PixelShuffle(2)` → PReLU: doubles width and height |
| [46](models/srresnet.py#L46) | `SRResNet` | conv 9×9 + PReLU → 16 residual blocks → conv 3×3 + BN → **+ long skip** → 2 upsample blocks (`log2(4) = 2`) → conv 9×9 → `clamp(0, 1)` |
| [64](models/srresnet.py#L64) | `TiledConv2d` | the CPU memory fix: runs a convolution in 80×80 tiles with a halo (kernel_size // 2 = 4 px for 9×9). Same maths, much less memory |
| [92](models/srresnet.py#L92) | `load_srresnet` | loads the checkpoint, strips the `_orig_mod.` prefix (left by `torch.compile`), loads with **`strict=True`**, wraps the last conv in `TiledConv2d` on CPU only, then `model.eval()` |

> `model.eval()` matters here: BatchNorm behaves differently in training (it uses the current batch's
> statistics) and in evaluation (it uses the running statistics saved during training). Forgetting
> `eval()` would give wrong results.

### 15.7 [train_srcnn.py](train_srcnn.py): training SRCNN
| Line | What |
|---|---|
| [30](train_srcnn.py#L30) | `TrainConfig`: all hyper-parameters in one dataclass (epochs 28, batch 128, lr 1e-3, last-layer ratio 0.1, min lr ratio 0.01, seed 0). `main()` turns every field into a command-line flag automatically |
| [42](train_srcnn.py#L42) | `y_psnr`: PSNR on Y in [0, 1] scale (MAX = 1), 4 px crop, the same protocol as the test |
| [50](train_srcnn.py#L50) | `validate`: runs SRCNN on the 10 full validation images (tiled), clamps to [0, 1], averages the PSNR. `model.eval()` before and `model.train()` after |
| [73-74](train_srcnn.py#L73-L74) | on GPU, the whole float16 patch bank is moved to the GPU once, avoiding a CPU→GPU copy per batch |
| [76](train_srcnn.py#L76) | `channels_last`: a different memory layout, same maths, ~28 % faster convolutions on Apple MPS |
| [77-80](train_srcnn.py#L77-L80) | **Adam with two parameter groups:** conv1+conv2 at lr, conv3 at lr × 0.1 |
| [81-82](train_srcnn.py#L81-L82) | **cosine schedule:** multiplier `0.01 + 0.99 · 0.5 · (1 + cos(π · it / total))`. It starts at 1.0 and ends at 0.01 |
| [96-115](train_srcnn.py#L96-L115) | **the training loop:** shuffle the indices each epoch (seeded generator) → take a batch → `float()` → forward → MSE → `zero_grad` → `backward` → `step` → `sched.step()` |
| [109-115](train_srcnn.py#L109-L115) | the loss is averaged over 100-iteration windows, so the GPU is synchronised only once per window (faster) |
| [124-128](train_srcnn.py#L124-L128) | **keeps the best checkpoint:** if validation PSNR improved, save `srcnn_best.pth` |
| [132-136](train_srcnn.py#L132-L136) | writes the per-epoch and per-iteration logs as CSV (used for the training-curve figure) |
| [137](train_srcnn.py#L137) | also saves the final model as `srcnn_last.pth`, and a JSON summary |

### 15.8 [infer.py](infer.py): running the six methods
- **[`upscale_interp`](infer.py#L34):** `cv2.resize` to (4w, 4h) with the chosen interpolation.
- **[`SRCNNMethod.__call__`](infer.py#L52):** the full SRCNN pipeline at test time (simplified;
  the real lines also handle tensors and the device):
  ```python
  ycc = rgb_to_ycbcr(upscale_interp(lr, "bicubic"))     # bicubic ×4, to YCbCr
  y = ycc[..., 0] / 255.0                               # Y in [0, 1]
  ycc[..., 0] = srcnn(y) * 255.0                        # replace Y with SRCNN's output
  return to_uint8(ycbcr_to_rgb(ycc))                    # Cb, Cr stay from bicubic → RGB → round
  ```
- **[`SRResNetMethod.__call__`](infer.py#L68):** `uint8` HxWx3 → float [0, 1] → NCHW tensor
  (`permute(2, 0, 1)[None]`) → network → back to HxWx3 → ×255 → **round**. The same class serves both
  SRResNet and SRGAN; only the weight file differs.
- **[`build_method`](infer.py#L74):** returns the right function for a method name, plus the device it runs on.
- **[`timed_run`](infer.py#L82):** 3 untimed warm-up runs per warm-up image, then for each image
  `sync → start clock → run → sync → stop clock`.
- **[`run_inference`](infer.py#L97):** for both protocols and all six methods:
  - runs, asserts the output is exactly 4× the input and `uint8`, and saves the PNGs;
  - for the main protocol, also re-runs each CNN **on CPU**, for a same-device comparison, and records
    the maximum GPU-vs-CPU output difference (1 grey level).

### 15.9 [evaluate.py](evaluate.py): metrics, tables, checks
| Line | What |
|---|---|
| [40](evaluate.py#L40) | `build_metrics`: creates the five pyiqa metrics. Note `test_y_channel=True, crop_border=4, color_space="ycbcr"` for PSNR/SSIM |
| [64](evaluate.py#L64) | `evaluate_protocol`: for each method and image, loads SR and HR, asserts same size, computes all five metrics |
| [77](evaluate.py#L77), [85-86](evaluate.py#L85-L86) | cross-checks every pyiqa PSNR against `psnr_y_reference`; **raises an error if they differ by more than 0.01 dB** |
| [81](evaluate.py#L81) | adds the HR "reference" row (no-reference metrics of the original photos) |
| [91](evaluate.py#L91) | `add_runtime`: merges the timing CSV into the metrics table |
| [101](evaluate.py#L101) | `summarise`: mean and sample standard deviation (`ddof=1`) per method and metric |
| [121](evaluate.py#L121) | `markdown_table`: writes `summary_table.md` and bolds the best method in each column (higher or lower is better, depending on the metric) |
| [152](evaluate.py#L152) | `sanity_checks`: the seven checks from §13 |
| [173](evaluate.py#L173) | `run_evaluation`: runs everything for both protocols and returns `True` only if all **main-protocol** checks pass |

### 15.10 [figures.py](figures.py) and [presentation.py](presentation.py): the figures
Every number in the figures is read from the CSVs; nothing is typed in by hand.
- **figures.py:**
  - [`grid_figure`](figures.py#L61) and [`comparison_grid`](figures.py#L91): the zoomed comparison grids.
  - [`perception_distortion`](figures.py#L111): the PSNR vs NIQE scatter plot.
  - [`training_curves`](figures.py#L143): the SRCNN training curves.
  - [`runtime_chart`](figures.py#L177): the runtime chart.
  - Colour shows the method family: blue = interpolation, orange = CNN with MSE, green = GAN.
- **presentation.py:** slide-ready versions with large type:
  - [`interpolation_explainer`](presentation.py#L259): draws the kernels and runs the real
    `cv2.resize` on a 12-pixel edge;
  - [`fidelity_gain`](presentation.py#L102), [`no_reference`](presentation.py#L131),
    [`srgan_vs_srresnet`](presentation.py#L158), [`srcnn_gain_hist`](presentation.py#L179),
    [`protocol_sensitivity`](presentation.py#L199), [`results_table`](presentation.py#L218);
  - before/after strips and zoom strips.

### 15.11 [sr_image.py](sr_image.py): your own photo
- **Two modes:**
  - **`simulate`** (default): the photo is treated as the original. It's mod-cropped, shrunk 4× with
    MATLAB bicubic, restored by all six methods and scored against the original (all five metrics).
  - **`upscale`:** the photo *is* the small input. It's enlarged 4×; there's no original, so only the
    no-reference metrics are computed.
- **Size limit:** large photos are first resized (960 px longest side in simulate mode).
- **[`auto_box`](sr_image.py#L30):** chooses the zoom region automatically as **the most detailed area**:
  1. compute the edge strength with **Sobel** filters (gradient magnitude `√(gx² + gy²)` on Y);
  2. build an **integral image** (summed-area table: `cumsum` along both axes);
  3. the sum inside any square is then just 4 lookups (`ii[y+s, x+s] − ii[y, x+s] − ii[y+s, x] + ii[y, x]`),
     so every candidate square is scored in O(1).

  These are two classic image-processing tools, good to mention if asked.
- **Outputs:** all six PNGs, `metrics.csv`, `comparison.png` and `before_after.png` in `results/custom/<name>/`.

---

## 16. How to run it and how to demo it

```bash
python run_all.py                                  # everything (needs DIV2K, ~47 min on the M2)
python run_all.py --stages infer evaluate figures  # no retraining (uses checkpoints/srcnn_best.pth)
python run_all.py --reuse-srcnn                    # everything, but skip training if a checkpoint exists
SR_DEVICE=cpu python run_all.py                    # force a device (default: CUDA > MPS > CPU)
python sr_image.py photo.jpg                       # demo on your own photo
python sr_image.py small.png --mode upscale        # enlarge an already-small image
```

- **Tested on:** macOS 26.6, Apple M2 (8 GB, 10-core GPU via PyTorch MPS), Python 3.12.15, torch 2.15.0, pyiqa 0.1.16.
- **Reported run:** **47.3 min** total (with downloads and patch bank already present): 43.4 min training,
  1.8 min inference, 2.0 min evaluation, under 1 min figures. Building the patch bank the first time adds ~6 min.
- **Downloads and disk:** ~4 GB of downloads; ~12 GB of disk.
- **On a new machine:** [SETUP.md](SETUP.md) explains everything. The trained SRCNN is committed, so
  `python data.py --no-div2k` (~40 MB) is enough to run inference, evaluation, figures and the demo.

**Demo without running anything:** ready-made results are already in the repo:
- [results/custom/0829/comparison.png](results/custom/0829/comparison.png): butterfly, DIV2K 0829, never
  used for training or validation. It was shrunk to 240×159 and rebuilt to 960×636.
- [results/custom/0826/comparison.png](results/custom/0826/comparison.png): the gate demo.

| Photo 0829 | Nearest | Bilinear | Bicubic | SRCNN | SRResNet | SRGAN | Original |
|---|---:|---:|---:|---:|---:|---:|---:|
| PSNR (dB) ↑ | 26.92 | 27.95 | 28.73 | 30.29 | **31.25** | 29.73 | — |
| NIQE ↓ | 6.05 | 4.90 | 5.08 | 4.59 | 4.34 | **2.78** | 3.07 |

The same pattern as on BSD100: SRResNet is the most faithful, and SRGAN looks the most natural (its
NIQE is even below the original's).

---

## 17. Questions the professor may ask, with answers

Short answers to use as a base. Don't memorise them word for word; understand the reasoning.

### The problem and the data
**1. What is super-resolution, and why is it hard?**
It's rebuilding a high-resolution image from a low-resolution one. It's **ill-posed**: shrinking
loses detail, many HR images give the same LR, and at ×4 we have to guess 15 of every 16 pixels. So
every method must bring prior knowledge about natural images.

**2. Why DIV2K for training and BSD100 for testing?**
So we never test on images the model has seen, which would inflate the results. DIV2K has
high-quality photos, ideal for training; BSD100 is a standard test set, so our numbers can be compared
with the literature.

**3. Why crop the images to 480×320?**
481×321 isn't divisible by 4. For ×4, HR must be exactly 4× LR, otherwise output and original don't
line up. This is "mod-crop", as in MATLAB.

**4. How did you create the LR images, and why not with OpenCV or PIL?**
With antialiased bicubic ×1/4, compatible with MATLAB `imresize` (the pyiqa port), rounded to `uint8`.
That's the papers' protocol. OpenCV and PIL use different kernels and border handling, so the numbers
wouldn't be comparable.

**5. What did you find about BSD100's ready-made LR images?**
They were made with PIL from the *uncropped* 481×321 HR (bit-for-bit identical), so they're up to ~1
pixel misaligned with the 480×320 HR. That costs up to 1.23 dB (SRResNet). We used our own LR in the
main table and reported the provided ones as an appendix.

### The methods
**6. What's the fundamental difference between interpolation and a neural network?**
Interpolation uses fixed weights, the same for every image, and adds no information. A network learns
from thousands of examples what natural-image details look like, and restores them in a way adapted
to the content.

**7. What does each of SRCNN's three layers do?**
The first (64 filters of 9×9) extracts patch features; the second (32 filters of 5×5) maps them
non-linearly to features of sharp patches; the third (one 5×5 filter) reconstructs the brightness.
ReLU after the first two gives the non-linearity.

**8. Why does SRCNN take the bicubic image as input instead of the LR directly?**
That's the original paper's design: the network only learns to sharpen an already-enlarged image. The
price is that it works at high resolution and is slow for its size. Later networks like SRResNet
upscale at the end, with pixel shuffle.

**9. Why does SRCNN work only on the Y channel?**
The eye is far more sensitive to brightness detail than colour detail, so the main gain comes from Y.
The paper's main experiments do the same, and it keeps the network small. Colour (Cb, Cr) comes from bicubic.

**10. What's a residual block, and why does it help?**
The block learns only a correction F(x) and adds it to its input: x + F(x). The skip connection lets
gradients flow easily through many layers, and an unneeded block can simply learn F ≈ 0. This makes
deep networks trainable.

**11. What's pixel shuffle?**
Learned upscaling: a convolution produces 4× more channels, and pixel shuffle rearranges them into
2×2 pixel blocks, doubling width and height. Two steps give ×4. This way most of the computation
happens at low resolution.

**12. What's a GAN, and how does SRGAN differ from SRResNet?**
A GAN has a generator that creates images and a discriminator that tries to tell them from real
photos; they train against each other. SRGAN has the same generator as SRResNet but is trained with a
VGG19 content loss + adversarial loss (plus MSE), not MSE alone. At test time only the generator runs.

**13. Why didn't you train SRResNet/SRGAN yourselves?**
Training a GAN is long and unstable, and doesn't fit a laptop budget. We used public weights, verified
them with SHA-256, and showed they reproduce the repository's numbers (27.56 dB). The main idea, the
effect of the loss, doesn't require training them ourselves, because both models come from the same source.

**14. Why not ESRGAN, SwinIR or diffusion models?**
SwinIR/EDSR would raise the best number without changing the conclusion. ESRGAN has a different
generator, so the effect of the loss wouldn't be isolated. Diffusion needs many passes per image, too
slow for a laptop. Our rule: one method per idea.

### Training
**15. How did you choose the learning rate?**
With a pilot experiment on three values (3×10⁻³, 1×10⁻³, 3×10⁻⁴), 3,000 iterations each. 1×10⁻³ gave the
best validation PSNR (29.672 dB), so it was chosen.

**16. Why does the last layer have a 10× smaller learning rate?**
It follows the original paper: the last layer directly produces the pixels, and small steps there make
training more stable.

**17. Why choose the checkpoint by validation and not by test?**
Choosing by test lets test information "leak" into the model, and the reported result becomes
optimistic. Validation (DIV2K 0801–0810) is separate from both training and test, so BSD100 remains an
honest evaluation.

**18. What's overfitting, and did it happen?**
It's when the model memorises training data and performs badly on new data. We check with validation
PSNR: it rose and settled around 30.12 dB without dropping at the end, so there's no sign of
overfitting. The model is small (57,281 parameters) compared with 320,000 patches.

**19. Why did validation PSNR fluctuate in the first epochs?**
The learning rate was still high, and big steps move the model a lot (e.g. 29.16 dB at epoch 6). With
cosine decay the steps shrink and the curve settles from epoch 21.

### Metrics and results
**20. Why measure PSNR only on Y, and why crop 4 pixels?**
Y, because the eye is most sensitive to brightness, it's the papers' convention, and SRCNN only
processes Y. 4 pixels (the scale factor), because methods handle borders differently and that has
nothing to do with quality.

**21. What's the difference between PSNR and SSIM?**
PSNR measures the mean squared pixel error on a log scale; every pixel counts equally. SSIM compares
local brightness, contrast and structure in small windows, so it's closer to how we perceive edges.

**22. Why does SRGAN have lower PSNR but look better?**
MSE rewards the blurry average of all possible answers. SRGAN picks a believable sharp texture; even
if it looks real, it's not in exactly the right place, and PSNR punishes every pixel difference. That's
the perception–distortion trade-off (Blau & Michaeli, 2018).

**23. Why don't the no-reference metrics agree? Why does PIQE like nearest neighbour?**
Each measures different statistics. PIQE and BRISQUE read the hard block edges as sharpness, so they put
nearest second. A good no-reference score means "statistically looks natural", not "is correct".

**24. Can we trust a metric that says SRGAN is better than the original?**
Not as a quality judgement. PIQE rates SRGAN better than the real photo on 95/100 images, which is
absurd, since the original *is* the truth. It shows the metric's limits; that's why we combined
different metrics and looked at the images.

**25. What does "± 3.26" in the table mean?**
The standard deviation of PSNR over the 100 images: how much the images differ in difficulty (bicubic
goes from 19.4 dB on the hardest to 35.1 dB on the easiest), not the uncertainty of the mean. That's
why we also give paired comparisons ("wins on 100/100"), which are much more convincing.

**26. Which method would you recommend?**
It depends on the goal. For text, medical images or legal evidence: a faithful method like SRResNet,
because it doesn't invent details. For photos where appearance matters: SRGAN. For extreme speed or no
GPU: bicubic.

### Speed, implementation, validity
**27. Why is SRCNN only ~2× faster than SRResNet with 27× fewer parameters?**
SRCNN applies every layer at 480×320, while SRResNet does most of its work at 120×80 (16× fewer
positions). Time depends on the number of operations, not just parameters: ~8.8 vs ~21 billion multiply-adds.

**28. Why do SRResNet and SRGAN have exactly the same time?**
They're the same network with different weights; the discriminator and VGG19 are only used during training.

**29. How do you know your implementation is correct?**
Seven automatic sanity checks (all pass); reproducing the reference repository's numbers (27.56 dB;
26.21 vs 26.22 dB); an independent PSNR that agrees within 4.33×10⁻⁴ dB; and strict weight loading.

**30. Are the results reproducible?**
Yes: one command (`python run_all.py`) recreates everything, seeds are fixed and library versions are
pinned. The only source of variation is the MPS GPU, which isn't bit-deterministic, so retraining SRCNN
can change it slightly.

**31. What would you do with more time?**
Test on more datasets (Set5, Set14, Urban100), train SRCNN with several seeds, train SRResNet ourselves
on DIV2K, add LPIPS and a human study, and test with realistic degradations (noise, JPEG).

**32. How does the project work on a new photo?**
`sr_image.py` treats the photo as the original, shrinks it 4×, rebuilds it with all six methods and
scores the results. On the butterfly photo (DIV2K 0829) the same pattern repeated: SRResNet most
faithful (31.25 dB), SRGAN most natural (NIQE 2.78).

### Code questions
**33. Show me where SRCNN is defined / trained / used.**
Defined: [models/srcnn.py:12](models/srcnn.py#L12). Trained: `train()` in
[train_srcnn.py:61](train_srcnn.py#L61). Used at test time: `SRCNNMethod` in [infer.py:39](infer.py#L39).

**34. What do `model.eval()` and `torch.no_grad()` do?**
`eval()` switches layers like BatchNorm to inference behaviour (use the saved running statistics
instead of the current batch's). That matters for SRResNet. `no_grad()` stops PyTorch from recording
operations for backpropagation, which saves memory and time when we only predict.

**35. Why call `sync()` before stopping the timer?**
GPU work is asynchronous: Python gets control back before the GPU has finished. Without synchronising,
we would measure only the time to *queue* the work, not to do it.

**36. Why round instead of truncate when converting to `uint8`?**
Truncation (`astype(uint8)`) always rounds down, so it makes the image systematically darker by about
half a grey level on average and slightly lowers PSNR. Rounding is unbiased, and we apply the same
`to_uint8` to every method so the comparison is fair.

**37. What is the tiling with a "halo", and why is it exact?**
We cut the image into tiles but give each tile extra border pixels equal to the network's (or layer's)
receptive-field radius: 8 px for SRCNN, 4 px for a 9×9 conv. Every kept output pixel then sees exactly
the same input as in a full-image pass, so the result is identical; only memory use drops.

**38. Why is the patch bank stored as float16 in a memory-mapped file?**
320,000 × 33 × 33 values × 2 (input and target) is large. float16 halves the size (to ~1.5 GB), and a
memory map lets the program write it piece by piece without holding it all in RAM. Training converts
each batch to float32 (`.float()`).

**39. What does `strict=True` do when loading weights?**
It raises an error if any weight name in the file doesn't match the model, or is missing. The upstream
loader silently skips mismatches, which could leave part of the network with random weights and nobody
would notice.

**40. Why the SHA-256 check on the weights?**
SHA-256 is a fingerprint of the file. If the file is corrupted, incomplete or a different version, the
hash changes and the code stops. That guarantees everyone uses exactly the same weights.

**41. How does `sr_image.py` find the "most detailed" region to zoom in on?**
It computes the gradient magnitude with Sobel filters, builds an integral image, and scores every
candidate square in constant time with 4 lookups. The square with the highest total edge strength wins.

**42. Why is there a separate `provided` protocol in the code?**
To show how much the ~1 px misalignment of the archive's LR images matters. It's the same HR, a
different LR input, and its results go to `results/appendix_provided_lr/`.

---

## 18. Glossary (English, Albanian)

| English | Albanian | Meaning |
|---|---|---|
| Adam | Adam | optimizer that adapts the step size for each weight using recent gradient averages |
| Adversarial loss | humbje kundërshtare | part of a GAN loss that rewards the generator for fooling the discriminator |
| Anti-aliasing | anti-aliasing | slight blur before downscaling so fine detail doesn't create false patterns |
| Batch | grup (batch) | examples processed together in one training step (SRCNN: 128 patches) |
| Batch normalisation | normalizimi i grupit | normalises values inside the network for stable training |
| Bicubic | bikubik | interpolation with a weighted average of 4×4 pixels using a cubic curve |
| Bilinear | bilinear | interpolation with a linear weighted average of 2×2 pixels |
| Checkpoint | checkpoint | saved copy of the model's weights at one moment of training |
| CNN | rrjet neural konvolucional | neural network built mainly from convolution layers |
| Convolution | konvolucion | a filter sliding over the image, summing pixels × weights at each position |
| Discriminator | diskriminues | the GAN network that tries to tell real images from generated ones |
| Epoch | epokë | one training cycle; for SRCNN, 2,500 iterations |
| Fidelity | besnikëria | closeness to the original, pixel by pixel |
| Filter / kernel | filtër / kernel | small table of weights that slides over the image |
| GAN | GAN (rrjet gjenerues kundërshtar) | generator + discriminator trained against each other |
| Generator | gjenerator | the GAN network that creates images (in SRGAN: the SRResNet network) |
| Gradient / backpropagation | gradient / përhapja prapa | how the loss changes with each weight / the method that computes it |
| Ground truth (HR) | e vërteta bazë | the original high-resolution image the result is compared to |
| Ill-posed problem | problem i keqshtruar | a problem without a unique solution, because the data are not enough |
| Inference | inferencë | using a trained model to produce results |
| Interpolation | interpolim | computing new pixels as fixed weighted averages of neighbours |
| Iteration | iteracion | one training step: one batch, one loss, one weight update |
| Learning rate | shkalla e të mësuarit | size of the weight-update step |
| Loss | humbje | a number measuring how far the output is from the target |
| LR | rezolucion i ulët | low-resolution image; the methods' input (here 120×80) |
| Misalignment | zhvendosje | geometric mismatch between output and original (~1 px with the provided LR) |
| Mod-crop | prerje në shumëfish të 4 | cropping to a size divisible by the scale factor (481×321 → 480×320) |
| MSE | gabimi mesatar katror | mean of squared per-pixel differences |
| Naturalness | natyrshmëria | how much the result looks like a real photo |
| Nearest neighbour | fqinji më i afërt | interpolation that copies the closest pixel; gives blocks |
| No-reference metric | metrikë pa referencë | judges the image alone (NIQE, PIQE, BRISQUE) |
| Full-reference metric | metrikë me referencë të plotë | needs the original (PSNR, SSIM) |
| Overfitting | mbi-përshtatje | memorising training data and doing badly on new data |
| Overshoot | tejkalim | values beyond the edge levels next to edges with bicubic ("halo") |
| Parameter / weight | parametër / peshë | an internal number of the network learned during training |
| Patch | copëz | small square piece of an image used for training (SRCNN: 33×33) |
| Perception–distortion trade-off | kompromisi perceptim–shtrembërim | fidelity and naturalness can't both be maximised (Blau & Michaeli, 2018) |
| Pixel shuffle | pixel shuffle | rearranging channels into pixels (4 channels → one 2×2 block); learned upscaling |
| Pretrained | i paratrajnuar | model with weights trained earlier by someone else |
| Receptive field | fusha receptive | the input area that one output pixel depends on (SRCNN: 17×17) |
| Residual block | bllok rezidual | layers that learn a correction F(x) and add it to the input: x + F(x) |
| Sanity checks | kontrolle të arsyeshmërisë | automatic tests that results fall in the expected ranges |
| Seed | fara (seed) | number that fixes the random generator so an experiment repeats exactly |
| Skip connection | lidhje kapërcyese | path that carries a block's input straight to its output, added to the result |
| Standard deviation | devijimi standard | spread of values around the mean; here, how much the images differ |
| Super-resolution | super-rezolucion | rebuilding a higher-resolution image from a low-resolution one |
| Validation | validim | measuring the model during training on unseen data, to choose the checkpoint |
| VGG19 | VGG19 | ImageNet classification network whose features are used in the perceptual loss |
| Y channel (YCbCr) | kanali Y | Y = brightness; Cb, Cr = colour; BT.601 standard as in MATLAB |

---

## 19. Checklist for the day

**The evening before**
- [ ] Read §1 aloud once, including the 60-second summary.
- [ ] Read §11 (results) and §17 (questions), at least questions 1–32.
- [ ] Open these figures once so you know what's in them:
  - [figures/psnr_vs_niqe.png](figures/psnr_vs_niqe.png)
  - [figures/comparison_1_21077.png](figures/comparison_1_21077.png)
  - [figures/presentation/zoom_strip_21077.png](figures/presentation/zoom_strip_21077.png)
  - [figures/srcnn_training_curves.png](figures/srcnn_training_curves.png)
  - [results/custom/0829/comparison.png](results/custom/0829/comparison.png)
- [ ] If you want a **live** demo on this laptop, set it up **tonight**, not tomorrow. Follow
      [SETUP.md](SETUP.md) §3–4 (Python 3.12, `pip install -r requirements.txt`,
      `python data.py --no-div2k`), then test `python sr_image.py <some photo>` once.
      If it doesn't work, show the ready-made results in `results/custom/` instead.

**In the morning**
- [ ] Re-read the "10 numbers" box and the 60-second summary.
- [ ] Have the project open in VS Code so you can jump to the code (§15 has the line links).

**The three things to say if you can say only three**
1. Learned methods beat interpolation on **every** image: SRCNN, which we trained, by +0.80 dB;
   SRResNet by +1.51 dB.
2. **Same network, different loss:** SRResNet is more faithful, SRGAN looks more natural but invents
   detail. This is the perception–distortion trade-off.
3. **Measure carefully:** metrics can be fooled (PIQE prefers blocky nearest neighbour), and a ~1 px
   protocol detail changes results by up to 1.23 dB. That's why we built 7 automatic sanity checks.

Good luck!
