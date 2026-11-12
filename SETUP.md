# Setting up this project on another computer

This guide is for a fresh `git clone` or `git pull` on a new machine. The code, results, figures
and the trained SRCNN are in git. The datasets and the pretrained SRResNet/SRGAN weights are
**not**, because they are too large or not ours to redistribute. One command downloads them
again; this page explains what it fetches, from where, and what to do if a download fails.

## 1. What is (and isn't) in the repository

| In git | Not in git, re-created by `python run_all.py --stages prepare` |
|---|---|
| All code (`run_all.py`, `data.py`, `models/`, …) | `data/`: BSD100 and DIV2K, about 8.6 GB with DIV2K, 60 MB without |
| `checkpoints/srcnn_best.pth`: our trained SRCNN (230 KB) | `third_party/SRGAN-PyTorch/`: pinned clone and pretrained SRResNet/SRGAN weights (16 MB) |
| `results/`: metrics, tables, findings, all 1,200 SR images | `.venv/`: the Python environment (1.5 GB) |
| `figures/` and `figures/presentation/`: all charts and slide images | `~/.cache/torch/hub/pyiqa/`: NIQE/BRISQUE parameter files, fetched by pyiqa on first use |

You do **not** need to retrain anything to re-run inference, evaluation, figures or your own
images: the trained SRCNN checkpoint is committed.

## 2. Requirements

- **Python 3.12.** Tested with 3.12.15; other versions are untested.
- **git:** used to clone the SRGAN-PyTorch repo.
- **Internet:** about 4 GB of downloads for a full run, or about 40 MB without retraining.
- **Disk:** about 10 GB free for a full run (venv, DIV2K archives and extracted images, patch
  bank), or about 2 GB without retraining.
- **RAM:** 8 GB is enough. This was tested on an 8 GB Apple M2.
- **GPU (optional):** an NVIDIA GPU (CUDA), Apple silicon (MPS) or CPU only. The device is
  picked automatically, in the order CUDA > MPS > CPU.

## 3. Install

```bash
git clone https://github.com/EtritHasolli/image-processing.git
cd image-processing
git checkout sr-x4-pipeline        # until this branch is merged into main

# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate
# Windows (PowerShell)
#   py -3.12 -m venv .venv
#   .venv\Scripts\Activate.ps1

pip install -r requirements.txt    # pinned versions; requirements-lock.txt has the full freeze
```

**NVIDIA GPU:** `requirements.txt` pins `torch==2.15.0`. On Windows the default PyPI wheel is
CPU-only. Install the CUDA build of the same version from <https://pytorch.org/get-started/locally/>
first, then run `pip install -r requirements.txt`. To check which devices PyTorch can see:

```bash
python -c "import torch; print('cuda', torch.cuda.is_available(), '| mps', torch.backends.mps.is_available())"
```

## 4. Get the data and weights

```bash
python run_all.py --stages prepare             # everything, including DIV2K (only needed to retrain SRCNN)
python data.py --no-div2k                      # only BSD100 + pretrained weights (enough for everything except training)
```

These commands skip anything already present, so re-running them is cheap. Here is what they fetch:

| File | Source | Size | Used for |
|---|---|---|---|
| `BSD100_HR.tar.gz` | https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_HR.tar.gz | 27 MB | test set ground truth (all methods) |
| `BSD100_LR_x4.tar.gz` | https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_LR_x4.tar.gz | 2 MB | the provided LR images (appendix protocol only) |
| `DIV2K_train_HR.zip` | https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip | 3.5 GB | SRCNN training (800 images) |
| `DIV2K_valid_HR.zip` | https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip | 449 MB | SRCNN validation (0801–0810); demo photos 0826/0829 |
| SRGAN-PyTorch repo | https://github.com/Lornatang/SRGAN-PyTorch, commit `da74ea5` | small | generator definition, `scripts/download_weights.sh` |
| `SRResNet_x4-ImageNet.pth.tar` | https://huggingface.co/ChangyuLiu/SRGAN-PyTorch/resolve/main/SRResNet_x4-ImageNet.pth.tar | 6.3 MB | SRResNet (SHA-256 `0974574…caa75`, checked automatically) |
| `SRGAN_x4-ImageNet.pth.tar` | https://huggingface.co/ChangyuLiu/SRGAN-PyTorch/resolve/main/SRGAN_x4-ImageNet.pth.tar | 6.3 MB | SRGAN (SHA-256 `eff3fca…4bdf`, checked automatically) |

**If a download fails or is very slow** (the ETH server can be slow), download the file in a
browser and place it yourself:
- **Datasets:** put them in `data/raw/` with exactly the file names above, then re-run the
  prepare command.
- **Weights:** clone the repo and check out the pinned commit:
  ```bash
  git clone https://github.com/Lornatang/SRGAN-PyTorch.git third_party/SRGAN-PyTorch
  git -C third_party/SRGAN-PyTorch checkout da74ea5de7f6d582b42b42169566079059ec9846
  ```
  Then put both `.pth.tar` files in `third_party/SRGAN-PyTorch/results/pretrained_models/`. The
  prepare step verifies their SHA-256 hashes.

**What prepare builds from the downloads:**
- `data/BSD100/HR_modcrop/`: the 480×320 ground truth, cropped from 481×321.
- `data/BSD100/LR_x4_matlab/`: the main-protocol inputs, MATLAB-style bicubic ×1/4.
- `data/DIV2K/`: the extracted DIV2K images.
- `data/srcnn_cache/`: 320,000 training patches, 1.5 GB, built in about 6 min.
- `results/data_checks.json`: the check that the provided LR images are PIL bicubic of the
  uncropped HR (see README).

## 5. What to run

Times are as measured on an Apple M2 laptop (GPU via MPS).

| Goal | Command | Needs | Time |
|---|---|---|---|
| Reproduce everything, retraining SRCNN | `python run_all.py` | all downloads | about 47 min after downloads; first-time patch bank adds about 6 min |
| Redo inference, metrics and figures with the committed SRCNN | `python run_all.py --stages prepare infer evaluate figures` | BSD100 + weights only | about 4 min |
| Regenerate only figures and slide images | `python run_all.py --stages prepare figures` | BSD100 + weights only | about 1 min |
| Super-resolve your own photo | `python sr_image.py photo.jpg` (see README) | weights + committed SRCNN | about 10 s per image |
| Retrain SRCNN only | `python train_srcnn.py` (after a full prepare) | DIV2K | about 43 min |

`python run_all.py --reuse-srcnn` runs the full pipeline but skips training, and the DIV2K
download, when `checkpoints/srcnn_best.pth` exists.

**Choosing the device:**
- **Force a device:** `SR_DEVICE=cpu python run_all.py`, or in PowerShell
  `$env:SR_DEVICE="cpu"; python run_all.py`.
- **CPU training:** training on CPU only is much slower than on a GPU. `--epochs` shortens it, at
  some cost in SRCNN quality.
- **Low memory:** use `--workers 1` to lower peak memory while building the patch bank.

## 6. Check that it worked

- **Sanity checks:** `results/sanity_checks.md` should show **PASS** on all seven checks.
- **Deterministic numbers:** these should come out exactly the same: bicubic 26.05 dB /
  0.6714, SRResNet 27.56 dB, SRGAN 26.21 dB.
- **SRCNN:** with the committed checkpoint it gives 26.85 dB. If you retrain, it can differ
  slightly, because GPU kernels are not bit-deterministic.
- **Git status:** re-running overwrites files in `results/` and `figures/` that are tracked in
  git, so `git status` will show them as changed even when the numbers are identical (PNG
  metadata, timings).

## 7. The presentation

- **The deck:** it lives on claude.ai, at
  https://claude.ai/artifact/VqAXmWnn9WEtRJc1pD1NjM. It is private to the owner's account until
  shared; download it as .pptx or PDF from there.
- **Slide images:** all of them are also in `figures/presentation/` (regenerate with
  `python presentation.py`).
- **Own-image demos:** the butterfly and gate demos are in `results/custom/` (regenerate with
  `python sr_image.py data/demo/0829.png`, after extracting 0829 from the DIV2K valid zip).

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `wget: command not found` | Nothing to do: the weights are then downloaded in Python from the URL in the repo's script. |
| `git` not found | Install git; it is needed to clone SRGAN-PyTorch. Or place the files manually (section 4). |
| Download stalls or fails (proxy, firewall) | Download in a browser and place the files manually (section 4). |
| pyiqa error on first evaluation while offline | pyiqa downloads small NIQE/BRISQUE parameter files once into `~/.cache/torch/hub/pyiqa/`; connect once. |
| Out of memory while building the patch bank | `python run_all.py --workers 1`, and close other applications. |
| MPS or CUDA error | Run on CPU with `SR_DEVICE=cpu`. |
| SRResNet extremely slow on CPU | Already handled: on CPU its last layer runs in tiles (see README, "CPU caveat"). |
