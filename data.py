"""Data acquisition and preparation.

* downloads (DIV2K train/valid HR, BSD100 HR + LR x4, SRGAN-PyTorch repo + weights)
* safe archive extraction
* BSD100: verify every HR image is exactly 4x its LR (mod-crop if needed); LR used as-is
* MATLAB-bicubic check: our imresize port applied to BSD100 HR is compared with the provided LR
* SRCNN training data: random 33x33 Y-channel patches from DIV2K train (fixed seed) and
  full-image validation data from DIV2K valid 0801-0810
"""
# =============================================================================
# WHAT THIS FILE DOES: stage 1 "prepare". Downloads the datasets and the pretrained weights,
#   makes the low-resolution (LR) test images, and builds the SRCNN training patches.
# MOST IMPORTANT PARTS (for the presentation):
#   - prepare_all(): the entry point; runs every step below in order
#   - matlab_imresize(): shrinks an image like MATLAB's bicubic (the standard in SR papers)
#   - prepare_bsd100(): crops each BSD100 photo to 480x320 and makes its 120x80 LR version
#   - build_srcnn_cache(): cuts 320,000 random 33x33 patches from DIV2K for SRCNN training
#   - fetch_srgan_repo_and_weights(): downloads SRResNet/SRGAN weights, checks them by SHA-256
# [SLIDE 5] "Preparing the data"
# =============================================================================
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # importable from anywhere (also `python -I`)

import argparse
import json
import re
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from utils import (BSD100_DIR, BSD100_HR, BSD100_HR_RAW, BSD100_LR, BSD100_LR_MATLAB, DIV2K_DIR,
                   RAW, RESULTS, SCALE, SEED, SRCNN_CACHE, SRGAN_REPO, modcrop, read_rgb, rgb_to_y,
                   to_uint8, write_rgb)

# Where the datasets are downloaded from.
# DIV2K = 800 training photos (only for SRCNN). BSD100 = the 100 test photos.
URLS = {
    "DIV2K_train_HR.zip": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "DIV2K_valid_HR.zip": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
    "BSD100_HR.tar.gz": "https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_HR.tar.gz",
    "BSD100_LR_x4.tar.gz": "https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_LR_x4.tar.gz",
}

# Pretrained SRResNet/SRGAN come from this GitHub repo, pinned to one exact commit
# so the code and weights never change under us.
SRGAN_REPO_URL = "https://github.com/Lornatang/SRGAN-PyTorch.git"
SRGAN_COMMIT = "da74ea5de7f6d582b42b42169566079059ec9846"  # HEAD on 2026-11-11
# The "*-SRGAN_ImageNet" names were renamed to "*-ImageNet" in upstream commit cac140b
# (2025-12-01); the old Hugging Face repo (goodfellowliu/SRGAN-PyTorch) now returns 401.
PRETRAINED = {"srresnet": "SRResNet_x4-ImageNet", "srgan": "SRGAN_x4-ImageNet"}
# SHA-256 = a "fingerprint" of each weights file. If even one byte differs, the hash differs,
# so we can check that we downloaded exactly the right file.
PRETRAINED_SHA256 = {
    "SRResNet_x4-ImageNet": "097457419b945fe91d53b86950e4564b5cf4bf813e507a68747f6219491caa75",
    "SRGAN_x4-ImageNet": "eff3fca99e2d6fce2164e722c0fd1a53b0f89bdf0cba72eeeaf0190ef6194bdf",
}

DIV2K_VAL_IDS = [f"{i:04d}" for i in range(801, 811)]  # 10 validation images: 0801 ... 0810
PATCH = 33  # SRCNN trains on 33x33 pixel patches


# ============================================================================ downloads
# Ask the server how big the file is (to check if our local copy is complete).
def _remote_size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length"))
    except Exception:
        return None


# Download a file, skipping it if a complete copy already exists.
def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Already downloaded and the size matches? Then skip.
    if dest.exists():
        remote = _remote_size(url)
        if remote is None or remote == dest.stat().st_size:
            print(f"[download] {dest.name}: present ({dest.stat().st_size / 1e6:.1f} MB)")
            return dest
        print(f"[download] {dest.name}: size mismatch, re-downloading")
    # Download to a ".part" file first, renamed only when complete (no half files left behind)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url}")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := r.read(1 << 20):  # read 1 MB at a time
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


# Download all datasets (or only the ones named).
def download_datasets(names=None) -> None:
    for name, url in URLS.items():
        if names is None or name in names:
            download(url, RAW / name)


# ============================================================================ extraction
# Safety check: refuse archive entries that would write outside the target folder
# (absolute paths or ".." in the path).
def _safe_member(name: str) -> bool:
    p = Path(name)
    return not p.is_absolute() and ".." not in p.parts


# Unpack a .tar.gz archive, only the safe entries.
def extract_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        members = [m for m in tf.getmembers() if _safe_member(m.name) and (m.isfile() or m.isdir())]
        tf.extractall(dest, members=members, filter="data")


# Unpack a .zip archive; `keep` decides which files to extract. Skips files already there.
def extract_zip(archive: Path, dest: Path, keep=lambda name: True) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir() or not _safe_member(info.filename) or not keep(info.filename):
                continue
            target = dest / info.filename
            if target.exists() and target.stat().st_size == info.file_size:
                n += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


# Unpack BSD100 (HR + provided LR) and, if needed, DIV2K (800 train + 10 validation images).
def extract_all(with_div2k: bool = True) -> None:
    if not (BSD100_HR_RAW.exists() and len(list(BSD100_HR_RAW.glob("*.png"))) == 100):
        extract_tar(RAW / "BSD100_HR.tar.gz", BSD100_DIR)
    if not (BSD100_LR.exists() and len(list(BSD100_LR.glob("*.png"))) == 100):
        extract_tar(RAW / "BSD100_LR_x4.tar.gz", BSD100_DIR)
    if not with_div2k:
        return
    n = extract_zip(RAW / "DIV2K_train_HR.zip", DIV2K_DIR, keep=lambda s: s.endswith(".png"))
    print(f"[extract] DIV2K train HR: {n} images")
    n = extract_zip(RAW / "DIV2K_valid_HR.zip", DIV2K_DIR,
                    keep=lambda s: s.endswith(".png") and Path(s).stem in DIV2K_VAL_IDS)
    print(f"[extract] DIV2K valid HR (0801-0810): {n} images")


# ============================================================================ MATLAB bicubic
# [SLIDE 5] Shrink (or enlarge) an image exactly like MATLAB's imresize(..., 'bicubic').
# Why MATLAB-style: published SR papers create their LR test images this way, so using
# the same method makes our numbers comparable with theirs (cv2/PIL give slightly different pixels).
def matlab_imresize(img: np.ndarray, scale: float) -> np.ndarray:
    """MATLAB-compatible antialiased bicubic imresize of a uint8 RGB image -> uint8.

    Uses pyiqa.matlab_utils.imresize (S. Son's bicubic_pytorch port, documented to match
    MATLAB imresize(..., 'bicubic')), then rounds like MATLAB's uint8 conversion.
    """
    from pyiqa.matlab_utils import imresize
    # (H, W, 3) image -> (1, 3, H, W) tensor, the shape PyTorch functions expect
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].double()
    out = imresize(t, scale=scale, antialiasing=True)
    # back to an (H, W, 3) image with integer pixel values 0-255
    return to_uint8(out[0].permute(1, 2, 0).numpy())


# ============================================================================ BSD100
# The 100 BSD100 image names (e.g. "21077"), sorted.
def bsd100_names() -> list[str]:
    return sorted(p.stem for p in BSD100_LR.glob("*.png"))


# [SLIDE 5] Prepare the test set: crop each HR photo to 480x320 (ground truth) and
# make our own 120x80 LR input with MATLAB bicubic (main protocol).
# It also checks how the dataset's own LR files were made (they turn out to be misaligned).
def prepare_bsd100() -> dict:
    """Mod-crop HR to exactly 4x LR, write the MATLAB-port LR (main protocol) and record how the
    provided LR relates to it.

    Finding (see README): the provided LR x4 files are reproduced exactly by PIL bicubic applied
    to the *uncropped* 481x321 HR, i.e. they are not MATLAB imresize of the mod-cropped HR.
    """
    from PIL import Image
    BSD100_HR.mkdir(parents=True, exist_ok=True)
    BSD100_LR_MATLAB.mkdir(parents=True, exist_ok=True)
    names = bsd100_names()
    hr_names = sorted(p.stem for p in BSD100_HR_RAW.glob("*.png"))
    assert names == hr_names and len(names) == 100, "BSD100 HR/LR file lists differ"
    cropped, identical, maxdiff, meandiff, pil_raw_maxdiff = [], [], [], [], []
    for n in tqdm(names, desc="[bsd100] modcrop + LR"):
        # Step 1: read the original HR photo (481x321) and the dataset's provided LR (120x80)
        hr = read_rgb(BSD100_HR_RAW / f"{n}.png")
        lr = read_rgb(BSD100_LR / f"{n}.png")
        raw = hr
        h, w = lr.shape[:2]
        # Step 2: mod-crop the HR so it is exactly 4x the LR size (481x321 -> 480x320)
        if hr.shape[:2] != (h * SCALE, w * SCALE):
            hr_c = modcrop(hr, SCALE)
            if hr_c.shape[:2] != (h * SCALE, w * SCALE):
                raise ValueError(f"{n}: HR {hr.shape} cannot be mod-cropped to 4x LR {lr.shape}")
            cropped.append(f"{n}: {hr.shape[1]}x{hr.shape[0]} -> {hr_c.shape[1]}x{hr_c.shape[0]}")
            hr = hr_c
        assert hr.shape[:2] == (h * SCALE, w * SCALE)
        # Step 3: save the cropped HR -> this is the GROUND TRUTH used in evaluation
        write_rgb(BSD100_HR / f"{n}.png", hr)
        # Step 4: make OUR LR input = MATLAB bicubic shrink by 4 (main protocol) and save it
        ours = matlab_imresize(hr, 1 / SCALE)
        assert ours.shape == lr.shape
        write_rgb(BSD100_LR_MATLAB / f"{n}.png", ours)
        # Step 5 (check only): compare our LR with the dataset's provided LR
        d = np.abs(ours.astype(int) - lr.astype(int))
        identical.append(float((d == 0).mean()))
        maxdiff.append(int(d.max()))
        meandiff.append(float(d.mean()))
        # ... and test the theory that the provided LR = PIL bicubic of the UNCROPPED photo
        pil = np.asarray(Image.fromarray(raw).resize((w, h), Image.BICUBIC))
        pil_raw_maxdiff.append(int(np.abs(pil.astype(int) - lr.astype(int)).max()))
    # Save what we found to results/data_checks.json
    report = {
        "n_images": len(names),
        "hr_sizes_raw": "481x321 or 321x481",
        "n_hr_modcropped": len(cropped),
        "modcropped_examples": cropped[:5],
        "provided_lr_vs_matlab_port_of_modcropped_hr": {
            "mean_fraction_identical_pixels": float(np.mean(identical)),
            "min_fraction_identical_pixels": float(np.min(identical)),
            "mean_abs_diff": float(np.mean(meandiff)),
            "max_abs_diff_over_all_images": int(np.max(maxdiff)),
        },
        "provided_lr_vs_PIL_bicubic_of_uncropped_hr": {
            "max_abs_diff_over_all_images": int(np.max(pil_raw_maxdiff)),
            "n_images_bit_identical": int(sum(m == 0 for m in pil_raw_maxdiff)),
        },
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data_checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


# ============================================================================ SRCNN data
# Make one SRCNN training pair from an HR photo, exactly like at test time:
#   HR -> shrink x4 (MATLAB bicubic) -> enlarge x4 (cv2 bicubic) = SRCNN INPUT
#   HR itself = TARGET. Only the Y (brightness) channel, scaled to 0-1.
def _lr_bicubic_y(hr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HR uint8 RGB (mod-cropped) -> (bicubic-upsampled-LR Y, HR Y), both float in [0, 1].

    LR = MATLAB-bicubic(HR, 1/4) rounded to uint8 (same quantisation as the BSD100 LR PNGs);
    the SRCNN input is the cv2 INTER_CUBIC upsampling of that LR, exactly as at test time.
    """
    h, w = hr.shape[:2]
    lr = matlab_imresize(hr, 1 / SCALE)                           # shrink x4
    bic = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)   # enlarge back with bicubic
    return rgb_to_y(bic) / 255.0, rgb_to_y(hr) / 255.0            # (input Y, target Y)


# Cut `ppi` random 33x33 patches from ONE DIV2K image (runs in parallel worker processes).
def _patches_from_image(args):
    idx, path, ppi, seed = args
    torch.set_num_threads(1)
    hr = modcrop(read_rgb(path), SCALE)
    y_in, y_hr = _lr_bicubic_y(hr)
    # Random generator seeded with (seed, image index) -> the same patches on every run
    rng = np.random.default_rng([seed, idx])
    h, w = y_hr.shape
    # Random top-left corners of the patches
    ys = rng.integers(0, h - PATCH + 1, ppi)
    xs = rng.integers(0, w - PATCH + 1, ppi)
    # Cut the SAME positions from input and target, so each pair lines up; float16 saves disk space
    p_in = np.stack([y_in[y:y + PATCH, x:x + PATCH] for y, x in zip(ys, xs)]).astype(np.float16)
    p_hr = np.stack([y_hr[y:y + PATCH, x:x + PATCH] for y, x in zip(ys, xs)]).astype(np.float16)
    return idx, p_in, p_hr


# Build the SRCNN "patch bank": 800 images x 400 patches = 320,000 training pairs, saved to disk
# once (cached) so training doesn't have to recompute them. Also prepares the 10 validation images.
def build_srcnn_cache(patches_per_image: int, seed: int = SEED, workers: int = 4) -> None:
    """Random 33x33 Y patches (input = bicubic-upsampled LR, target = HR) from DIV2K train."""
    files = sorted((DIV2K_DIR / "DIV2K_train_HR").glob("*.png"))
    assert len(files) == 800, f"expected 800 DIV2K train images, found {len(files)}"
    # The settings used; if they match the saved ones, the cache is reused
    meta = {"patches_per_image": patches_per_image, "patch": PATCH, "seed": seed,
            "n_images": len(files), "dtype": "float16", "lr_generation": "pyiqa matlab imresize x1/4, uint8",
            "upsampling": "cv2.INTER_CUBIC"}
    meta_path = SRCNN_CACHE / "train_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) == meta:
        print("[srcnn-cache] train patch bank present")
    else:
        SRCNN_CACHE.mkdir(parents=True, exist_ok=True)
        n = len(files) * patches_per_image
        shape = (n, PATCH, PATCH)
        # memmap = a big array stored directly in a file on disk (too big to keep in memory)
        bank_in = np.lib.format.open_memmap(SRCNN_CACHE / "train_in.npy", "w+", np.float16, shape)
        bank_hr = np.lib.format.open_memmap(SRCNN_CACHE / "train_hr.npy", "w+", np.float16, shape)
        jobs = [(i, f, patches_per_image, seed) for i, f in enumerate(files)]
        # Several processes cut patches in parallel; each image's patches go into its own slice
        with ProcessPoolExecutor(workers) as ex:
            for i, p_in, p_hr in tqdm(ex.map(_patches_from_image, jobs, chunksize=4), total=len(jobs),
                                      desc="[srcnn-cache] DIV2K train patches"):
                s = slice(i * patches_per_image, (i + 1) * patches_per_image)
                bank_in[s], bank_hr[s] = p_in, p_hr
        bank_in.flush(), bank_hr.flush()
        del bank_in, bank_hr
        meta_path.write_text(json.dumps(meta, indent=2))

    # Validation: 10 FULL DIV2K images (0801-0810), used after each epoch to pick the best model
    val_dir = SRCNN_CACHE / "val"
    if len(list(val_dir.glob("*_hr.npy"))) != len(DIV2K_VAL_IDS):
        val_dir.mkdir(parents=True, exist_ok=True)
        for vid in tqdm(DIV2K_VAL_IDS, desc="[srcnn-cache] DIV2K valid 0801-0810"):
            hr = modcrop(read_rgb(DIV2K_DIR / "DIV2K_valid_HR" / f"{vid}.png"), SCALE)
            y_in, y_hr = _lr_bicubic_y(hr)
            np.save(val_dir / f"{vid}_in.npy", y_in.astype(np.float32))
            np.save(val_dir / f"{vid}_hr.npy", y_hr.astype(np.float32))
    else:
        print("[srcnn-cache] validation images present")


# Load the patch bank for training (used by train_srcnn.py). [:, None] adds the channel axis.
def load_srcnn_bank() -> tuple[torch.Tensor, torch.Tensor]:
    """Patch bank as float16 CPU tensors of shape (N, 1, 33, 33)."""
    x = torch.from_numpy(np.load(SRCNN_CACHE / "train_in.npy"))[:, None]
    y = torch.from_numpy(np.load(SRCNN_CACHE / "train_hr.npy"))[:, None]
    return x, y


# Load the 10 validation images as (name, input Y, target Y).
def load_srcnn_val() -> list[tuple[str, np.ndarray, np.ndarray]]:
    val_dir = SRCNN_CACHE / "val"
    return [(v, np.load(val_dir / f"{v}_in.npy"), np.load(val_dir / f"{v}_hr.npy")) for v in DIV2K_VAL_IDS]


# ============================================================================ pretrained SRGAN repo
# Compute the SHA-256 fingerprint of a file, reading 1 MB at a time.
def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# Get the pretrained SRResNet + SRGAN weights and make sure they are exactly the right files.
def fetch_srgan_repo_and_weights() -> dict[str, Path]:
    """Clone Lornatang/SRGAN-PyTorch at a pinned commit and fetch the x4 weights with its
    scripts/download_weights.sh (if `wget` is missing, the URL is read from that script)."""
    # Step 1: clone the repo (once) and switch to the pinned commit
    if not (SRGAN_REPO / ".git").exists():
        SRGAN_REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", SRGAN_REPO_URL, str(SRGAN_REPO)], check=True)
    subprocess.run(["git", "-C", str(SRGAN_REPO), "checkout", "--quiet", SRGAN_COMMIT], check=True)
    script = SRGAN_REPO / "scripts" / "download_weights.sh"
    out_dir = SRGAN_REPO / "results" / "pretrained_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for method, name in PRETRAINED.items():
        dest = out_dir / f"{name}.pth.tar"
        # Step 2: download only if the file is missing or its fingerprint is wrong
        if not (dest.exists() and _sha256(dest) == PRETRAINED_SHA256[name]):
            dest.unlink(missing_ok=True)
            if shutil.which("wget"):
                subprocess.run(["bash", "scripts/download_weights.sh", name], cwd=SRGAN_REPO, check=True)
            else:
                # No wget: find the download URL inside the repo's script and download it in Python
                m = re.search(rf'"{re.escape(name)}" \]; then\s+URL="([^"]+)"', script.read_text())
                if not m:
                    raise RuntimeError(f"{name} not found in {script}")
                download(m.group(1), dest)
        # Step 3: SHA-256 check - stop with an error if the file is not exactly the expected one
        digest = _sha256(dest)
        if digest != PRETRAINED_SHA256[name]:
            raise RuntimeError(f"{dest.name}: unexpected sha256 {digest}")
        print(f"[weights] {dest.name}: sha256 ok")
        paths[method] = dest
    return paths


# Where the weights file for "srresnet" or "srgan" is saved (used by infer.py).
def pretrained_path(method: str) -> Path:
    return SRGAN_REPO / "results" / "pretrained_models" / f"{PRETRAINED[method]}.pth.tar"


# ============================================================================ entry point
# The whole "prepare" stage, in order (called by run_all.py).
def prepare_all(patches_per_image: int, workers: int = 4, with_div2k: bool = True) -> None:
    """with_div2k=False skips the ~4 GB DIV2K download and the SRCNN patch bank: enough for
    inference/evaluation/figures with an existing checkpoints/srcnn_best.pth."""
    # 1. download the datasets
    download_datasets(None if with_div2k else ["BSD100_HR.tar.gz", "BSD100_LR_x4.tar.gz"])
    # 2. unpack them
    extract_all(with_div2k)
    # 3. test set: crop HR to 480x320 + make the 120x80 LR
    prepare_bsd100()
    # 4. pretrained SRResNet/SRGAN weights + SHA-256 check
    fetch_srgan_repo_and_weights()
    # 5. SRCNN training patches (only needed if we train SRCNN)
    if with_div2k:
        build_srcnn_cache(patches_per_image, workers=workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches-per-image", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-div2k", action="store_true", help="skip DIV2K (only needed to train SRCNN)")
    a = ap.parse_args()
    prepare_all(a.patches_per_image, a.workers, with_div2k=not a.no_div2k)
