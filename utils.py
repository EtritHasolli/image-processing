"""Shared paths, constants, seeding, device selection and colour/image helpers."""
# =============================================================================
# WHAT THIS FILE DOES: the shared "toolbox". Every other file imports from here:
#   folder paths, constants, random seed, GPU/CPU choice, image read/write, colour conversion.
# MOST IMPORTANT PARTS (for the presentation):
#   - SCALE, SEED, CROP_BORDER, METHODS: the key settings (x4, seed 0, 4 px crop, 6 methods)
#   - seed_everything(): fixes randomness so every run gives the same result
#   - get_device(): picks the hardware (NVIDIA GPU > Apple GPU > CPU)
#   - sync(): waits for the GPU to finish, needed for honest timing
#   - modcrop(): crops an image so its size divides by 4 (481x321 -> 480x320)
#   - to_uint8(): rounds + clips results to valid pixel values 0-255
#   - rgb_to_ycbcr() / rgb_to_y(): brightness (Y) channel, used for SRCNN and for PSNR/SSIM
#   - psnr_y_reference(): our own PSNR, used to double-check the pyiqa library
# [SLIDE 4] "Shared by every stage: utils.py"
# =============================================================================
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# ----------------------------------------------------------------------------- paths
# ROOT = the project folder (where this file is), so the code works from any folder.
# The "/" operator joins folder names: ROOT / "data" -> .../image processing/data
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
BSD100_DIR = DATA / "BSD100"
BSD100_HR_RAW = BSD100_DIR / "BSD100_HR"        # as extracted from the archive (481x321)
BSD100_LR = BSD100_DIR / "BSD100_LR_x4"         # provided LR images (PIL bicubic of uncropped HR)
BSD100_LR_MATLAB = BSD100_DIR / "LR_x4_matlab"  # MATLAB-port bicubic of the mod-cropped HR
BSD100_HR = BSD100_DIR / "HR_modcrop"           # HR mod-cropped to exactly 4x LR (evaluation GT)
DIV2K_DIR = DATA / "DIV2K"
SRCNN_CACHE = DATA / "srcnn_cache"
THIRD_PARTY = ROOT / "third_party"
SRGAN_REPO = THIRD_PARTY / "SRGAN-PyTorch"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
SR_DIR = RESULTS / "sr_images"
FIGURES = ROOT / "figures"

# Two BSD100 evaluation protocols (same HR ground truth, different LR inputs):
#   main     -> LR = MATLAB-compatible bicubic x1/4 of the mod-cropped HR (paper protocol)
#   provided -> LR = the archive's BSD100_LR_x4 as-is (appendix; see README for why)
PROTOCOLS = {
    "main": {"lr_dir": BSD100_LR_MATLAB, "out": RESULTS,
             "desc": "LR = MATLAB-compatible bicubic x1/4 of the mod-cropped HR"},
    "provided": {"lr_dir": BSD100_LR, "out": RESULTS / "appendix_provided_lr",
                 "desc": "LR = provided BSD100_LR_x4 archive, used as-is"},
}

# ----------------------------------------------------------------------------- constants
SCALE = 4  # x4 super-resolution: 120x80 -> 480x320
SEED = 0   # fixed random seed -> reproducible results
CROP_BORDER = 4  # pixels removed from each border before PSNR/SSIM

# The 6 methods, in the order they appear in every table and chart
METHODS = ["nearest", "bilinear", "bicubic", "srcnn", "srresnet", "srgan"]
# Pretty names for charts and tables
METHOD_LABELS = {
    "nearest": "Nearest",
    "bilinear": "Bilinear",
    "bicubic": "Bicubic",
    "srcnn": "SRCNN",
    "srresnet": "SRResNet",
    "srgan": "SRGAN",
    "hr": "HR (ground truth)",
}


# Fix the seed of all 3 random generators (Python, NumPy, PyTorch).
# Why: training picks random patches and random starting weights; a fixed seed
# makes every run pick the same ones, so results can be reproduced.
def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# Choose the hardware: CUDA (NVIDIA GPU) first, then MPS (Apple GPU), else CPU.
def get_device() -> torch.device:
    """CUDA > MPS > CPU; override with the environment variable SR_DEVICE (e.g. SR_DEVICE=cpu)."""
    if os.environ.get("SR_DEVICE"):
        return torch.device(os.environ["SR_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Why this matters: the GPU works "in the background" (asynchronously). Python continues
# before the GPU is done. Without sync() we would only time how long it took to QUEUE the work.
def sync(device: torch.device) -> None:
    """Block until queued GPU work is done (needed for honest timing)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# Small stopwatch helper (not used by the pipeline; infer.py times with time.perf_counter()).
class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


# ----------------------------------------------------------------------------- image I/O
# An image in code = NumPy array of shape (height, width, 3), values 0-255 (uint8).
# OpenCV uses BGR colour order, so we convert to RGB when reading.
def read_rgb(path: Path | str) -> np.ndarray:
    """Read an image file as HxWx3 uint8 RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# Save an RGB image (converted back to BGR for OpenCV). The assert refuses invalid images.
def write_rgb(path: Path | str, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
    if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
        raise IOError(f"could not write {path}")


# [SLIDE 5] modcrop: "%" is the remainder. 481 % 4 = 1, so 1 row/column is cut -> 480x320.
# Why: the size must divide exactly by 4 so LR (120x80) x 4 matches the ground truth pixel by pixel.
def modcrop(img: np.ndarray, scale: int = SCALE) -> np.ndarray:
    """MATLAB-style modcrop: drop the last rows/cols so H and W are multiples of `scale`."""
    h, w = img.shape[:2]
    return img[: h - h % scale, : w - w % scale]


# Networks output decimals (e.g. 127.6, -3.2, 260.1); images need integers 0-255.
# We ROUND (not truncate) for every method, so all 6 are treated the same way.
def to_uint8(x: np.ndarray) -> np.ndarray:
    """Clip to [0, 255] and round to the nearest integer (used for every method)."""
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- colour
# Y = brightness (luminance), Cb/Cr = colour. The eye sees detail mostly in brightness,
# so SRCNN only improves Y, and PSNR/SSIM are measured on Y (standard in SR papers).
# ITU-R BT.601 "studio swing" conversion exactly as MATLAB rgb2ycbcr (the SR convention):
#   Y  = 16  + ( 65.481 R + 128.553 G +  24.966 B)
#   Cb = 128 + (-37.797 R -  74.203 G + 112.000 B)
#   Cr = 128 + (112.000 R -  93.786 G -  18.214 B)      with R, G, B in [0, 1]
_RGB2YCBCR = np.array(
    [[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]],
    dtype=np.float64,
)
_YCBCR_OFFSET = np.array([16.0, 128.0, 128.0])
_YCBCR2RGB = np.linalg.inv(_RGB2YCBCR)  # inverse matrix = the way back to RGB


# RGB -> YCbCr: one 3x3 matrix multiplication applied to every pixel at once (the "@").
def rgb_to_ycbcr(rgb_uint8: np.ndarray) -> np.ndarray:
    """uint8 RGB (HxWx3) -> float64 YCbCr in [0, 255] scale (Y in [16, 235])."""
    rgb = rgb_uint8.astype(np.float64) / 255.0
    return rgb @ _RGB2YCBCR.T + _YCBCR_OFFSET


# YCbCr -> RGB (used by SRCNN to put the colour back after improving Y).
def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """float YCbCr in [0, 255] scale -> float64 RGB in [0, 255] scale (unclipped)."""
    return ((ycbcr - _YCBCR_OFFSET) @ _YCBCR2RGB.T) * 255.0


# Only the brightness channel (Y) of an image.
def rgb_to_y(rgb_uint8: np.ndarray) -> np.ndarray:
    """Y channel (float64, [0, 255] scale) of a uint8 RGB image."""
    return rgb_to_ycbcr(rgb_uint8)[..., 0]


# Our own simple PSNR = 10 * log10(255^2 / MSE), on Y, with a 4 px border crop.
# Why: evaluate.py compares it with the pyiqa library's PSNR to make sure the library is right.
def psnr_y_reference(sr: np.ndarray, hr: np.ndarray, crop: int = CROP_BORDER) -> float:
    """Independent float64 Y-PSNR used to cross-check pyiqa."""
    a = rgb_to_y(sr)[crop:-crop, crop:-crop]
    b = rgb_to_y(hr)[crop:-crop, crop:-crop]
    mse = np.mean((a - b) ** 2)  # mean squared error between the two images
    return float(10 * np.log10(255.0**2 / mse))
