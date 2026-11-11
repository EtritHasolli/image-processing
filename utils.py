"""Shared paths, constants, seeding, device selection and colour/image helpers."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# ----------------------------------------------------------------------------- paths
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
SCALE = 4
SEED = 0
CROP_BORDER = 4  # pixels removed from each border before PSNR/SSIM

METHODS = ["nearest", "bilinear", "bicubic", "srcnn", "srresnet", "srgan"]
METHOD_LABELS = {
    "nearest": "Nearest",
    "bilinear": "Bilinear",
    "bicubic": "Bicubic",
    "srcnn": "SRCNN",
    "srresnet": "SRResNet",
    "srgan": "SRGAN",
    "hr": "HR (ground truth)",
}


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """CUDA > MPS > CPU; override with the environment variable SR_DEVICE (e.g. SR_DEVICE=cpu)."""
    if os.environ.get("SR_DEVICE"):
        return torch.device(os.environ["SR_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    """Block until queued GPU work is done (needed for honest timing)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


# ----------------------------------------------------------------------------- image I/O
def read_rgb(path: Path | str) -> np.ndarray:
    """Read an image file as HxWx3 uint8 RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path | str, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
    if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
        raise IOError(f"could not write {path}")


def modcrop(img: np.ndarray, scale: int = SCALE) -> np.ndarray:
    """MATLAB-style modcrop: drop the last rows/cols so H and W are multiples of `scale`."""
    h, w = img.shape[:2]
    return img[: h - h % scale, : w - w % scale]


def to_uint8(x: np.ndarray) -> np.ndarray:
    """Clip to [0, 255] and round to the nearest integer (used for every method)."""
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- colour
# ITU-R BT.601 "studio swing" conversion exactly as MATLAB rgb2ycbcr (the SR convention):
#   Y  = 16  + ( 65.481 R + 128.553 G +  24.966 B)
#   Cb = 128 + (-37.797 R -  74.203 G + 112.000 B)
#   Cr = 128 + (112.000 R -  93.786 G -  18.214 B)      with R, G, B in [0, 1]
_RGB2YCBCR = np.array(
    [[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]],
    dtype=np.float64,
)
_YCBCR_OFFSET = np.array([16.0, 128.0, 128.0])
_YCBCR2RGB = np.linalg.inv(_RGB2YCBCR)


def rgb_to_ycbcr(rgb_uint8: np.ndarray) -> np.ndarray:
    """uint8 RGB (HxWx3) -> float64 YCbCr in [0, 255] scale (Y in [16, 235])."""
    rgb = rgb_uint8.astype(np.float64) / 255.0
    return rgb @ _RGB2YCBCR.T + _YCBCR_OFFSET


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """float YCbCr in [0, 255] scale -> float64 RGB in [0, 255] scale (unclipped)."""
    return ((ycbcr - _YCBCR_OFFSET) @ _YCBCR2RGB.T) * 255.0


def rgb_to_y(rgb_uint8: np.ndarray) -> np.ndarray:
    """Y channel (float64, [0, 255] scale) of a uint8 RGB image."""
    return rgb_to_ycbcr(rgb_uint8)[..., 0]


def psnr_y_reference(sr: np.ndarray, hr: np.ndarray, crop: int = CROP_BORDER) -> float:
    """Independent float64 Y-PSNR used to cross-check pyiqa."""
    a = rgb_to_y(sr)[crop:-crop, crop:-crop]
    b = rgb_to_y(hr)[crop:-crop, crop:-crop]
    mse = np.mean((a - b) ** 2)
    return float(10 * np.log10(255.0**2 / mse))
