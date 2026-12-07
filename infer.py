"""Super-resolve BSD100 x4 with all six methods, save PNGs and per-image inference times.

Every method outputs uint8 RGB at HR size (clip + round to nearest).
Timing: wall-clock per image from the in-memory uint8 LR array to the in-memory uint8 SR array
(pre/post-processing and host<->device copies included, disk I/O excluded), after warm-up runs.
  * primary pass: CNNs on the accelerator (MPS/CUDA), interpolation on CPU (cv2 is CPU-only)
  * CPU pass: the three CNNs again on CPU, so all six methods also have same-device CPU timings
"""
# =============================================================================
# WHAT THIS FILE DOES: stage 3 of the pipeline. Runs all 6 methods on the 100 BSD100 LR images,
#   saves the x4 outputs as PNGs and measures how long each image takes.
# MOST IMPORTANT PARTS (for the presentation):
#   - upscale_interp(): nearest / bilinear / bicubic with cv2.resize (no learning)
#   - SRCNNMethod: bicubic first, then SRCNN sharpens only Y; colour (Cb/Cr) stays bicubic
#   - SRResNetMethod: used for BOTH SRResNet and SRGAN (same network, different weights)
#   - build_method(): gives back ONE function per method, so one loop can run all six
#   - timed_run(): honest timing = warm-up runs first + sync() to wait for the GPU
#   - run_inference(): loops over the 2 protocols and the 6 methods, saves images + times
# =============================================================================
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # importable from anywhere (also `python -I`)

import argparse
import json
import platform
import time

import cv2
import numpy as np
import pandas as pd
import torch

from data import bsd100_names, pretrained_path
from models import SRCNN, load_srresnet, srcnn_forward_tiled
from utils import (CHECKPOINTS, METHODS, PROTOCOLS, RESULTS, SCALE, get_device, read_rgb,
                   rgb_to_ycbcr, seed_everything, sync, to_uint8, write_rgb, ycbcr_to_rgb)

# The 3 classical methods = 3 OpenCV interpolation flags (nearest: 1 pixel, bilinear: 2x2,
# bicubic: 4x4 neighbours)
INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}
CNN_METHODS = ["srcnn", "srresnet", "srgan"]  # the 3 neural networks


# Methods 1-3: enlarge the LR image 4x with a fixed formula (nothing is learned)
def upscale_interp(lr: np.ndarray, method: str) -> np.ndarray:
    h, w = lr.shape[:2]
    # cv2 wants the new size as (width, height), here 4x bigger in both directions
    return cv2.resize(lr, (w * SCALE, h * SCALE), interpolation=INTERP[method])


# Method 4: SRCNN (the network we trained ourselves)
class SRCNNMethod:
    """Y channel through SRCNN; Cb/Cr taken from the cv2 bicubic upsampling."""

    # Load the trained weights once (checkpoints/srcnn_best.pth)
    def __init__(self, ckpt, device):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.model = SRCNN()
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(device)  # eval() = inference mode, no training
        self.device = device
        # exact halo tiling; small tiles on CPU bound the im2col buffers (see models.TiledConv2d)
        self.tile = 128 if device.type == "cpu" else 512

    # Calling the object runs SRCNN on one LR image: method(lr) -> SR image
    @torch.no_grad()  # no gradients needed when we only predict
    def __call__(self, lr):
        # Step 1: bicubic x4, then convert RGB -> YCbCr (Y = brightness, Cb/Cr = colour)
        ycc = rgb_to_ycbcr(upscale_interp(lr, "bicubic"))
        # Step 2: take only Y, scale to [0, 1], shape (1, 1, H, W) = batch, channel, height, width
        y = torch.from_numpy((ycc[..., 0] / 255.0).astype(np.float32))[None, None].to(self.device)
        # Step 3: SRCNN sharpens Y and we put it back; Cb/Cr stay from bicubic
        ycc[..., 0] = srcnn_forward_tiled(self.model, y, self.tile).cpu().numpy()[0, 0].astype(np.float64) * 255.0
        # Step 4: back to RGB, round + clip to 0..255 integers
        return to_uint8(ycbcr_to_rgb(ycc))


# Methods 5 and 6: SRResNet and SRGAN (same class, only the weights file differs)
class SRResNetMethod:
    """Lornatang/SRGAN-PyTorch preprocessing: RGB, float32 in [0, 1], NCHW, no normalisation.
    (Their tensor_to_image truncates with astype(uint8); we round, as for every other method.)"""

    def __init__(self, weights, device):
        self.model = load_srresnet(weights, device)  # pretrained weights, loaded with strict=True
        self.device = device

    @torch.no_grad()
    def __call__(self, lr):
        # Input: the LR image itself (no bicubic first); HxWx3 0..255 -> 1x3xHxW in [0, 1]
        x = torch.from_numpy(lr.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        out = self.model(x)[0].permute(1, 2, 0).cpu().numpy()  # network does the x4 itself
        return to_uint8(out.astype(np.float64) * 255.0)  # we ROUND (fair: same as every method)


# [SLIDE 9] build_method(): one simple interface for all six methods.
# It returns (function, device). The function takes an LR image and returns the x4 image,
# so the rest of the code does not care which method it is.
def build_method(method: str, device: torch.device):
    if method in INTERP:
        # interpolation is OpenCV = CPU only
        return (lambda lr, m=method: upscale_interp(lr, m)), torch.device("cpu")
    if method == "srcnn":
        return SRCNNMethod(CHECKPOINTS / "srcnn_best.pth", device), device
    # "srresnet" or "srgan": pretrained_path() picks the right weights file
    return SRResNetMethod(pretrained_path(method), device), device


# [SLIDE 9] timed_run(): runs one method on all images and measures milliseconds per image
def timed_run(fn, lrs, device, warmup):
    # Warm-up: the first GPU runs are slow (setup), so run 3 times on 2 images and DON'T time it
    for img in warmup:            # warm-up (kernel compilation / caches), not timed
        for _ in range(3):
            fn(img)
    outs, times = [], []
    for lr in lrs:
        # The GPU works in the background (asynchronous). sync() waits until it is really done,
        # otherwise we would only measure the time to queue the work.
        sync(device)
        t0 = time.perf_counter()  # start the clock
        out = fn(lr)
        sync(device)              # wait for the GPU before stopping the clock
        times.append((time.perf_counter() - t0) * 1000.0)  # seconds -> milliseconds
        outs.append(out)
    return outs, times


# Main function of this stage (called by run_all.py)
def run_inference(protocols=("main", "provided"), methods=METHODS, cpu_timing=True) -> None:
    seed_everything()      # fixed random seed -> reproducible
    device = get_device()  # CUDA > MPS (Apple GPU) > CPU
    names = bsd100_names()
    rows = []
    # 2 protocols = 2 versions of the LR input:
    #   "main"     -> our MATLAB-style bicubic LR (like the papers) -> main results
    #   "provided" -> the LR files that came with BSD100 -> appendix
    for proto in protocols:
        lr_dir, out_root = PROTOCOLS[proto]["lr_dir"], PROTOCOLS[proto]["out"] / "sr_images"
        lrs = [read_rgb(lr_dir / f"{n}.png") for n in names]  # load all 100 LR images
        # warm up on one landscape and one portrait image (MPS kernels are shape-specific)
        warm = [next(l for l in lrs if l.shape[1] > l.shape[0]), next(l for l in lrs if l.shape[0] > l.shape[1])]
        # Run each of the 6 methods on all images
        for m in methods:
            fn, dev = build_method(m, device)
            outs, times = timed_run(fn, lrs, dev, warm)
            for n, lr, sr in zip(names, lrs, outs):
                # check: output must be exactly 4x bigger, 3 channels, 8-bit integers
                assert sr.shape == (lr.shape[0] * SCALE, lr.shape[1] * SCALE, 3) and sr.dtype == np.uint8
                write_rgb(out_root / m / f"{n}.png", sr)  # results/sr_images/<method>/<image>.png
            if proto == "main":
                rows += [{"method": m, "device": dev.type, "image": n, "time_ms": t} for n, t in zip(names, times)]
            print(f"[infer:{proto}] {m:9s} on {dev.type}: {np.mean(times):8.2f} ms/image (mean)", flush=True)

            # CPU timing pass: run the 3 CNNs again on the CPU, so all 6 methods can be compared
            # on the SAME device. Also checks that GPU and CPU outputs are (almost) the same.
            if proto == "main" and cpu_timing and m in CNN_METHODS and dev.type != "cpu":
                fn_cpu, cpu = build_method(m, torch.device("cpu"))
                outs_cpu, t_cpu = timed_run(fn_cpu, lrs, cpu, warm)
                rows += [{"method": m, "device": "cpu", "image": n, "time_ms": t} for n, t in zip(names, t_cpu)]
                diff = max(int(np.abs(a.astype(int) - b.astype(int)).max()) for a, b in zip(outs, outs_cpu))
                print(f"[infer:{proto}] {m:9s} on cpu: {np.mean(t_cpu):8.2f} ms/image (mean); "
                      f"max |{dev.type} - cpu| output diff = {diff}", flush=True)
                rows.append({"method": m, "device": f"max_abs_diff_{dev.type}_vs_cpu", "image": "*", "time_ms": diff})
    # Save the timings (results/runtime_per_image.csv) and info about the machine
    if rows:
        df = pd.DataFrame(rows)
        diffs = df[df.device.str.startswith("max_abs_diff")]
        df[~df.device.str.startswith("max_abs_diff")].to_csv(RESULTS / "runtime_per_image.csv", index=False)
        env = {"accelerator": device.type, "platform": platform.platform(), "processor": platform.processor(),
               "torch": torch.__version__, "opencv": cv2.__version__,
               "torch_cpu_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads(),
               "warmup": "3 runs on one landscape + one portrait image per method/device",
               "max_abs_output_diff_accelerator_vs_cpu": {r.method: int(r.time_ms) for r in diffs.itertuples()}}
        (RESULTS / "runtime_env.json").write_text(json.dumps(env, indent=2))


# Run this file on its own: python infer.py
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="+", default=["main", "provided"], choices=list(PROTOCOLS))
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--no-cpu-timing", action="store_true")
    a = ap.parse_args()
    run_inference(a.protocols, a.methods, not a.no_cpu_timing)
