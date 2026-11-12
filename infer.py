"""Super-resolve BSD100 x4 with all six methods, save PNGs and per-image inference times.

Every method outputs uint8 RGB at HR size (clip + round to nearest).
Timing: wall-clock per image from the in-memory uint8 LR array to the in-memory uint8 SR array
(pre/post-processing and host<->device copies included, disk I/O excluded), after warm-up runs.
  * primary pass: CNNs on the accelerator (MPS/CUDA), interpolation on CPU (cv2 is CPU-only)
  * CPU pass: the three CNNs again on CPU, so all six methods also have same-device CPU timings
"""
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

INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}
CNN_METHODS = ["srcnn", "srresnet", "srgan"]


def upscale_interp(lr: np.ndarray, method: str) -> np.ndarray:
    h, w = lr.shape[:2]
    return cv2.resize(lr, (w * SCALE, h * SCALE), interpolation=INTERP[method])


class SRCNNMethod:
    """Y channel through SRCNN; Cb/Cr taken from the cv2 bicubic upsampling."""

    def __init__(self, ckpt, device):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.model = SRCNN()
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(device)
        self.device = device
        # exact halo tiling; small tiles on CPU bound the im2col buffers (see models.TiledConv2d)
        self.tile = 128 if device.type == "cpu" else 512

    @torch.no_grad()
    def __call__(self, lr):
        ycc = rgb_to_ycbcr(upscale_interp(lr, "bicubic"))
        y = torch.from_numpy((ycc[..., 0] / 255.0).astype(np.float32))[None, None].to(self.device)
        ycc[..., 0] = srcnn_forward_tiled(self.model, y, self.tile).cpu().numpy()[0, 0].astype(np.float64) * 255.0
        return to_uint8(ycbcr_to_rgb(ycc))


class SRResNetMethod:
    """Lornatang/SRGAN-PyTorch preprocessing: RGB, float32 in [0, 1], NCHW, no normalisation.
    (Their tensor_to_image truncates with astype(uint8); we round, as for every other method.)"""

    def __init__(self, weights, device):
        self.model = load_srresnet(weights, device)
        self.device = device

    @torch.no_grad()
    def __call__(self, lr):
        x = torch.from_numpy(lr.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        out = self.model(x)[0].permute(1, 2, 0).cpu().numpy()
        return to_uint8(out.astype(np.float64) * 255.0)


def build_method(method: str, device: torch.device):
    if method in INTERP:
        return (lambda lr, m=method: upscale_interp(lr, m)), torch.device("cpu")
    if method == "srcnn":
        return SRCNNMethod(CHECKPOINTS / "srcnn_best.pth", device), device
    return SRResNetMethod(pretrained_path(method), device), device


def timed_run(fn, lrs, device, warmup):
    for img in warmup:            # warm-up (kernel compilation / caches), not timed
        for _ in range(3):
            fn(img)
    outs, times = [], []
    for lr in lrs:
        sync(device)
        t0 = time.perf_counter()
        out = fn(lr)
        sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
        outs.append(out)
    return outs, times


def run_inference(protocols=("main", "provided"), methods=METHODS, cpu_timing=True) -> None:
    seed_everything()
    device = get_device()
    names = bsd100_names()
    rows = []
    for proto in protocols:
        lr_dir, out_root = PROTOCOLS[proto]["lr_dir"], PROTOCOLS[proto]["out"] / "sr_images"
        lrs = [read_rgb(lr_dir / f"{n}.png") for n in names]
        # warm up on one landscape and one portrait image (MPS kernels are shape-specific)
        warm = [next(l for l in lrs if l.shape[1] > l.shape[0]), next(l for l in lrs if l.shape[0] > l.shape[1])]
        for m in methods:
            fn, dev = build_method(m, device)
            outs, times = timed_run(fn, lrs, dev, warm)
            for n, lr, sr in zip(names, lrs, outs):
                assert sr.shape == (lr.shape[0] * SCALE, lr.shape[1] * SCALE, 3) and sr.dtype == np.uint8
                write_rgb(out_root / m / f"{n}.png", sr)
            if proto == "main":
                rows += [{"method": m, "device": dev.type, "image": n, "time_ms": t} for n, t in zip(names, times)]
            print(f"[infer:{proto}] {m:9s} on {dev.type}: {np.mean(times):8.2f} ms/image (mean)", flush=True)

            if proto == "main" and cpu_timing and m in CNN_METHODS and dev.type != "cpu":
                fn_cpu, cpu = build_method(m, torch.device("cpu"))
                outs_cpu, t_cpu = timed_run(fn_cpu, lrs, cpu, warm)
                rows += [{"method": m, "device": "cpu", "image": n, "time_ms": t} for n, t in zip(names, t_cpu)]
                diff = max(int(np.abs(a.astype(int) - b.astype(int)).max()) for a, b in zip(outs, outs_cpu))
                print(f"[infer:{proto}] {m:9s} on cpu: {np.mean(t_cpu):8.2f} ms/image (mean); "
                      f"max |{dev.type} - cpu| output diff = {diff}", flush=True)
                rows.append({"method": m, "device": f"max_abs_diff_{dev.type}_vs_cpu", "image": "*", "time_ms": diff})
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="+", default=["main", "provided"], choices=list(PROTOCOLS))
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--no-cpu-timing", action="store_true")
    a = ap.parse_args()
    run_inference(a.protocols, a.methods, not a.no_cpu_timing)
