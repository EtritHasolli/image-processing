"""Train SRCNN (9-5-5, 64/32 filters) on DIV2K Y-channel patches.

Input: Y of the cv2-bicubic-upsampled LR (LR = MATLAB-port bicubic x1/4 of the HR, uint8).
Target: Y of the HR. MSE loss, Adam, fixed seed. Logs training loss and DIV2K-valid (0801-0810)
Y-PSNR per epoch and keeps the best checkpoint by validation PSNR.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # importable from anywhere (also `python -I`)

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from data import load_srcnn_bank, load_srcnn_val
from models import SRCNN, srcnn_forward_tiled
from utils import CHECKPOINTS, CROP_BORDER, RESULTS, SEED, get_device, seed_everything, sync


@dataclass
class TrainConfig:
    epochs: int = 28
    batch_size: int = 128
    lr: float = 1e-3            # conv1, conv2
    lr_last_ratio: float = 0.1  # conv3 uses lr * ratio (as in the SRCNN paper)
    min_lr_ratio: float = 0.01  # cosine decay to lr * min_lr_ratio
    seed: int = SEED
    max_iters_per_epoch: int = 0  # >0 only for smoke tests
    log_every: int = 100
    tag: str = "srcnn"


def y_psnr(a: np.ndarray, b: np.ndarray, crop: int = CROP_BORDER) -> float:
    """PSNR on Y in [0, 1] scale, borders cropped (same protocol as the BSD100 evaluation)."""
    a = a[crop:-crop, crop:-crop].astype(np.float64)
    b = b[crop:-crop, crop:-crop].astype(np.float64)
    return float(10 * np.log10(1.0 / np.mean((a - b) ** 2)))


@torch.no_grad()
def validate(model: SRCNN, val, device) -> float:
    model.eval()
    scores = []
    for _, y_in, y_hr in val:
        x = torch.from_numpy(y_in)[None, None].to(device)
        out = srcnn_forward_tiled(model, x).clamp_(0, 1).cpu().numpy()[0, 0]
        scores.append(y_psnr(out, y_hr))
    model.train()
    return float(np.mean(scores))


def train(cfg: TrainConfig) -> dict:
    seed_everything(cfg.seed)
    device = get_device()
    x_bank, y_bank = load_srcnn_bank()
    val = load_srcnn_val()
    n = x_bank.shape[0]
    iters = n // cfg.batch_size
    if cfg.max_iters_per_epoch:
        iters = min(iters, cfg.max_iters_per_epoch)
    total = cfg.epochs * iters
    print(f"[train] device={device} patches={n} iters/epoch={iters} total_iters={total}")

    if device.type != "cpu":  # keep the float16 bank on the accelerator (avoids per-batch copies)
        x_bank, y_bank = x_bank.to(device), y_bank.to(device)
    # channels_last: same maths, ~28% faster convolutions on Apple MPS in our benchmark
    model = SRCNN().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam([
        {"params": [*model.conv1.parameters(), *model.conv2.parameters()], "lr": cfg.lr},
        {"params": model.conv3.parameters(), "lr": cfg.lr * cfg.lr_last_ratio},
    ])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * it / total)))
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(cfg.seed)

    bic_psnr = float(np.mean([y_psnr(y_in, y_hr) for _, y_in, y_hr in val]))
    print(f"[train] validation bicubic Y-PSNR = {bic_psnr:.3f} dB")

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    ep_log = RESULTS / f"{cfg.tag}_train_log.csv"
    it_log = RESULTS / f"{cfg.tag}_train_iters.csv"
    ep_rows, it_rows = [], []
    best = -1.0
    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        perm = torch.randperm(n, generator=gen).to(x_bank.device)
        running, count, window = 0.0, 0, []
        for i in range(iters):
            idx = perm[i * cfg.batch_size:(i + 1) * cfg.batch_size]
            x = x_bank[idx].float().contiguous(memory_format=torch.channels_last)
            y = y_bank[idx].float()
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            window.append(loss.detach())
            if len(window) == cfg.log_every or i == iters - 1:
                w = torch.stack(window).mean().item()   # one host sync per window
                running += w * len(window)
                count += len(window)
                it_rows.append({"iter": (epoch - 1) * iters + i + 1, "epoch": epoch, "loss": w})
                window = []
        sync(device)
        train_time = time.perf_counter() - t0
        val_psnr = validate(model, val, device)
        row = {"epoch": epoch, "iters": epoch * iters, "train_loss": running / count,
               "val_psnr": val_psnr, "val_psnr_bicubic": bic_psnr,
               "lr": opt.param_groups[0]["lr"], "epoch_train_s": train_time,
               "elapsed_s": time.perf_counter() - t_start}
        ep_rows.append(row)
        improved = val_psnr > best
        if improved:
            best = val_psnr
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_psnr": val_psnr,
                        "config": asdict(cfg)}, CHECKPOINTS / f"{cfg.tag}_best.pth")
        print(f"[train] epoch {epoch:3d}/{cfg.epochs} loss={row['train_loss']:.6f} "
              f"val={val_psnr:.3f} dB (bicubic {bic_psnr:.3f}) {'*' if improved else ' '} "
              f"{train_time:.0f}s/epoch, {cfg.batch_size * iters / train_time:.0f} patches/s", flush=True)
        for path, rows in ((ep_log, ep_rows), (it_log, it_rows)):
            with open(path, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
    torch.save({"state_dict": model.state_dict(), "epoch": cfg.epochs, "val_psnr": ep_rows[-1]["val_psnr"],
                "config": asdict(cfg)}, CHECKPOINTS / f"{cfg.tag}_last.pth")
    del x_bank, y_bank
    summary = {"best_val_psnr": best, "best_epoch": max(ep_rows, key=lambda r: r["val_psnr"])["epoch"],
               "val_psnr_bicubic": bic_psnr, "total_time_s": time.perf_counter() - t_start,
               "device": str(device), "n_patches": n, "config": asdict(cfg)}
    (RESULTS / f"{cfg.tag}_train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k, v in asdict(TrainConfig()).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    cfg = TrainConfig(**vars(ap.parse_args(argv)))
    print(json.dumps(train(cfg), indent=2))


if __name__ == "__main__":
    main()
