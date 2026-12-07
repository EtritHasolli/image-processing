"""Train SRCNN (9-5-5, 64/32 filters) on DIV2K Y-channel patches.

Input: Y of the cv2-bicubic-upsampled LR (LR = MATLAB-port bicubic x1/4 of the HR, uint8).
Target: Y of the HR. MSE loss, Adam, fixed seed. Logs training loss and DIV2K-valid (0801-0810)
Y-PSNR per epoch and keeps the best checkpoint by validation PSNR.
"""
# =============================================================================
# WHAT THIS FILE DOES: trains SRCNN on 33x33 patches from DIV2K and saves the best model
#   to checkpoints/srcnn_best.pth (about 43 min on an Apple M2 GPU).
# MOST IMPORTANT PARTS (for the presentation):
#   - TrainConfig: the settings (28 epochs, batch 128, learning rate 1e-3)
#   - train(): optimiser (Adam), loss (MSE), the training loop, keeping the best checkpoint
#   - validate(): measures PSNR on 10 DIV2K validation images after every epoch
#   - y_psnr(): PSNR = 10 * log10(1 / MSE) on the Y channel, 4 px border removed
# =============================================================================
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


# All training settings in one place (each can be changed from the command line)
@dataclass
class TrainConfig:
    epochs: int = 28              # 1 epoch = one pass over all 320,000 patches
    batch_size: int = 128         # patches per training step
    lr: float = 1e-3            # conv1, conv2
    lr_last_ratio: float = 0.1  # conv3 uses lr * ratio (as in the SRCNN paper)
    min_lr_ratio: float = 0.01  # cosine decay to lr * min_lr_ratio
    seed: int = SEED              # fixed seed -> reproducible run
    max_iters_per_epoch: int = 0  # >0 only for smoke tests
    log_every: int = 100
    tag: str = "srcnn"


# PSNR = 10 * log10(MAX^2 / MSE). Values are in [0, 1], so MAX = 1. Higher = closer to the HR.
def y_psnr(a: np.ndarray, b: np.ndarray, crop: int = CROP_BORDER) -> float:
    """PSNR on Y in [0, 1] scale, borders cropped (same protocol as the BSD100 evaluation)."""
    a = a[crop:-crop, crop:-crop].astype(np.float64)
    b = b[crop:-crop, crop:-crop].astype(np.float64)
    return float(10 * np.log10(1.0 / np.mean((a - b) ** 2)))


# Runs the model on the 10 validation images and returns their average PSNR
@torch.no_grad()  # no gradients: we only measure, we don't train here
def validate(model: SRCNN, val, device) -> float:
    model.eval()  # switch to evaluation mode
    scores = []
    for _, y_in, y_hr in val:
        x = torch.from_numpy(y_in)[None, None].to(device)  # add batch + channel dims: (1, 1, H, W)
        out = srcnn_forward_tiled(model, x).clamp_(0, 1).cpu().numpy()[0, 0]
        scores.append(y_psnr(out, y_hr))
    model.train()  # back to training mode
    return float(np.mean(scores))


def train(cfg: TrainConfig) -> dict:
    # ---- 1. Setup: seed, device (GPU/CPU), training patches and validation images ----
    seed_everything(cfg.seed)
    device = get_device()
    # patch bank = 320,000 pairs of 33x33 patches: x = bicubic-enlarged input, y = real HR target
    x_bank, y_bank = load_srcnn_bank()
    val = load_srcnn_val()
    n = x_bank.shape[0]
    iters = n // cfg.batch_size  # steps per epoch: 320,000 / 128 = 2,500
    if cfg.max_iters_per_epoch:
        iters = min(iters, cfg.max_iters_per_epoch)
    total = cfg.epochs * iters
    print(f"[train] device={device} patches={n} iters/epoch={iters} total_iters={total}")

    if device.type != "cpu":  # keep the float16 bank on the accelerator (avoids per-batch copies)
        x_bank, y_bank = x_bank.to(device), y_bank.to(device)
    # ---- 2. Model, optimiser, learning-rate schedule and loss ----
    # channels_last: same maths, ~28% faster convolutions on Apple MPS in our benchmark
    model = SRCNN().to(device).to(memory_format=torch.channels_last)
    # Adam optimiser with TWO learning rates: conv3 learns 10x slower (as in the SRCNN paper)
    opt = torch.optim.Adam([
        {"params": [*model.conv1.parameters(), *model.conv2.parameters()], "lr": cfg.lr},
        {"params": model.conv3.parameters(), "lr": cfg.lr * cfg.lr_last_ratio},
    ])
    # cosine schedule: the learning rate slowly goes down along a cosine curve to 1% at the end
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * it / total)))
    loss_fn = nn.MSELoss()  # MSE = mean squared pixel error between output and HR
    gen = torch.Generator().manual_seed(cfg.seed)

    # baseline to beat: PSNR of plain bicubic on the validation images (29.08 dB in our run)
    bic_psnr = float(np.mean([y_psnr(y_in, y_hr) for _, y_in, y_hr in val]))
    print(f"[train] validation bicubic Y-PSNR = {bic_psnr:.3f} dB")

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    ep_log = RESULTS / f"{cfg.tag}_train_log.csv"
    it_log = RESULTS / f"{cfg.tag}_train_iters.csv"
    ep_rows, it_rows = [], []
    best = -1.0
    t_start = time.perf_counter()
    # ---- 3. [SLIDE 7] The training loop ----
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        perm = torch.randperm(n, generator=gen).to(x_bank.device)  # shuffle the patch order
        running, count, window = 0.0, 0, []
        for i in range(iters):
            # take the next batch of 128 patches
            idx = perm[i * cfg.batch_size:(i + 1) * cfg.batch_size]
            x = x_bank[idx].float().contiguous(memory_format=torch.channels_last)
            y = y_bank[idx].float()
            loss = loss_fn(model(x), y)       # forward pass + MSE vs the real HR patch
            opt.zero_grad(set_to_none=True)   # clear the old gradients
            loss.backward()                   # backpropagation: compute new gradients
            opt.step()                        # update the weights (Adam)
            sched.step()                      # lower the learning rate a little
            # (logging only) average the loss every 100 steps for the CSV
            window.append(loss.detach())
            if len(window) == cfg.log_every or i == iters - 1:
                w = torch.stack(window).mean().item()   # one host sync per window
                running += w * len(window)
                count += len(window)
                it_rows.append({"iter": (epoch - 1) * iters + i + 1, "epoch": epoch, "loss": w})
                window = []
        sync(device)
        train_time = time.perf_counter() - t0
        # after every epoch: measure PSNR on the validation images
        val_psnr = validate(model, val, device)
        row = {"epoch": epoch, "iters": epoch * iters, "train_loss": running / count,
               "val_psnr": val_psnr, "val_psnr_bicubic": bic_psnr,
               "lr": opt.param_groups[0]["lr"], "epoch_train_s": train_time,
               "elapsed_s": time.perf_counter() - t_start}
        ep_rows.append(row)
        # [SLIDE 7] keep the best model: save only when validation PSNR improved
        improved = val_psnr > best
        if improved:
            best = val_psnr
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_psnr": val_psnr,
                        "config": asdict(cfg)}, CHECKPOINTS / f"{cfg.tag}_best.pth")
        print(f"[train] epoch {epoch:3d}/{cfg.epochs} loss={row['train_loss']:.6f} "
              f"val={val_psnr:.3f} dB (bicubic {bic_psnr:.3f}) {'*' if improved else ' '} "
              f"{train_time:.0f}s/epoch, {cfg.batch_size * iters / train_time:.0f} patches/s", flush=True)
        # write the training logs (used for the training-curve figure)
        for path, rows in ((ep_log, ep_rows), (it_log, it_rows)):
            with open(path, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
    # ---- 4. After training: save the last model and a short summary ----
    torch.save({"state_dict": model.state_dict(), "epoch": cfg.epochs, "val_psnr": ep_rows[-1]["val_psnr"],
                "config": asdict(cfg)}, CHECKPOINTS / f"{cfg.tag}_last.pth")
    del x_bank, y_bank
    summary = {"best_val_psnr": best, "best_epoch": max(ep_rows, key=lambda r: r["val_psnr"])["epoch"],
               "val_psnr_bicubic": bic_psnr, "total_time_s": time.perf_counter() - t_start,
               "device": str(device), "n_patches": n, "config": asdict(cfg)}
    (RESULTS / f"{cfg.tag}_train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# Command line: python train_srcnn.py --epochs 28 --lr 0.001 ... (one flag per TrainConfig field)
def main(argv=None):
    ap = argparse.ArgumentParser()
    for k, v in asdict(TrainConfig()).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    cfg = TrainConfig(**vars(ap.parse_args(argv)))
    print(json.dumps(train(cfg), indent=2))


if __name__ == "__main__":
    main()
