"""Figures (300 dpi PNG): visual comparison grids, PSNR-vs-NIQE (perception-distortion) scatter,
SRCNN training curves, runtime bar chart."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # importable from anywhere (also `python -I`)

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from utils import (BSD100_HR, BSD100_LR_MATLAB, FIGURES, METHOD_LABELS, METHODS, RESULTS, SCALE,
                   SR_DIR, read_rgb)

DPI = 300
# Colour = method family (validated categorical slots 1-3); marker/hatch = secondary encoding.
FAMILY = {"nearest": "interp", "bilinear": "interp", "bicubic": "interp",
          "srcnn": "cnn", "srresnet": "cnn", "srgan": "gan"}
FAMILY_COLOR = {"interp": "#2a78d6", "cnn": "#eb6834", "gan": "#1baf7a"}
FAMILY_LABEL = {"interp": "Interpolation", "cnn": "CNN, MSE loss", "gan": "GAN (perceptual + adversarial loss)"}
MARKER = {"nearest": "s", "bilinear": "^", "bicubic": "o", "srcnn": "D", "srresnet": "o", "srgan": "o"}
INK, INK2, GRID, BOX = "#0b0b0b", "#52514e", "#e4e3df", "#e34948"

# Comparison crops: (BSD100 image, (x, y, size) of a square box in HR pixel coordinates, what it shows).
# Chosen by inspecting the HR images for text, fine texture and sharp edges (see README).
CROPS: list[tuple[str, tuple[int, int, int], str]] = [
    ("21077", (192, 160, 80), "text and digits (\"Firestone\", \"96\") on a race car"),
    ("253027", (168, 72, 80), "high-frequency zebra stripes"),
    ("223061", (200, 120, 80), "sharp straight edges of a glass-and-steel lattice"),
    ("108005", (184, 100, 80), "fine fur texture and whiskers"),
]

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": DPI, "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
})


def _save(fig, name):
    """Save to figures/<name>, or to `name` itself if it is an absolute path."""
    from pathlib import Path
    path = Path(name) if Path(name).is_absolute() else FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[figures] {path}")


# ----------------------------------------------------------------------------- comparison grids
def grid_figure(full: np.ndarray, box: tuple[int, int, int], panels: list, full_title: str,
                suptitle: str, out):
    """Full image with a marked box (left) + zoomed crops of that box in two rows (right).
    panels: list of (title, crop, subtitle); crops are shown with nearest-neighbour display."""
    x, y, s = box
    h, w = full.shape[:2]
    ncol = int(np.ceil(len(panels) / 2))
    full_w = 2.0 * w / h          # full image spans two crop rows (crop cell = 1 unit)
    fig = plt.figure(figsize=(1.75 * (full_w + ncol + 0.15), 1.75 * 2.35))
    gs = fig.add_gridspec(2, ncol + 1, width_ratios=[full_w] + [1] * ncol, wspace=0.06, hspace=0.32)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(full)
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), s, s, fill=False, ec="white", lw=2.6))
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), s, s, fill=False, ec=BOX, lw=1.4))
    ax.set_title(full_title, fontsize=9)
    ax.axis("off")
    for i, (title, crop, sub) in enumerate(panels):
        a = fig.add_subplot(gs[i // ncol, 1 + i % ncol])
        a.imshow(crop, interpolation="nearest")
        a.set_title(title, fontsize=8.5, pad=3)
        if sub:
            a.text(0.5, -0.03, sub, transform=a.transAxes, ha="center", va="top", fontsize=7, color=INK2)
        a.set_xticks([]), a.set_yticks([])
        a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(True), sp.set_color(GRID)
    fig.suptitle(suptitle, fontsize=8.5, color=INK2, y=0.995)
    _save(fig, out)


def comparison_grid(name: str, box: tuple[int, int, int], note: str, per_image: pd.DataFrame, idx: int):
    x, y, s = box
    hr = read_rgb(BSD100_HR / f"{name}.png")
    lr = read_rgb(BSD100_LR_MATLAB / f"{name}.png")
    assert x % SCALE == 0 and y % SCALE == 0 and s % SCALE == 0, "box must align with the LR grid"
    assert x + s <= hr.shape[1] and y + s <= hr.shape[0]
    m = per_image[per_image.image == name].set_index("method")
    panels = [("LR input (shown ×4, nearest)", lr[y // 4:(y + s) // 4, x // 4:(x + s) // 4], "")]
    for meth in METHODS:
        crop = read_rgb(SR_DIR / meth / f"{name}.png")[y:y + s, x:x + s]
        panels.append((METHOD_LABELS[meth], crop,
                       f"{m.loc[meth, 'psnr']:.2f} dB · NIQE {m.loc[meth, 'niqe']:.2f}"))
    panels.append(("HR (ground truth)", hr[y:y + s, x:x + s], f"NIQE {m.loc['hr', 'niqe']:.2f}"))
    h, w = hr.shape[:2]
    grid_figure(hr, box, panels, f"BSD100 {name} (HR, {w}×{h})",
                f"×4 super-resolution, {note}  (box {s}×{s} px at x={x}, y={y}; "
                "labels: full-image Y-PSNR · NIQE)", f"comparison_{idx}_{name}.png")


# ----------------------------------------------------------------------------- scatter
def perception_distortion(summary: pd.DataFrame):
    g = {(r.method, r.metric): r.mean for r in summary.itertuples()}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    # label placement per method: (dx, dy in points, ha, va)
    place = {"nearest": (9, 0, "left", "center"), "bilinear": (9, 0, "left", "center"),
             "bicubic": (-9, 0, "right", "center"), "srcnn": (0, -11, "center", "top"),
             "srresnet": (0, 11, "center", "bottom"), "srgan": (0, 11, "center", "bottom")}
    for m in METHODS:
        px, ny = g[(m, "psnr")], g[(m, "niqe")]
        c = FAMILY_COLOR[FAMILY[m]]
        ax.scatter(px, ny, s=70, marker=MARKER[m], color=c, edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy, ha, va = place[m]
        ax.annotate(f"{METHOD_LABELS[m]}\n{px:.2f} dB, {ny:.2f}", (px, ny), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.5, color=INK, ha=ha, va=va)
    xs = [g[(m, "psnr")] for m in METHODS]
    ys = [g[(m, "niqe")] for m in METHODS] + [g[("hr", "niqe")]]
    ax.set_xlim(min(xs) - 0.9, max(xs) + 0.7)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.8)
    hr_niqe = g[("hr", "niqe")]
    ax.axhline(hr_niqe, color=INK2, lw=1, ls="--", zorder=1)
    ax.text(ax.get_xlim()[1], hr_niqe, f"HR ground truth NIQE = {hr_niqe:.2f} ", va="bottom",
            ha="right", fontsize=7.5, color=INK2)
    ax.set_xlabel("PSNR on Y (dB)  →  less distortion")
    ax.set_ylabel("NIQE  ↓  more natural-looking")
    ax.set_title("Perception–distortion trade-off, BSD100 ×4 (means over 100 images)", fontsize=9.5, pad=8)
    handles = [Line2D([], [], ls="", marker="o", color=FAMILY_COLOR[f], label=FAMILY_LABEL[f], markersize=7)
               for f in ("interp", "cnn", "gan")]
    ax.legend(handles=handles, loc="upper right", fontsize=7.5)
    _save(fig, "psnr_vs_niqe.png")


# ----------------------------------------------------------------------------- training curves
def training_curves():
    ep = pd.read_csv(RESULTS / "srcnn_train_log.csv")
    it = pd.read_csv(RESULTS / "srcnn_train_iters.csv")
    iters_per_epoch = int(ep.iters.iloc[0])
    c = FAMILY_COLOR["cnn"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    a1.plot(it["iter"] / iters_per_epoch, it["loss"], color=c, lw=0.8, alpha=0.45,
            label="mean over 100 iterations")
    a1.plot(ep.epoch, ep.train_loss, color=c, lw=2, marker="o", ms=4, label="epoch mean")
    a1.set_yscale("log")
    a1.set_xlabel("epoch")
    a1.set_ylabel("training MSE (Y in [0, 1])")
    a1.set_title("SRCNN training loss", fontsize=9.5)
    a1.legend(fontsize=7.5)
    a2.plot(ep.epoch, ep.val_psnr, color=c, lw=2, marker="o", ms=4, label="SRCNN")
    a2.axhline(ep.val_psnr_bicubic.iloc[0], color=FAMILY_COLOR["interp"], lw=1.2, ls="--",
               label=f"bicubic input ({ep.val_psnr_bicubic.iloc[0]:.2f} dB)")
    b = ep.loc[ep.val_psnr.idxmax()]
    a2.scatter([b.epoch], [b.val_psnr], s=110, facecolor="none", edgecolor=INK, lw=1.2, zorder=4)
    a2.annotate(f"best: epoch {int(b.epoch)}, {b.val_psnr:.3f} dB", (b.epoch, b.val_psnr),
                xytext=(0, 9), textcoords="offset points", ha="right", va="bottom", fontsize=7.5)
    lo = min(ep.val_psnr.min(), ep.val_psnr_bicubic.iloc[0])
    a2.set_ylim(lo - 0.1, ep.val_psnr.max() + 0.15)
    a2.set_xlabel("epoch")
    a2.set_ylabel("Y-PSNR (dB)")
    a2.set_title("Validation PSNR (DIV2K 0801–0810, ×4)", fontsize=9.5)
    a2.legend(fontsize=7.5, loc="center right")
    for a in (a1, a2):
        a.set_xlim(0, ep.epoch.max() + 0.5)
    fig.tight_layout()
    _save(fig, "srcnn_training_curves.png")


# ----------------------------------------------------------------------------- runtime
def runtime_chart():
    rt = pd.read_csv(RESULTS / "runtime_per_image.csv", dtype={"image": str})
    env = json.loads((RESULTS / "runtime_env.json").read_text())
    acc = env["accelerator"]
    stats = rt.groupby(["method", "device"]).time_ms.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    order = METHODS[::-1]
    h = 0.36
    for i, m in enumerate(order):
        for j, (dev, hatch) in enumerate((("cpu", None), (acc, "////"))):
            row = stats[(stats.method == m) & (stats.device == dev)]
            if row.empty:
                continue
            v = float(row["mean"].iloc[0])
            yy = i + (h / 2 + 0.02 if j == 0 else -h / 2 - 0.02)
            ax.barh(yy, v, height=h, color=FAMILY_COLOR[FAMILY[m]], hatch=hatch, edgecolor="white",
                    linewidth=0.8)
            ax.text(v * 1.12, yy, f"{v:.3g} ms", va="center", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_yticks(range(len(order)), [METHOD_LABELS[m] for m in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean time per image (ms, log scale) — 120×80 → 480×320, warm-up excluded")
    ax.set_title("Inference time per BSD100 image", fontsize=9.5)
    xmax = stats["mean"].max()
    ax.set_xlim(stats["mean"].min() / 2, xmax * 6)
    handles = [Patch(facecolor="#9a9994", edgecolor="white", label="CPU (all methods)"),
               Patch(facecolor="#9a9994", edgecolor="white", hatch="////",
                     label=f"{acc.upper()} (Apple GPU; CNNs only)")]
    handles += [Patch(color=FAMILY_COLOR[f], label=FAMILY_LABEL[f]) for f in ("interp", "cnn", "gan")]
    ax.legend(handles=handles, fontsize=7, loc="upper right")  # empty region above the CNN bars
    fig.tight_layout()
    _save(fig, "runtime.png")


def make_all():
    per_image = pd.read_csv(RESULTS / "metrics_per_image.csv", dtype={"image": str})
    summary = pd.read_csv(RESULTS / "metrics_summary.csv")
    for i, (name, box, note) in enumerate(CROPS, 1):
        comparison_grid(name, box, note, per_image, i)
    perception_distortion(summary)
    training_curves()
    runtime_chart()


if __name__ == "__main__":
    make_all()
