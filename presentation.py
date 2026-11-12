"""Presentation-ready visuals (large type, 300 dpi) -> figures/presentation/.

All numbers are computed from results/*.csv of the reported run; nothing is typed in by hand.
  before_after_<img>.png        input -> SRResNet / SRGAN -> original, full images
  zoom_strip_<img>.png          one row of zoomed crops: input, bicubic, SRCNN, SRResNet, SRGAN, original
  fidelity_gain_vs_bicubic.png  mean PSNR / SSIM change relative to bicubic (+ per-image win counts)
  no_reference_metrics.png      NIQE / PIQE / BRISQUE per method with the HR reference line
  srgan_vs_srresnet_per_image.png  per-image trade-off of the key pair
  srcnn_gain_histogram.png      per-image PSNR gain of SRCNN over its bicubic input
  protocol_sensitivity.png      PSNR lost when the archive's (misaligned) LR is used
  results_table.png             the summary table as an image
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # importable from anywhere (also `python -I`)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures import BOX, CROPS, FAMILY, FAMILY_COLOR, FAMILY_LABEL, GRID, INK, INK2, _save
from utils import (BSD100_HR, BSD100_LR_MATLAB, METHOD_LABELS, METHODS, PROTOCOLS, RESULTS, SR_DIR,
                   read_rgb)

OUT = "presentation"
SLIDE = {"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14, "xtick.labelsize": 13,
         "ytick.labelsize": 13, "legend.fontsize": 12, "axes.titlepad": 10}


def _per_image(proto="main") -> pd.DataFrame:
    return pd.read_csv(PROTOCOLS[proto]["out"] / "metrics_per_image.csv", dtype={"image": str})


def _pivot(df, metric):
    return df.pivot(index="image", columns="method", values=metric)


def _clean(ax):
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


# ----------------------------------------------------------------------------- images
def before_after(name: str, per_image: pd.DataFrame, out_dir=OUT):
    m = per_image[per_image.image == name].set_index("method")
    lr = read_rgb(BSD100_LR_MATLAB / f"{name}.png")
    hr = read_rgb(BSD100_HR / f"{name}.png")
    panels = [
        (f"Low-resolution input\n{lr.shape[1]}×{lr.shape[0]} px", lr, "what the methods receive"),
        ("SRResNet ×4\n(trained with MSE loss)", read_rgb(SR_DIR / "srresnet" / f"{name}.png"),
         f"PSNR {m.loc['srresnet', 'psnr']:.2f} dB · NIQE {m.loc['srresnet', 'niqe']:.2f}"),
        ("SRGAN ×4\n(trained with GAN loss)", read_rgb(SR_DIR / "srgan" / f"{name}.png"),
         f"PSNR {m.loc['srgan', 'psnr']:.2f} dB · NIQE {m.loc['srgan', 'niqe']:.2f}"),
        (f"Original\n{hr.shape[1]}×{hr.shape[0]} px", hr, f"NIQE {m.loc['hr', 'niqe']:.2f}"),
    ]
    _image_row(panels, f"{out_dir}/before_after_{name}.png")


def _image_row(panels, out, width=14.0):
    h, w = panels[-1][1].shape[:2]
    n = len(panels)
    with plt.rc_context(SLIDE):
        fig, axes = plt.subplots(1, n, figsize=(width, width / n * h / w + 1.3))
        for ax, (title, img, sub) in zip(axes, panels):
            ax.imshow(img, interpolation="nearest", extent=(0, w, h, 0))  # LR shown at the same size
            ax.set_title(title, fontsize=13)
            ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha="center", va="top", fontsize=11, color=INK2)
            _clean(ax)
        fig.subplots_adjust(wspace=0.04)
        _save(fig, out)


def zoom_strip(name: str, box, per_image: pd.DataFrame, out_dir=OUT):
    x, y, s = box
    m = per_image[per_image.image == name].set_index("method")
    lr = read_rgb(BSD100_LR_MATLAB / f"{name}.png")
    hr = read_rgb(BSD100_HR / f"{name}.png")
    panels = [("Input", lr[y // 4:(y + s) // 4, x // 4:(x + s) // 4], "low-res")]
    for meth in ["bicubic", "srcnn", "srresnet", "srgan"]:
        panels.append((METHOD_LABELS[meth], read_rgb(SR_DIR / meth / f"{name}.png")[y:y + s, x:x + s],
                       f"{m.loc[meth, 'psnr']:.2f} dB"))
    panels.append(("Original", hr[y:y + s, x:x + s], "ground truth"))
    with plt.rc_context(SLIDE):
        fig, axes = plt.subplots(1, len(panels), figsize=(14, 3.1))
        for ax, (title, crop, sub) in zip(axes, panels):
            ax.imshow(crop, interpolation="nearest", extent=(0, s, s, 0))
            ax.set_title(title, fontsize=14)
            ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha="center", va="top", fontsize=12, color=INK2)
            _clean(ax)
        fig.subplots_adjust(wspace=0.05)
        _save(fig, f"{out_dir}/zoom_strip_{name}.png")


# ----------------------------------------------------------------------------- charts
def fidelity_gain(per_image: pd.DataFrame):
    order = ["nearest", "bilinear", "srcnn", "srresnet", "srgan"]
    with plt.rc_context(SLIDE):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        for ax, metric, unit, fmt in ((axes[0], "psnr", "dB", "{:+.2f}"), (axes[1], "ssim", "", "{:+.3f}")):
            p = _pivot(per_image, metric)
            d = {k: (p[k] - p["bicubic"]) for k in order}
            ys = np.arange(len(order))[::-1]
            vals = [d[k].mean() for k in order]
            ax.barh(ys, vals, height=0.6, color=[FAMILY_COLOR[FAMILY[k]] for k in order], edgecolor="white")
            ax.axvline(0, color=INK, lw=1)
            span = max(abs(v) for v in vals)
            for yy, k, v in zip(ys, order, vals):
                wins = int((d[k] > 0).sum())
                # labels always sit right of the bar end (or of zero for negative bars)
                ax.text(max(v, 0) + 0.04 * span, yy,
                        f"{fmt.format(v)} {unit}".strip() + f"   (better on {wins}/100)",
                        va="center", ha="left", fontsize=11, color=INK)
            ax.set_yticks(ys, [METHOD_LABELS[k] for k in order])
            ax.set_xlim(-span * 1.15, span * 2.9)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel(f"mean change vs. bicubic{' (' + unit + ')' if unit else ''}  →  better")
            ax.set_title(f"{metric.upper()} relative to bicubic interpolation")
        fig.suptitle("Fidelity to the original (BSD100 ×4, 100 images; per-image wins in brackets)",
                     fontsize=13, color=INK2, y=1.02)
        fig.tight_layout()
        _save(fig, f"{OUT}/fidelity_gain_vs_bicubic.png")


def no_reference(per_image: pd.DataFrame):
    with plt.rc_context(SLIDE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        for ax, metric in zip(axes, ["niqe", "piqe", "brisque"]):
            p = _pivot(per_image, metric)
            vals = [p[k].mean() for k in METHODS]
            xs = np.arange(len(METHODS))
            ax.bar(xs, vals, width=0.68, color=[FAMILY_COLOR[FAMILY[k]] for k in METHODS], edgecolor="white")
            hr = p["hr"].mean()
            ax.axhline(hr, color=INK2, ls="--", lw=1.4, zorder=1)
            for xx, v in zip(xs, vals):
                ax.text(xx, v + max(vals) * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=11,
                        color=INK, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            ax.set_xticks(xs, [METHOD_LABELS[k] for k in METHODS], rotation=35, ha="right")
            ax.grid(axis="x", visible=False)
            ax.set_ylim(0, max(vals + [hr]) * 1.18)
            ax.set_title(f"{metric.upper()}  (lower = better; HR = {hr:.2f})")
        handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in ("interp", "cnn", "gan")]
        handles.append(plt.Line2D([], [], color=INK2, ls="--", lw=1.4))
        fig.legend(handles, [FAMILY_LABEL[f] for f in ("interp", "cnn", "gan")] + ["real HR images (reference)"],
                   loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), frameon=False)
        fig.suptitle("No-reference quality scores (BSD100 ×4, means over 100 images)", fontsize=13,
                     color=INK2, y=1.02)
        fig.tight_layout()
        _save(fig, f"{OUT}/no_reference_metrics.png")


def srgan_vs_srresnet(per_image: pd.DataFrame):
    P, N = _pivot(per_image, "psnr"), _pivot(per_image, "niqe")
    dx, dy = P["srgan"] - P["srresnet"], N["srgan"] - N["srresnet"]
    with plt.rc_context(SLIDE):
        fig, ax = plt.subplots(figsize=(8.5, 6))
        ax.scatter(dx, dy, s=46, color=FAMILY_COLOR["gan"], edgecolor="white", linewidth=1.2, zorder=3)
        ax.axhline(0, color=INK, lw=1)
        ax.axvline(0, color=INK, lw=1)
        lo_x, lo_y = min(dx.min(), -0.2) * 1.1, min(dy.min(), -0.2) * 1.1
        ax.set_xlim(lo_x, -lo_x * 0.35)
        ax.set_ylim(lo_y, -lo_y * 0.35)
        ax.text(0.03, 0.04, f"SRGAN less faithful (lower PSNR) on {int((dx < 0).sum())}/100 images\n"
                            f"SRGAN more natural (lower NIQE) on {int((dy < 0).sum())}/100 images",
                transform=ax.transAxes, fontsize=12, color=INK, va="bottom")
        ax.set_xlabel("PSNR(SRGAN) − PSNR(SRResNet)  [dB]")
        ax.set_ylabel("NIQE(SRGAN) − NIQE(SRResNet)")
        ax.set_title("Same network, different loss: the trade-off holds on every image\n"
                     "(one dot per BSD100 image)")
        _save(fig, f"{OUT}/srgan_vs_srresnet_per_image.png")


def srcnn_gain_hist(per_image: pd.DataFrame):
    P = _pivot(per_image, "psnr")
    d = P["srcnn"] - P["bicubic"]
    with plt.rc_context(SLIDE):
        fig, ax = plt.subplots(figsize=(9, 5))
        bins = np.arange(np.floor(min(d.min(), 0) * 10) / 10, np.ceil(d.max() * 10) / 10 + 0.1, 0.1)
        ax.hist(d, bins=bins, color=FAMILY_COLOR["cnn"], edgecolor="white", linewidth=1.5)
        ax.axvline(0, color=INK, lw=1)
        ax.axvline(d.mean(), color=INK2, ls="--", lw=1.4)
        ax.text(d.mean(), ax.get_ylim()[1] * 0.97, f"  mean +{d.mean():.2f} dB", va="top", fontsize=12, color=INK2)
        ax.text(0.97, 0.75, f"SRCNN beats its own bicubic input\non {int((d > 0).sum())}/100 images "
                            f"(range {d.min():+.2f} to {d.max():+.2f} dB)",
                transform=ax.transAxes, ha="right", fontsize=12, color=INK)
        ax.set_xlabel("PSNR(SRCNN) − PSNR(bicubic) per image  [dB]")
        ax.set_ylabel("number of images")
        ax.grid(axis="x", visible=False)
        ax.set_title("Our trained SRCNN vs. bicubic interpolation (BSD100 ×4)")
        _save(fig, f"{OUT}/srcnn_gain_histogram.png")


def protocol_sensitivity():
    pm = _pivot(_per_image("main"), "psnr")
    pp = _pivot(_per_image("provided"), "psnr")
    drops = {k: (pm[k] - pp[k]).mean() for k in METHODS}
    with plt.rc_context(SLIDE):
        fig, ax = plt.subplots(figsize=(10, 5))
        ys = np.arange(len(METHODS))[::-1]
        ax.barh(ys, [drops[k] for k in METHODS], height=0.6,
                color=[FAMILY_COLOR[FAMILY[k]] for k in METHODS], edgecolor="white")
        for yy, k in zip(ys, METHODS):
            ax.text(drops[k] + 0.02, yy, f"−{drops[k]:.2f} dB", va="center", fontsize=12, color=INK)
        ax.set_yticks(ys, [METHOD_LABELS[k] for k in METHODS])
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(drops.values()) * 1.25)
        ax.set_xlabel("PSNR lost when using the archive's LR images instead of MATLAB-bicubic LR  [dB]")
        ax.set_title("A ~1 px misalignment in the test data hurts the sharpest methods most")
        _save(fig, f"{OUT}/protocol_sensitivity.png")


def results_table():
    s = pd.read_csv(RESULTS / "metrics_summary.csv")
    g = {(r.method, r.metric): r.mean for r in s.itertuples()}
    cols = [("psnr", "PSNR ↑\n(dB)", "{:.2f}", True), ("ssim", "SSIM ↑", "{:.3f}", True),
            ("niqe", "NIQE ↓", "{:.2f}", False), ("piqe", "PIQE ↓", "{:.1f}", False),
            ("brisque", "BRISQUE ↓", "{:.1f}", False), ("time_ms_mps", "GPU time ↓\n(ms/img)", "{:.1f}", False),
            ("time_ms_cpu", "CPU time ↓\n(ms/img)", "{:.3g}", False)]
    rows = METHODS + ["hr"]
    cells, best = [], {}
    for k, _, _, hib in cols:
        v = {m: g[(m, k)] for m in METHODS if (m, k) in g}
        best[k] = (max if hib else min)(v, key=v.get)
    for m in rows:
        cells.append([fmt.format(g[(m, k)]) if (m, k) in g else "—" for k, _, fmt, _ in cols])
    with plt.rc_context(SLIDE):
        fig, ax = plt.subplots(figsize=(13, 4.4))
        ax.axis("off")
        tb = ax.table(cellText=cells, rowLabels=[("Original (HR)" if m == "hr" else METHOD_LABELS[m]) for m in rows],
                      colLabels=[c[1] for c in cols], cellLoc="center", rowLoc="right", loc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(13)
        tb.scale(1, 2.1)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.set_text_props(weight="bold", color=INK)
                cell.set_height(cell.get_height() * 1.35)
            elif c >= 0:
                m, k = rows[r - 1], cols[c][0]
                if m != "hr" and best[k] == m:
                    cell.set_text_props(weight="bold")
                    cell.set_facecolor("#eaf2fc")
                if m == "hr":
                    cell.set_text_props(color=INK2, style="italic")
            if c == -1 and r > 0:
                fam = FAMILY.get(rows[r - 1])
                cell.set_text_props(color=FAMILY_COLOR[fam] if fam else INK2, weight="bold")
        ax.set_title("BSD100 ×4 results (means over 100 images; best per column highlighted)", fontsize=14)
        _save(fig, f"{OUT}/results_table.png")


def interpolation_explainer():
    """Top: the 1-D kernels cv2 uses. Bottom: cv2.resize x4 of a 12-pixel step edge (actual output)."""
    import cv2

    def keys(x, a):  # Keys cubic convolution kernel; OpenCV INTER_CUBIC uses a = -0.75
        ax_ = np.abs(x)
        return np.where(ax_ <= 1, (a + 2) * ax_ ** 3 - (a + 3) * ax_ ** 2 + 1,
                        np.where(ax_ < 2, a * ax_ ** 3 - 5 * a * ax_ ** 2 + 8 * a * ax_ - 4 * a, 0.0))

    x = np.linspace(-2.5, 2.5, 2001)
    kernels = [("Nearest", np.where(np.abs(x) <= 0.5, 1.0, 0.0), "copies the closest pixel", cv2.INTER_NEAREST),
               ("Bilinear", np.clip(1 - np.abs(x), 0, None), "weights 2 neighbours per axis", cv2.INTER_LINEAR),
               ("Bicubic", keys(x, -0.75), "weights 4 neighbours per axis", cv2.INTER_CUBIC)]
    lr = np.array([[0.2] * 6 + [0.8] * 6], np.float32)       # one image row containing a sharp edge
    pos_lr = np.arange(lr.shape[1])
    pos_hr = (np.arange(lr.shape[1] * 4) + 0.5) / 4 - 0.5     # output pixel centres in input-pixel units
    c = FAMILY_COLOR["interp"]
    with plt.rc_context(SLIDE):
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
        for j, (name, k, desc, flag) in enumerate(kernels):
            a = axes[0, j]
            a.plot(x, k, color=c, lw=2.5)
            a.axhline(0, color=INK2, lw=0.8)
            a.set_ylim(-0.25, 1.15)
            a.set_title(f"{name}: {desc}")
            a.set_xlabel("distance to the input pixel (pixels)")
            if j == 0:
                a.set_ylabel("weight")
            b = axes[1, j]
            out = cv2.resize(lr, (lr.shape[1] * 4, 1), interpolation=flag)[0]
            b.plot(pos_hr, out, color=c, lw=2.2, marker="o", ms=3.5, label="×4 output pixels")
            b.scatter(pos_lr, lr[0], s=70, color=INK, zorder=3, label="input pixels")
            b.set_ylim(0.05, 0.95)
            b.set_xlabel("position (input pixels)")
            if j == 0:
                b.set_ylabel("brightness")
                b.legend(loc="upper left", fontsize=11)
            note = {"Nearest": "hard step (blocky)", "Bilinear": "linear ramp (soft)",
                    "Bicubic": f"slightly steeper + overshoot ({out.min():.2f}–{out.max():.2f})"}[name]
            b.set_title(f"{name}: {note}", fontsize=13)
        fig.tight_layout()
        _save(fig, f"{OUT}/interpolation_explained.png")


def make_all():
    interpolation_explainer()
    df = _per_image("main")
    for name, box, _ in CROPS:
        before_after(name, df)
        zoom_strip(name, box, df)
    fidelity_gain(df)
    no_reference(df)
    srgan_vs_srresnet(df)
    srcnn_gain_hist(df)
    if (PROTOCOLS["provided"]["out"] / "metrics_per_image.csv").exists():
        protocol_sensitivity()
    results_table()


if __name__ == "__main__":
    make_all()
