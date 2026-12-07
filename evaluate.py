"""Evaluate the super-resolved BSD100 images with pyiqa.

Full-reference (vs mod-cropped HR):  PSNR, SSIM on the Y channel (ITU-R BT.601 / MATLAB
    rgb2ycbcr), 4 px cropped from each border.  pyiqa defaults to YIQ, so color_space='ycbcr'
    is set explicitly.  Higher is better.
No-reference (full RGB image, no crop): niqe_matlab, piqe, brisque_matlab.  Lower is better.
    Also computed on the HR ground truth as a reference row.
All metrics run on CPU (NIQE/BRISQUE use float64, which MPS does not support).
"""
# =============================================================================
# WHAT THIS FILE DOES: stage 4 of the pipeline. Scores every output image from infer.py,
#   writes the CSVs + summary table, and runs the sanity checks.
# MOST IMPORTANT PARTS (for the presentation):
#   - build_metrics(): the 5 metrics (PSNR, SSIM with the original; NIQE, PIQE, BRISQUE without)
#   - evaluate_protocol(): scores 6 methods x 100 images, cross-checks PSNR with our own code
#   - summarise(): mean and standard deviation over the 100 images
#   - markdown_table(): builds results/summary_table.md (best value per column in bold)
#   - sanity_checks(): 7 checks against known values from papers; a failure stops the pipeline
#   - run_evaluation(): runs everything above and saves the files
# =============================================================================
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # importable from anywhere (also `python -I`)

import argparse
import json
import warnings

import numpy as np
import pandas as pd
import pyiqa  # the image-quality library that computes all 5 metrics
import torch
from tqdm import tqdm

from data import bsd100_names
from utils import (BSD100_HR, CROP_BORDER, METHOD_LABELS, METHODS, PROTOCOLS, RESULTS,
                   psnr_y_reference, read_rgb)

FR = ["psnr", "ssim"]               # full-reference: compare with the original (higher = better)
NR = ["niqe", "piqe", "brisque"]    # no-reference: judge the image alone (lower = better)
# For each column: is a higher number better? (used to find the best method per column)
HIGHER_BETTER = {"psnr": True, "ssim": True, "niqe": False, "piqe": False, "brisque": False,
                 "time_ms_cpu": False, "time_ms_mps": False, "time_ms_cuda": False}
HEADERS = {"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "niqe": "NIQE ↓", "piqe": "PIQE ↓",
           "brisque": "BRISQUE ↓", "time_ms_cpu": "Time CPU (ms) ↓", "time_ms_mps": "Time MPS (ms) ↓",
           "time_ms_cuda": "Time CUDA (ms) ↓"}
DECIMALS = {"psnr": 2, "ssim": 4, "niqe": 2, "piqe": 2, "brisque": 2}


# [SLIDE 10] build_metrics(): create the 5 metrics once
def build_metrics() -> dict:
    cpu = torch.device("cpu")  # CPU: NIQE/BRISQUE need float64, which the Apple GPU lacks
    return {
        # PSNR and SSIM: only on Y (brightness), 4 px border cut off, like in SR papers.
        # color_space="ycbcr" is set on purpose: pyiqa's default (YIQ) would give other numbers.
        "psnr": pyiqa.create_metric("psnr", test_y_channel=True, crop_border=CROP_BORDER,
                                    color_space="ycbcr", device=cpu),
        "ssim": pyiqa.create_metric("ssim", test_y_channel=True, crop_border=CROP_BORDER,
                                    color_space="ycbcr", device=cpu),
        # No-reference metrics: how natural the image looks (MATLAB-compatible versions)
        "niqe": pyiqa.create_metric("niqe_matlab", device=cpu),
        "piqe": pyiqa.create_metric("piqe", device=cpu),
        "brisque": pyiqa.create_metric("brisque_matlab", device=cpu),
    }


# Image (H x W x 3, 0..255) -> tensor (1 x 3 x H x W, 0..1), the format pyiqa wants
def _t(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255.0


# The 3 no-reference scores of one image
@torch.no_grad()
def _nr_scores(metrics, img) -> dict:
    x = _t(img)
    return {k: float(metrics[k](x).item()) for k in NR}


# [SLIDE 10] Score all 6 methods x 100 images for one protocol -> one row per (image, method)
@torch.no_grad()
def evaluate_protocol(proto: str, metrics, hr_nr: dict) -> pd.DataFrame:
    names = bsd100_names()
    sr_root = PROTOCOLS[proto]["out"] / "sr_images"
    rows, max_ref_diff = [], 0.0
    for m in METHODS:
        for n in tqdm(names, desc=f"[eval:{proto}] {m}", leave=False):
            sr = read_rgb(sr_root / m / f"{n}.png")   # the method's output
            hr = read_rgb(BSD100_HR / f"{n}.png")     # the ground truth (original)
            assert sr.shape == hr.shape, f"{m}/{n}: {sr.shape} vs HR {hr.shape}"
            r = {"image": n, "method": m,
                 "psnr": float(metrics["psnr"](_t(sr), _t(hr)).item()),
                 "ssim": float(metrics["ssim"](_t(sr), _t(hr)).item())}
            r.update(_nr_scores(metrics, sr))
            # Cross-check: compare pyiqa's PSNR with our own simple PSNR (utils.py)
            max_ref_diff = max(max_ref_diff, abs(r["psnr"] - psnr_y_reference(sr, hr)))
            rows.append(r)
        print(f"[eval:{proto}] {m:9s} " + " ".join(
            f"{k}={np.mean([r[k] for r in rows if r['method'] == m]):.4f}" for k in FR + NR), flush=True)
    # Extra "hr" rows: NR scores of the real photos, as a reference ("what real photos score")
    rows += [{"image": n, "method": "hr", "psnr": np.nan, "ssim": np.nan, **hr_nr[n]} for n in names]
    df = pd.DataFrame(rows)
    assert np.isfinite(df[df.method != "hr"][FR + NR].to_numpy()).all(), "non-finite metric value"
    print(f"[eval:{proto}] max |pyiqa PSNR - independent float64 PSNR| = {max_ref_diff:.2e} dB")
    # If the library and our own PSNR disagree by more than 0.01 dB, stop: something is wrong
    if max_ref_diff > 1e-2:
        raise RuntimeError("pyiqa PSNR disagrees with the reference implementation")
    df.attrs["max_psnr_ref_diff"] = max_ref_diff
    return df


# Add the timing columns from infer.py (runtime_per_image.csv) to the metrics table
def add_runtime(df: pd.DataFrame) -> pd.DataFrame:
    rt_path = RESULTS / "runtime_per_image.csv"
    if not rt_path.exists():
        return df
    rt = pd.read_csv(rt_path, dtype={"image": str})
    wide = rt.pivot_table(index=["image", "method"], columns="device", values="time_ms").reset_index()
    wide.columns = [c if c in ("image", "method") else f"time_ms_{c}" for c in wide.columns]
    return df.merge(wide, on=["image", "method"], how="left")


# For every method and metric: mean and standard deviation over the 100 images
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in df.columns if c in HIGHER_BETTER]
    out = []
    for m in METHODS + ["hr"]:
        sub = df[df.method == m]
        for k in metric_cols:
            v = sub[k].dropna()  # skip empty values (e.g. HR has no PSNR)
            if len(v):
                # ddof=1 = sample standard deviation
                out.append({"method": m, "metric": k, "mean": v.mean(), "std": v.std(ddof=1), "n": len(v),
                            "higher_is_better": HIGHER_BETTER[k]})
    return pd.DataFrame(out)


# Format one table cell as "mean ± std" with a sensible number of decimals
def _fmt(mean, std, k):
    d = DECIMALS.get(k, 2)
    if k.startswith("time_ms"):
        d = 3 if mean < 1 else (2 if mean < 100 else 1)
    return f"{mean:.{d}f} ± {std:.{d}f}"


# Build the results table as Markdown text (results/summary_table.md)
def markdown_table(summary: pd.DataFrame, proto: str, extra_note: str = "") -> str:
    metrics = [k for k in HEADERS if k in set(summary.metric)]
    piv = {(r.method, r.metric): (r.mean, r.std) for r in summary.itertuples()}
    # Find the best method in each column (max or min, depending on the metric)
    best = {}
    for k in metrics:
        vals = {m: piv[(m, k)][0] for m in METHODS if (m, k) in piv}
        best[k] = (max if HIGHER_BETTER[k] else min)(vals, key=vals.get)
    lines = ["| Method | " + " | ".join(HEADERS[k] for k in metrics) + " |",
             "|---|" + "|".join("---:" for _ in metrics) + "|"]
    # One row per method; the best value in each column is made **bold**
    for m in METHODS + ["hr"]:
        cells = []
        for k in metrics:
            if (m, k) not in piv:
                cells.append("—")
                continue
            s = _fmt(*piv[(m, k)], k)
            cells.append(f"**{s}**" if m != "hr" and best[k] == m else s)
        label = "*HR reference*" if m == "hr" else METHOD_LABELS[m]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    notes = [
        "",
        f"BSD100 x4, n = 100 images; mean ± sample std (ddof = 1) over images. Protocol: {PROTOCOLS[proto]['desc']}.",
        "PSNR/SSIM: Y channel (BT.601), 4 px border crop, vs. HR mod-cropped to 4x the LR size. "
        "NIQE (niqe_matlab), PIQE, BRISQUE (brisque_matlab): pyiqa, full RGB output, lower is better. "
        "Bold = best method per column (the HR reference row is excluded).",
    ]
    if extra_note:
        notes.append(extra_note)
    return "\n".join(lines + notes) + "\n"


# [SLIDE 10] sanity_checks(): 7 checks that our numbers match what papers report.
# If one fails, run_all.py stops, so wrong results can never slip through unnoticed.
def sanity_checks(summary: pd.DataFrame) -> list[dict]:
    g = {(r.method, r.metric): r.mean for r in summary.itertuples()}  # (method, metric) -> mean
    p = lambda m: g[(m, "psnr")]  # shortcut: mean PSNR of a method
    # Each check = (name, measured value, expected range as text, True/False)
    checks = [
        ("Bicubic Y-PSNR ≈ 26.0 dB", p("bicubic"), "25.7 – 26.3", 25.7 <= p("bicubic") <= 26.3),
        ("Bicubic SSIM ≈ 0.67", g[("bicubic", "ssim")], "0.65 – 0.69", 0.65 <= g[("bicubic", "ssim")] <= 0.69),
        ("SRResNet Y-PSNR ≈ 27.5 dB", p("srresnet"), "27.2 – 27.8", 27.2 <= p("srresnet") <= 27.8),
        ("SRGAN Y-PSNR ≈ 25–26 dB", p("srgan"), "25.0 – 26.5", 25.0 <= p("srgan") <= 26.5),
        ("SRGAN NIQE clearly better (≥ 1.0 lower) than SRResNet",
         g[("srgan", "niqe")] - g[("srresnet", "niqe")], "≤ −1.0",
         g[("srgan", "niqe")] <= g[("srresnet", "niqe")] - 1.0),
        ("SRCNN clearly above bicubic (≥ +0.4 dB, ~26.5–27)", p("srcnn") - p("bicubic"), "≥ +0.4 dB",
         p("srcnn") - p("bicubic") >= 0.4),
        ("PSNR order nearest < bilinear < bicubic",
         f"{p('nearest'):.2f} / {p('bilinear'):.2f} / {p('bicubic'):.2f}", "strictly increasing",
         p("nearest") < p("bilinear") < p("bicubic")),
    ]
    return [{"check": c, "value": v if isinstance(v, str) else round(float(v), 4), "expected": e, "pass": bool(ok)}
            for c, v, e, ok in checks]


# Main function of this stage (called by run_all.py). Returns True if all sanity checks pass.
def run_evaluation(protocols=("main", "provided")) -> bool:
    warnings.filterwarnings("ignore")
    metrics = build_metrics()
    names = bsd100_names()
    # Score the real photos once (no-reference metrics only) for the "HR reference" row
    hr_nr = {n: _nr_scores(metrics, read_rgb(BSD100_HR / f"{n}.png"))
             for n in tqdm(names, desc="[eval] HR reference", leave=False)}
    all_ok = True
    for proto in protocols:
        out = PROTOCOLS[proto]["out"]
        out.mkdir(parents=True, exist_ok=True)
        # 1) score every image
        df = evaluate_protocol(proto, metrics, hr_nr)
        ref_diff = df.attrs["max_psnr_ref_diff"]
        if proto == "main":
            df = add_runtime(df)
        # 2) save per-image scores and the mean/std summary as CSV
        df.to_csv(out / "metrics_per_image.csv", index=False, float_format="%.6f")
        summary = summarise(df)
        summary.to_csv(out / "metrics_summary.csv", index=False, float_format="%.6f")
        note = ""
        if proto == "main":
            env = json.loads((RESULTS / "runtime_env.json").read_text()) if (RESULTS / "runtime_env.json").exists() else {}
            note = ("Time: wall-clock per image (LR array in memory → SR array in memory), after warm-up; "
                    "CPU = all six methods on the same CPU, "
                    f"{env.get('accelerator', 'accelerator').upper()} = CNNs on the Apple-silicon GPU "
                    "(cv2 interpolation has no GPU path).")
        else:
            note = ("Appendix: same HR ground truth, but the archive's LR images (PIL bicubic of the *uncropped* "
                    "481×321 HR) are used as input, so outputs are up to ~1 px misaligned with the mod-cropped HR.")
        # 3) write the results table
        (out / "summary_table.md").write_text(markdown_table(summary, proto, note))
        # 4) run the sanity checks and write them to sanity_checks.md
        checks = sanity_checks(summary)
        lines = [] if proto == "main" else [
            "Informational only: the expected ranges are for the paper protocol (main table); "
            "this appendix protocol is not expected to meet them.", ""]
        lines += ["| Check | Value | Expected | Result |", "|---|---:|---|---|"]
        lines += [f"| {c['check']} | {c['value']} | {c['expected']} | {'PASS' if c['pass'] else 'FAIL'} |" for c in checks]
        lines.append(f"\npyiqa PSNR vs independent float64 Y-PSNR: max |diff| = {ref_diff:.2e} dB")
        (out / "sanity_checks.md").write_text("\n".join(lines) + "\n")
        print(f"\n[eval:{proto}] summary table:\n" + (out / "summary_table.md").read_text())
        print(f"[eval:{proto}] sanity checks:\n" + "\n".join(lines))
        # Only the main protocol must pass (the appendix uses misaligned LR on purpose)
        if proto == "main":
            all_ok = all(c["pass"] for c in checks)
    return all_ok


# Run this file on its own: python evaluate.py (exit code 1 if a sanity check fails)
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="+", default=["main", "provided"], choices=list(PROTOCOLS))
    a = ap.parse_args()
    ok = run_evaluation(a.protocols)
    raise SystemExit(0 if ok else 1)
