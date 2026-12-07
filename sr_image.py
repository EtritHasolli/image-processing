"""Super-resolve your own image x4 with all six methods and make before/after figures.

  python sr_image.py photo.jpg                  # simulate (default): the photo is the "original";
                                                #   it is shrunk 4x (MATLAB bicubic), super-resolved
                                                #   back, and compared with the original
                                                #   (PSNR/SSIM + NIQE/PIQE/BRISQUE)
  python sr_image.py small.png --mode upscale   # the image IS the low-res input; enlarge it 4x
                                                #   (no ground truth -> only NIQE/PIQE/BRISQUE)

Options: --max-side N (resize big inputs first; default 960 px for simulate, 320 px for upscale),
         --box X Y SIZE (zoom region in output pixels; default: the most detailed region),
         --out DIR (default results/custom/<file name>/)
Writes: input_lr.png, <method>.png, original.png (simulate), metrics.csv, comparison.png,
        before_after.png
"""
# =============================================================================
# WHAT THIS FILE DOES: the demo. Runs all 6 methods on ANY photo you choose, scores them and
#   makes comparison images. Good for a live demo.
# MOST IMPORTANT PARTS (for the presentation):
#   - main(): the 2 modes
#       simulate (default): your photo = the original -> shrink 4x -> restore -> compare
#       upscale:            your photo = the small input -> enlarge 4x (no original to compare)
#   - it REUSES the experiment's own functions (build_method, build_metrics, matlab_imresize),
#     so demo results are comparable with the main results
#   - auto_box(): finds the most detailed square for the zoom (Sobel edges + integral image)
# =============================================================================
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # lets us import the project's files

import cv2
import numpy as np
import pandas as pd


# auto_box(): find the most detailed square region (lots of edges = methods differ the most there)
def auto_box(ref: np.ndarray, scale: int = 4) -> tuple[int, int, int]:
    """Square box (multiple of `scale`) with the highest mean gradient magnitude."""
    from utils import rgb_to_y
    y = rgb_to_y(ref)  # brightness only
    # Sobel = how fast brightness changes left-right and up-down; hypot combines both = edges
    g = np.hypot(cv2.Sobel(y, cv2.CV_64F, 1, 0), cv2.Sobel(y, cv2.CV_64F, 0, 1))
    h, w = g.shape
    # box size: about 1/5 of the shorter side, a multiple of 4, between 48 and 160 px
    s = int(np.clip(round(min(h, w) / 5 / scale) * scale, 48, 160))
    # Integral image: each cell = sum of everything above and to the left of it.
    # Then the sum of ANY rectangle needs only 4 lookups (fast).
    ii = np.pad(g.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, pos = -1.0, (0, 0)
    # slide the box over the image in steps of 4 and keep the position with the most edges
    for yy in range(0, h - s + 1, scale):
        for xx in range(0, w - s + 1, scale):
            # box sum = D - B - C + A (the 4 corners of the integral image)
            v = ii[yy + s, xx + s] - ii[yy, xx + s] - ii[yy + s, xx] + ii[yy, xx]
            if v > best:
                best, pos = v, (xx, yy)
    return pos[0], pos[1], s  # x, y, size


# [SLIDE 13] main(): the demo itself
def main(argv=None):
    # Read the command-line options
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--mode", choices=["simulate", "upscale"], default="simulate")
    ap.add_argument("--max-side", type=int, default=None)
    ap.add_argument("--box", type=int, nargs=3, metavar=("X", "Y", "SIZE"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    # Reuse the EXACT same functions as the main experiment (nothing is re-implemented)
    import torch
    from data import matlab_imresize          # same LR creation (MATLAB-style bicubic)
    from evaluate import NR, build_metrics    # same 5 metrics
    from figures import grid_figure
    from infer import build_method            # same 6 methods
    from presentation import _image_row
    from utils import METHOD_LABELS, METHODS, RESULTS, SCALE, get_device, modcrop, read_rgb, write_rgb

    # Load the photo; outputs go to results/custom/<file name>/
    src = Path(a.image)
    img = read_rgb(src)
    out = a.out or RESULTS / "custom" / src.stem
    out.mkdir(parents=True, exist_ok=True)
    # Big photos are shrunk first to save memory/time (upscale limit is smaller: output is 4x)
    max_side = a.max_side or (960 if a.mode == "simulate" else 320)
    if max(img.shape[:2]) > max_side:
        f = max_side / max(img.shape[:2])
        print(f"[sr_image] input {img.shape[1]}x{img.shape[0]} is large; resizing by {f:.3f} "
              f"(MATLAB bicubic) to keep memory/time reasonable (change with --max-side)")
        img = matlab_imresize(img, f)
    # [SLIDE 13] The 2 modes
    if a.mode == "simulate":
        # simulate: the photo is the ORIGINAL -> crop so size divides by 4 -> shrink 4x
        hr = modcrop(img, SCALE)
        lr = matlab_imresize(hr, 1 / SCALE)
        write_rgb(out / "original.png", hr)
    else:
        # upscale: the photo IS the small input; there is no original (hr = None)
        hr, lr = None, img
    write_rgb(out / "input_lr.png", lr)
    print(f"[sr_image] LR input {lr.shape[1]}x{lr.shape[0]} -> output {lr.shape[1] * 4}x{lr.shape[0] * 4}")

    # Run all 6 methods: build_method() gives one function per method, fn(lr) -> x4 image
    device = get_device()
    srs = {}
    for m in METHODS:
        fn, _ = build_method(m, device)
        srs[m] = fn(lr)
        write_rgb(out / f"{m}.png", srs[m])

    # Score every result -> metrics.csv
    metrics = build_metrics()
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255.0  # to pyiqa format
    rows = []
    for m, sr in list(srs.items()) + ([("original", hr)] if hr is not None else []):
        r = {"method": m}
        # PSNR/SSIM need the original, so only in simulate mode
        if hr is not None and m != "original":
            r["psnr"] = metrics["psnr"](t(sr), t(hr)).item()
            r["ssim"] = metrics["ssim"](t(sr), t(hr)).item()
        # NIQE/PIQE/BRISQUE work without the original, so always
        r.update({k: metrics[k](t(sr)).item() for k in NR})
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Figure 1: comparison.png = the full image with a zoom box + the zoomed crop of every method
    ref = hr if hr is not None else srs["bicubic"]
    x, y, s = a.box if a.box else auto_box(ref)  # your --box, or the most detailed region
    x, y, s = x // 4 * 4, y // 4 * 4, max(s // 4 * 4, 8)  # snap to multiples of 4 (= LR grid)
    g = df.set_index("method")
    # label under each crop: "PSNR · NIQE" (simulate) or only "NIQE" (upscale)
    sub = (lambda m: f"{g.loc[m, 'psnr']:.2f} dB · NIQE {g.loc[m, 'niqe']:.2f}") if hr is not None \
        else (lambda m: f"NIQE {g.loc[m, 'niqe']:.2f}")
    panels = [("LR input (shown ×4, nearest)", lr[y // 4:(y + s) // 4, x // 4:(x + s) // 4], "")]
    panels += [(METHOD_LABELS[m], srs[m][y:y + s, x:x + s], sub(m)) for m in METHODS]
    if hr is not None:
        panels.append(("Original", hr[y:y + s, x:x + s], f"NIQE {g.loc['original', 'niqe']:.2f}"))
    H, W = ref.shape[:2]
    grid_figure(ref, (x, y, s), panels, f"{src.name} ({'original' if hr is not None else 'bicubic ×4'}, {W}×{H})",
                f"×4 super-resolution of {src.name} ({a.mode} mode; box {s}×{s} px at x={x}, y={y})",
                (out / "comparison.png").resolve())

    # Figure 2: before_after.png = LR input -> SRResNet -> SRGAN -> Original (shows the trade-off)
    last = ("Original", hr, f"{W}×{H} px") if hr is not None else \
        ("Bicubic ×4", srs["bicubic"], sub("bicubic"))
    _image_row([(f"Low-resolution input\n{lr.shape[1]}×{lr.shape[0]} px", lr, "what the methods receive"),
                ("SRResNet ×4\n(trained with MSE loss)", srs["srresnet"], sub("srresnet")),
                ("SRGAN ×4\n(trained with GAN loss)", srs["srgan"], sub("srgan")),
                (last[0] if hr is None else "Original\n" + last[2], last[1],
                 f"NIQE {g.loc['original', 'niqe']:.2f}" if hr is not None else last[2])],
               (out / "before_after.png").resolve())
    print(f"[sr_image] done -> {out}")


# Run: python sr_image.py photo.jpg   (or add --mode upscale)
if __name__ == "__main__":
    main()
