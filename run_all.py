"""Reproduce the whole project with one command:  python run_all.py

Stages: prepare -> train -> infer -> evaluate -> figures
  prepare   download DIV2K/BSD100, extract, mod-crop BSD100 HR, write MATLAB-port LR, clone
            SRGAN-PyTorch (pinned) + fetch weights, build the SRCNN patch bank (cached)
  train     train SRCNN on DIV2K (~45 min on an Apple M2 GPU)
  infer     super-resolve BSD100 x4 with all 6 methods (main + appendix LR protocols), timing
  evaluate  PSNR/SSIM/NIQE/PIQE/BRISQUE, CSVs, summary tables, sanity checks (stops on failure)
  figures   comparison grids, PSNR-vs-NIQE scatter, training curves, runtime chart
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # allows `python -I run_all.py`

STAGES = ["prepare", "train", "infer", "evaluate", "figures"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--reuse-srcnn", action="store_true",
                    help="skip training if checkpoints/srcnn_best.pth already exists")
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--patches-per-image", type=int, default=400)
    ap.add_argument("--workers", type=int, default=3, help="processes for building the patch bank")
    ap.add_argument("--no-strict", action="store_true", help="continue to figures even if a sanity check fails")
    a = ap.parse_args()

    import warnings
    warnings.filterwarnings("ignore")
    from utils import CHECKPOINTS, SEED
    t0 = time.perf_counter()
    stamp = lambda s: print(f"\n===== {s}  (t = {(time.perf_counter() - t0) / 60:.1f} min) =====", flush=True)

    if "prepare" in a.stages:
        stamp("prepare")
        import data
        # DIV2K (~4 GB) is only needed to train SRCNN
        need_div2k = "train" in a.stages and not (a.reuse_srcnn and (CHECKPOINTS / "srcnn_best.pth").exists())
        data.prepare_all(a.patches_per_image, a.workers, with_div2k=need_div2k)
    if "train" in a.stages:
        stamp("train SRCNN")
        if a.reuse_srcnn and (CHECKPOINTS / "srcnn_best.pth").exists():
            print("[train] --reuse-srcnn: using existing checkpoints/srcnn_best.pth")
        else:
            import train_srcnn
            cfg = train_srcnn.TrainConfig(epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, seed=SEED)
            train_srcnn.train(cfg)
    if "infer" in a.stages:
        stamp("inference")
        import infer
        infer.run_inference()
    if "evaluate" in a.stages:
        stamp("evaluation")
        import evaluate
        ok = evaluate.run_evaluation()
        if not ok:
            print("\n[run_all] SANITY CHECK FAILED - see results/sanity_checks.md. Stopping.")
            if not a.no_strict:
                return 1
    if "figures" in a.stages:
        stamp("figures")
        import figures
        import presentation
        figures.make_all()
        presentation.make_all()
    stamp("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
