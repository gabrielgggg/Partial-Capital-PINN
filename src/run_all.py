"""
run_all.py -- End-to-end 3-stage training driver for Partial-Capital-PINN:
  Stage 1: Grid-Free 3D Neural Implicit Time Stepping (neural_timestep.py)
  Stage 2: Coupled Homotopy PINN Polish (polish.py)
  Stage 3: Balanced Smooth-Mask Dual-Costate (V_B & V_K) gPINN (gpinn.py)
  (Optional) Evaluation against Fortran FD benchmark (evaluate.py)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from neural_timestep import train_neural_timestep
from polish import polish_model
from gpinn import run_gpinn


def main():
    ap = argparse.ArgumentParser(description="Run full 3-stage Partial-Capital-PINN pipeline.")
    ap.add_argument("--out", default=str(REPO_ROOT / "results"))
    ap.add_argument("--ref", default="", help="Path to Fortran FD reference dir (e.g. ../partial_capital/results/final_tfp/best)")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--s1-steps", type=int, default=75)
    ap.add_argument("--s1-n-int", type=int, default=4096)
    ap.add_argument("--s2-iters", default="400,450,500")
    ap.add_argument("--s2-n-ints", default="4096,5120,6144")
    ap.add_argument("--s3-iters", default="500,600")
    ap.add_argument("--s3-n-ints", default="4096,6144")
    ap.add_argument("--tag", default="final")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out, exist_ok=True)

    s2_iters = tuple(int(x) for x in args.s2_iters.split(","))
    s2_n_ints = tuple(int(x) for x in args.s2_n_ints.split(","))
    s3_iters = tuple(int(x) for x in args.s3_iters.split(","))
    s3_n_ints = tuple(int(x) for x in args.s3_n_ints.split(","))

    ckpt1 = train_neural_timestep(
        out_dir=args.out, width=args.width, depth=args.depth, seed=args.seed,
        n_steps=args.s1_steps, n_int=args.s1_n_int, tag="stage1_nts",
    )
    ckpt2 = polish_model(
        ckpt_in=ckpt1, out_dir=args.out, tag="stage2_pol",
        iters=s2_iters, n_ints=s2_n_ints, seed=args.seed + 700,
    )
    ckpt3 = run_gpinn(
        ckpt_in=ckpt2, out_dir=args.out, tag=args.tag,
        iters=s3_iters, n_ints=s3_n_ints, seed=args.seed + 800,
    )

    if args.ref and os.path.isdir(args.ref):
        from evaluate import run_evaluation
        run_evaluation(ckpt_path=ckpt3, out_dir=args.out, ref_dir=args.ref, tag=args.tag)

    print(f"=== FULL 3-STAGE PIPELINE DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
