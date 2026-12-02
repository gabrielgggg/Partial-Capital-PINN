"""
make_final_pdf.py -- Generate publication-clean vector PDF comparison figures
for Partial-Capital-PINN vs. the Fortran finite-difference benchmark:
  - fig_slices.pdf       : 1D slices vs debt B at K ~ K* for low/mid/high z
  - fig_state_space.pdf  : (B, K) state space at z = 0 (debt capacity, drift loci, ergodic contours)
  - fig_errors.pdf       : (B, K) pointwise error maps at z = 0 with ergodic support
  - fig_episodes.pdf     : Default episode dynamics (FD vs gPINN on common productivity paths)

All figures are saved as pure vector PDFs (pdf.fonttype = 42, ps.fonttype = 42).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent

SCARLET = "#BA0C2F"
NAVY = "#1C3F6E"
INK = "#212325"
MIDGRAY = "#6B7280"
TEAL = "#0F766E"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.35,
    "legend.frameon": False,
    "axes.edgecolor": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def make_slices(data, out_dir: str):
    B, K, z = data["B"], data["K"], data["z"]
    k_idx = int(np.argmin(np.abs(K - 2.0902)))
    z_idxs = [int(0.18 * (z.size - 1)), z.size // 2, int(0.82 * (z.size - 1))]
    z_colors = [SCARLET, NAVY, TEAL]
    z_labels = [f"$z={z[j]:+.2f}$" for j in z_idxs]

    panels = [
        ("V", "V_fd", r"Value function $V(B, K^*, z)$"),
        ("q", "q_fd", r"Bond price $q(B, K^*, z)$"),
        ("d", "d_fd", r"Default intensity $d(B, K^*, z)$"),
        ("SB", "SB_fd", r"Debt drift $S^B(B, K^*, z)$"),
        ("TQ", "TQ_fd", r"Tobin's $\mathcal{Q}(B, K^*, z)$"),
        ("c", "c_fd", r"Consumption $c(B, K^*, z)$"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.8), sharex=True)
    for ax, (k_nn, k_fd, title) in zip(axes.ravel(), panels):
        for j, col, lab in zip(z_idxs, z_colors, z_labels):
            ax.plot(B, data[k_fd][:, k_idx, j], color=col, ls="-", lw=1.5, alpha=0.85, label=f"FD ({lab})")
            ax.plot(B, data[k_nn][:, k_idx, j], color=col, ls="--", lw=1.35, label=f"gPINN ({lab})")
        ax.set_title(title)
        ax.grid(alpha=0.22, lw=0.5)
        if k_nn in ("SB",):
            ax.axhline(0.0, color=MIDGRAY, lw=0.6)
        if k_nn == "TQ":
            ax.axhline(1.0, color=MIDGRAY, lw=0.6)
        if k_nn == "q":
            ax.axhline(0.40, color=MIDGRAY, lw=0.6, ls=":")
    for ax in axes[1]:
        ax.set_xlabel(r"Debt $B$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(out_dir, "fig_slices.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}", flush=True)


def _density_levels(g2d: np.ndarray, fracs=(0.50, 0.90)):
    flat = np.sort(g2d.ravel())[::-1]
    cdf = np.cumsum(flat)
    levels = []
    for f in fracs:
        idx = np.searchsorted(cdf, f * cdf[-1])
        levels.append(flat[min(idx, flat.size - 1)])
    return sorted(levels)


def make_state_space(data, out_dir: str):
    B, K, z = data["B"], data["K"], data["z"]
    jz = z.size // 2
    g_bk_fd = data["g_fd"].sum(axis=2)
    g_bk_nn = data["g"].sum(axis=2)
    lv_fd = _density_levels(g_bk_fd, (0.50, 0.90))
    lv_nn = _density_levels(g_bk_nn, (0.50, 0.90))

    KK, BB = np.meshgrid(K, B, indexing="xy")  # shape (nB, nK)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), sharex=True, sharey=True)

    # Panel 1: Debt capacity (d = 0.05 contour) & bond price contours at z = 0
    ax = axes[0]
    ax.contour(KK, BB, data["q_fd"][:, :, jz], levels=[0.4, 0.6, 0.8, 0.95], colors=NAVY, linestyles="-", linewidths=1.0, alpha=0.6)
    ax.contour(KK, BB, data["q"][:, :, jz], levels=[0.4, 0.6, 0.8, 0.95], colors=SCARLET, linestyles="--", linewidths=1.0, alpha=0.8)
    ax.contour(KK, BB, data["d_fd"][:, :, jz], levels=[0.05], colors=NAVY, linestyles="-", linewidths=1.8)
    ax.contour(KK, BB, data["d"][:, :, jz], levels=[0.05], colors=SCARLET, linestyles="--", linewidths=1.8)
    ax.plot([], [], color=NAVY, ls="-", lw=1.8, label=r"FD: debt capacity $B_{\mathrm{pd}}$ & $q$ contours")
    ax.plot([], [], color=SCARLET, ls="--", lw=1.8, label=r"gPINN: debt capacity $B_{\mathrm{pd}}$ & $q$ contours")
    ax.set_title(r"Debt capacity and bond price ($z=0$)")
    ax.set_xlabel(r"Capital $K$")
    ax.set_ylabel(r"Debt $B$")
    ax.set_xlim(1.0, 4.2)
    ax.set_ylim(0.0, 0.95)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.22, lw=0.5)

    # Panel 2: Stationary drift loci SB = 0, SK = 0 & ergodic 50%/90% contours
    ax = axes[1]
    ax.contour(KK, BB, g_bk_fd, levels=lv_fd, colors=NAVY, linestyles=":", linewidths=1.1, alpha=0.75)
    ax.contour(KK, BB, g_bk_nn, levels=lv_nn, colors=SCARLET, linestyles=":", linewidths=1.1, alpha=0.85)
    ax.contour(KK, BB, data["SB_fd"][:, :, jz], levels=[0.0], colors=NAVY, linestyles="-", linewidths=1.6)
    ax.contour(KK, BB, data["SB"][:, :, jz], levels=[0.0], colors=SCARLET, linestyles="--", linewidths=1.6)
    ax.contour(KK, BB, data["SK_fd"][:, :, jz], levels=[0.0], colors=NAVY, linestyles="-.", linewidths=1.4)
    ax.contour(KK, BB, data["SK"][:, :, jz], levels=[0.0], colors=SCARLET, linestyles="-.", linewidths=1.4)
    ax.plot([], [], color=NAVY, ls="-", lw=1.6, label=r"FD: $S^B=0$ (solid), $S^K=0$ (dash-dot)")
    ax.plot([], [], color=SCARLET, ls="--", lw=1.6, label=r"gPINN: $S^B=0$ (dash), $S^K=0$ (dash-dot)")
    ax.plot([], [], color=MIDGRAY, ls=":", lw=1.1, label=r"Ergodic 50\% / 90\% contours")
    ax.set_title(r"Stationary drift loci ($z=0$) and ergodic support")
    ax.set_xlabel(r"Capital $K$")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.22, lw=0.5)

    fig.tight_layout()
    path = os.path.join(out_dir, "fig_state_space.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}", flush=True)


def make_errors(data, out_dir: str):
    B, K, z = data["B"], data["K"], data["z"]
    jz = z.size // 2
    g_bk_fd = data["g_fd"].sum(axis=2)
    lv_fd = _density_levels(g_bk_fd, (0.50, 0.90))
    KK, BB = np.meshgrid(K, B, indexing="xy")

    err_panels = [
        (np.abs(data["V"][:, :, jz] - data["V_fd"][:, :, jz]), r"$|V_{\mathrm{NN}} - V_{\mathrm{FD}}|$ ($z=0$)"),
        (np.abs(data["q"][:, :, jz] - data["q_fd"][:, :, jz]), r"$|q_{\mathrm{NN}} - q_{\mathrm{FD}}|$ ($z=0$)"),
        (np.abs(data["SB"][:, :, jz] - data["SB_fd"][:, :, jz]), r"$|S^B_{\mathrm{NN}} - S^B_{\mathrm{FD}}|$ ($z=0$)"),
        (np.abs(data["SK"][:, :, jz] - data["SK_fd"][:, :, jz]), r"$|S^K_{\mathrm{NN}} - S^K_{\mathrm{FD}}|$ ($z=0$)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), sharex=True, sharey=True)
    for ax, (err, title) in zip(axes.ravel(), err_panels):
        vmax = float(np.percentile(err, 98.5))
        cf = ax.contourf(KK, BB, np.clip(err, 0.0, vmax), levels=20, cmap="magma_r")
        ax.contour(KK, BB, g_bk_fd, levels=lv_fd, colors="white", linestyles="--", linewidths=1.0)
        cb = fig.colorbar(cf, ax=ax, pad=0.02, shrink=0.92)
        cb.ax.tick_params(labelsize=7.5)
        ax.set_title(title)
        ax.set_xlim(K[0], K[-1])
        ax.set_ylim(B[0], B[-1])
    for ax in axes[1]:
        ax.set_xlabel(r"Capital $K$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Debt $B$")

    fig.tight_layout()
    path = os.path.join(out_dir, "fig_errors.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}", flush=True)


def make_episodes(data, out_dir: str):
    t = data["ep_t"]
    panels = [
        ("ep_fd_Y", "ep_nn_Y", r"Output (\% dev. from mean)", True),
        ("ep_fd_I", "ep_nn_I", r"Investment (\% dev. from mean)", True),
        ("ep_fd_K", "ep_nn_K", r"Capital (\% dev. from mean)", True),
        ("ep_fd_BY", "ep_nn_BY", r"Debt / output (\%)", False),
        ("ep_fd_TQ", "ep_nn_TQ", r"Tobin's $\mathcal{Q}$", False),
        ("ep_fd_in", "ep_nn_in", r"Share in default (\%)", False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.6), sharex=True)
    for ax, (k_fd, k_nn, title, zero_line) in zip(axes.ravel(), panels):
        ax.plot(t, data[k_fd], color=NAVY, ls="-", lw=1.6, label="FD (Fortran benchmark)")
        ax.plot(t, data[k_nn], color=SCARLET, ls="--", lw=1.5, label="gPINN (3D JAX)")
        ax.axvline(0.0, color=MIDGRAY, lw=0.7, ls=":")
        if zero_line:
            ax.axhline(0.0, color=INK, lw=0.5, alpha=0.6)
        if k_fd == "ep_fd_TQ":
            ax.axhline(1.0, color=INK, lw=0.5, alpha=0.6)
        ax.set_title(title)
        ax.set_xlim(-5.0, 20.0)
        ax.set_xticks([-5, 0, 5, 10, 15, 20])
        ax.grid(alpha=0.22, lw=0.5)
    for ax in axes[1]:
        ax.set_xlabel("Years from first default")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(out_dir, "fig_episodes.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn", default=str(REPO_ROOT / "results" / "nn_eval_final.npz"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "report" / "figures"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = np.load(args.nn, allow_pickle=True)
    make_slices(data, args.out_dir)
    make_state_space(data, args.out_dir)
    make_errors(data, args.out_dir)
    make_episodes(data, args.out_dir)


if __name__ == "__main__":
    main()
