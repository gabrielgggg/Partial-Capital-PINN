"""
evaluate.py -- Comprehensive 3D evaluation of Partial-Capital-PINN against the
Fortran finite-difference benchmark (results/final_tfp/best/):
  1. Pointwise & ergodic-weighted accuracy on the 81 x 41 x 33 grid (exact tau = 0)
  2. Continuous-time primal PDE (rV, rq) and dual costate (rVB, rVK) residuals
  3. Exact 3D ergodic distribution (upwind generator A^T g = 0) and ergodic moments
  4. Vectorized annual-accounting Monte Carlo moments (Table 1 of the JIE paper)
  5. Default episode dynamics on common productivity paths (duration, debt path,
     investment slump, capital, output, and Tobin's Q — Figure 1 of the JIE paper)

Outputs:
  - <out>/nn_eval_<tag>.npz
  - <out>/report_<tag>.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from model import ModelParams, a_fn, y_K_fn, F_fix, phi_pos
from nets import load_ckpt, evaluate_raw_on_grid, eval_V_costates_single, eval_q_derivs_raw


# ----------------------------------------------------------------------------- FD Loader


def load_fd_solution(ref_dir: str) -> Dict[str, np.ndarray]:
    """Load Fortran FD solution (grids.bin, solution.bin, meta.json) indexed [B, K, z]."""
    p = Path(ref_dir)
    meta = json.loads((p / "meta.json").read_text())
    nB, nK, nz = (int(meta["grid"][k]) for k in ("nB", "nK", "nz"))
    g = np.fromfile(p / "grids.bin", dtype=np.float64)
    a = np.fromfile(p / "solution.bin", dtype=np.float64).reshape((8, nB, nK, nz))
    sol = dict(zip(["V", "q", "SB", "SK", "c", "d", "inv", "g"], a))
    sol.update(B=g[:nB], K=g[nB:nB + nK], z=g[nB + nK:], meta=meta)
    return sol


# ----------------------------------------------------------------------------- 3D Upwind Ergodic Density


def solve_ergodic_3d(
    SB: np.ndarray, SK: np.ndarray, B_grid: np.ndarray, K_grid: np.ndarray, z_grid: np.ndarray,
    par: ModelParams, dt_erg: float = 2.0, n_steps: int = 200,
) -> np.ndarray:
    """Solve A^T g = 0 for the 3D upwind generator on (nB, nK, nz) via implicit pseudo-time."""
    nB, nK, nz = SB.shape
    N = nB * nK * nz
    dB = B_grid[1] - B_grid[0]
    dK = K_grid[1] - K_grid[0]
    dz = z_grid[1] - z_grid[0]
    idx = np.arange(N, dtype=np.int64).reshape(nB, nK, nz)

    rows, cols, vals = [], [], []

    def add_jump(src, dst, rate):
        m = rate > 0.0
        if np.any(m):
            s, d_, r = src[m], dst[m], rate[m]
            rows.append(s); cols.append(d_); vals.append(r)
            rows.append(s); cols.append(s); vals.append(-r)

    SBc = SB.copy(); SBc[0, :, :] = np.maximum(SBc[0, :, :], 0.0); SBc[-1, :, :] = np.minimum(SBc[-1, :, :], 0.0)
    SKc = SK.copy(); SKc[:, 0, :] = np.maximum(SKc[:, 0, :], 0.0); SKc[:, -1, :] = np.minimum(SKc[:, -1, :], 0.0)

    add_jump(idx[:-1].ravel(), idx[1:].ravel(), np.maximum(SBc[:-1], 0.0).ravel() / dB)
    add_jump(idx[1:].ravel(), idx[:-1].ravel(), np.maximum(-SBc[1:], 0.0).ravel() / dB)
    add_jump(idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel(), np.maximum(SKc[:, :-1, :], 0.0).ravel() / dK)
    add_jump(idx[:, 1:, :].ravel(), idx[:, :-1, :].ravel(), np.maximum(-SKc[:, 1:, :], 0.0).ravel() / dK)

    mz = -par.mu * z_grid
    diff_z = 0.5 * (par.sigma ** 2) / (dz ** 2)
    zup = np.broadcast_to((diff_z + np.maximum(mz, 0.0) / dz)[None, None, :], (nB, nK, nz))
    zdn = np.broadcast_to((diff_z + np.maximum(-mz, 0.0) / dz)[None, None, :], (nB, nK, nz))
    add_jump(idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel(), zup[:, :, :-1].ravel())
    add_jump(idx[:, :, 1:].ravel(), idx[:, :, :-1].ravel(), zdn[:, :, 1:].ravel())

    A = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    )
    AT = A.T.tocsc()

    # Solve (I - dt * A^T) g_{k+1} = g_k via BiCGSTAB / ILU preconditioner (fast in 3D)
    M = (sp.identity(N, format="csc") - dt_erg * AT).tocsc()
    ilu = spl.spilu(M, drop_tol=1e-4, fill_factor=15)
    precond = spl.LinearOperator((N, N), matvec=ilu.solve)

    g = np.full(N, 1.0 / N, dtype=np.float64)
    for k in range(n_steps):
        g_new, info = spl.bicgstab(M, g, x0=g, M=precond, rtol=1e-10, maxiter=200)
        g_new = np.maximum(g_new, 0.0)
        s = g_new.sum()
        if s <= 0.0:
            break
        g_new /= s
        res = np.linalg.norm(AT @ g_new, ord=np.inf)
        g = g_new
        if res < 1e-10:
            break

    return g.reshape(nB, nK, nz)


# ----------------------------------------------------------------------------- Vectorized Simulation & Episodes


def interp3(F: np.ndarray, B_g: np.ndarray, K_g: np.ndarray, z_g: np.ndarray, Bv, Kv, zv):
    out = []
    for x, grid in ((Bv, B_g), (Kv, K_g), (zv, z_g)):
        f = (x - grid[0]) / (grid[1] - grid[0])
        i = np.clip(np.floor(f).astype(np.int64), 0, grid.size - 2)
        out.append((i, np.clip(f - i, 0.0, 1.0)))
    (i, wB), (j, wK), (k, wz) = out
    c00 = F[i, j, k] * (1.0 - wz) + F[i, j, k + 1] * wz
    c01 = F[i, j + 1, k] * (1.0 - wz) + F[i, j + 1, k + 1] * wz
    c10 = F[i + 1, j, k] * (1.0 - wz) + F[i + 1, j, k + 1] * wz
    c11 = F[i + 1, j + 1, k] * (1.0 - wz) + F[i + 1, j + 1, k + 1] * wz
    return (c00 * (1.0 - wK) + c01 * wK) * (1.0 - wB) + (c10 * (1.0 - wK) + c11 * wK) * wB


def nearest3(F: np.ndarray, B_g: np.ndarray, K_g: np.ndarray, z_g: np.ndarray, Bv, Kv, zv):
    idx = []
    for x, grid in ((Bv, B_g), (Kv, K_g), (zv, z_g)):
        idx.append(np.clip(np.rint((x - grid[0]) / (grid[1] - grid[0])).astype(np.int64), 0, grid.size - 1))
    return F[idx[0], idx[1], idx[2]]


def generate_z_paths(par: ModelParams, n_paths: int, years: float, dt: float = 0.02, seed: int = 11) -> np.ndarray:
    n = int(round(years / dt))
    rng = np.random.default_rng(seed)
    z = np.zeros((n_paths, n + 1), dtype=np.float32)
    z[:, 0] = rng.standard_normal(n_paths) * par.sd_z
    lo, hi, s = par.z_min, par.z_max, par.sigma * np.sqrt(dt)
    for t in range(n):
        x = z[:, t] * (1.0 - par.mu * dt) + s * rng.standard_normal(n_paths)
        x = np.where(x < lo, 2.0 * lo - x, x)
        x = np.where(x > hi, 2.0 * hi - x, x)
        z[:, t + 1] = np.clip(x, lo, hi)
    return z


def simulate_economy(
    sol: Dict[str, np.ndarray], par: ModelParams, zf: np.ndarray,
    B0: float, K0: float, dt: float = 0.02, keep: int = 5,
) -> Dict[str, np.ndarray]:
    """Simulate (B, K, z, Y, I, c, d, q, Q_tob) on common productivity paths zf."""
    n_paths, steps_p1 = zf.shape
    steps = steps_p1 - 1
    n_keep = steps // keep + 1

    B_g, K_g, z_g = sol["B"], sol["K"], sol["z"]
    SB_f, SK_f, d_f, c_f, q_f = sol["SB"], sol["SK"], sol["d"], sol["c"], sol["q"]

    Bv = np.full(n_paths, B0, dtype=np.float64)
    Kv = np.full(n_paths, K0, dtype=np.float64)

    out = {k: np.empty((n_paths, n_keep), dtype=np.float32) for k in ("B", "K", "z", "Y", "I", "c", "d", "q", "TQ")}
    ystar = np.exp(par.ztilde)

    for t in range(steps + 1):
        zv = zf[:, t].astype(np.float64)
        SB = interp3(SB_f, B_g, K_g, z_g, Bv, Kv, zv)
        SK = interp3(SK_f, B_g, K_g, z_g, Bv, Kv, zv)
        dv = nearest3(d_f, B_g, K_g, z_g, Bv, Kv, zv)

        if t % keep == 0:
            j = t // keep
            ypot = par.A_prod * np.exp(zv) * (Kv ** par.alpha)
            Ff = np.where(zv >= par.ztilde, np.maximum(1.0 - par.g2 * (np.exp(zv) - ystar), par.F_min), 1.0)
            ph = np.where(dv > 1e-9, (1.0 - par.g0 * np.maximum(dv, 0.0) ** par.g1) * Ff, 1.0)
            Yv = ph * ypot
            Iv = SK + par.delta_K * Kv
            cv = interp3(c_f, B_g, K_g, z_g, Bv, Kv, zv)
            qv = interp3(q_f, B_g, K_g, z_g, Bv, Kv, zv)
            TQv = 1.0 + par.chi * (SK / Kv)

            out["B"][:, j] = Bv; out["K"][:, j] = Kv; out["z"][:, j] = zv
            out["Y"][:, j] = Yv; out["I"][:, j] = Iv; out["c"][:, j] = cv
            out["d"][:, j] = dv; out["q"][:, j] = qv; out["TQ"][:, j] = TQv

        if t < steps:
            Bv = np.clip(Bv + dt * SB, B_g[0], B_g[-1])
            Kv = np.clip(Kv + dt * SK, K_g[0], K_g[-1])

    return out


def compute_annual_moments(sim: Dict[str, np.ndarray], par: ModelParams, burn_years: float = 100.0, h: float = 0.1) -> Dict[str, float]:
    """Compute Table 1 annual-accounting moments from simulated paths."""
    per = int(round(1.0 / h))
    b0 = int(round(burn_years / h))
    n_paths, T_tot = sim["Y"].shape
    T_yrs = (T_tot - b0) // per

    def ann_mean(x):
        return x[:, b0:b0 + T_yrs * per].astype(np.float64).reshape(n_paths, T_yrs, per).mean(axis=2)

    ends = b0 + np.arange(1, T_yrs + 1) * per - 1
    Y = ann_mean(sim["Y"])
    I = ann_mean(sim["I"])
    C = ann_mean(sim["c"])
    B_ann = ann_mean(sim["B"])
    due = ann_mean(par.coupon * sim["B"].astype(np.float64))
    dc = ann_mean(par.coupon * sim["B"].astype(np.float64) * sim["d"].astype(np.float64))
    B_end = sim["B"][:, ends].astype(np.float64)
    K_end = sim["K"][:, ends].astype(np.float64)
    q_end = sim["q"][:, ends].astype(np.float64)
    sp_end = par.coupon / np.maximum(q_end, 1e-12) - (par.delta + par.r)

    with np.errstate(divide="ignore", invalid="ignore"):
        pd = np.where(due > 1e-12, dc / due, 0.0)
    inpd = pd > 1e-9

    ly = np.log(np.maximum(Y, 1e-12))
    li = np.log(np.maximum(I, 1e-12))
    lc = np.log(np.maximum(C, 1e-12))

    # Pool across paths (long-sample moments, matching Fortran Table 1)
    by = B_end / Y
    dsy = (due - dc) / Y
    ddy = due / Y
    y_sd = float(ly.std())
    y_pers = float(np.mean([np.corrcoef(ly[i, 1:], ly[i, :-1])[0, 1] for i in range(n_paths)]))
    i_sd_rel = float(li.std() / y_sd)
    c_sd_rel = float(lc.std() / y_sd)

    m = dict(
        pd_freq=float(inpd.mean()),
        pd_mean_cond=float(pd[inpd].mean()) if np.any(inpd) else 0.0,
        pd_sd_cond=float(pd[inpd].std()) if np.any(inpd) else 0.0,
        debt_y_mean=float(by.mean()),
        debt_y_sd=float(by.std()),
        ds_y_mean=float(dsy.mean()),
        ds_y_sd=float(dsy.std()),
        dd_y_mean=float(ddy.mean()),
        spread_mean=float(sp_end.mean()),
        spread_sd=float(sp_end.std()),
        y_persist=y_pers,
        y_sd=y_sd,
        log_i_sd_rel=i_sd_rel,
        c_sd_rel=c_sd_rel,
        i_y_mean=float((I / Y).mean()),
        K_mean=float(K_end.mean()),
        corr_i_y=float(np.corrcoef(li.ravel(), ly.ravel())[0, 1]),
        corr_spread_y=float(np.corrcoef(sp_end.ravel(), ly.ravel())[0, 1]),
        corr_spread_debt=float(np.corrcoef(sp_end.ravel(), by.ravel())[0, 1]),
    )

    # Calibration loss (paper Table 1 targets & weights)
    targets = [
        ("pd_freq", 0.36, 1.0), ("pd_mean_cond", 0.38, 1.0), ("pd_sd_cond", 0.22, 1.0),
        ("debt_y_mean", 0.32, 1.0), ("debt_y_sd", 0.18, 1.0),
        ("ds_y_mean", 0.036, 1.0), ("ds_y_sd", 0.021, 1.0), ("dd_y_mean", 0.049, 3.0),
        ("spread_sd", 0.041, 1.25), ("y_persist", 0.89, 1.0), ("y_sd", 0.10, 1.0),
        ("log_i_sd_rel", 3.1, 1.0),
    ]
    m["cal_loss"] = float(sum(w * ((m[k] - t) / t) ** 2 for k, t, w in targets))
    return m


def find_episodes(d_arr: np.ndarray, burn_idx: int, h: float = 0.1, pre_y: float = 5.0, post_y: float = 20.0):
    """Find default episodes (matching python/episodes.py):
    spell of default with no >=1y interruption, lasting >=1y, preceded by >=3y full repayment.
    """
    n_paths, T = d_arr.shape
    gap_max = int(round(1.0 / h))
    min_dur = int(round(1.0 / h))
    clean_pre = int(round(3.0 / h))
    pre = int(round(pre_y / h))
    post = int(round(post_y / h))

    in_def = (d_arr > 1e-9).astype(np.int8)
    episodes = []
    for i in range(n_paths):
        row = in_def[i]
        # Fill gaps < 1 year
        filled = row.copy()
        t = 0
        while t < T:
            if filled[t] == 0:
                t0 = t
                while t < T and filled[t] == 0:
                    t += 1
                if t0 > 0 and t < T and (t - t0) < gap_max:
                    filled[t0:t] = 1
            else:
                t += 1
        # Extract spells
        t = max(burn_idx, pre)
        while t < T - post:
            if filled[t] == 1 and filled[t - 1] == 0:
                t0 = t
                while t < T and filled[t] == 1:
                    t += 1
                dur = t - t0
                if dur >= min_dur and np.all(filled[t0 - clean_pre:t0] == 0):
                    episodes.append((i, t0, dur * h))
            else:
                t += 1
    return episodes


def episode_summary(sim: Dict[str, np.ndarray], par: ModelParams, burn_years: float = 100.0, h: float = 0.1) -> Dict[str, np.ndarray]:
    """Compute episode statistics and median paths around first default (t in [-5, 20] yrs)."""
    b0 = int(round(burn_years / h))
    pre = int(round(5.0 / h))
    post = int(round(20.0 / h))
    ev = find_episodes(sim["d"], b0, h=h, pre_y=5.0, post_y=20.0)
    t_axis = np.arange(-pre, post + 1) * h

    means = {k: float(sim[k][:, b0:].mean()) for k in ("Y", "I", "K", "B")}
    if len(ev) == 0:
        return dict(t=t_axis, n_ep=0, dur_mean=0.0, dur_med=0.0, share_gt2=0.0)

    durs = np.array([e[2] for e in ev], dtype=np.float64)
    n_e = len(ev)
    win = {k: np.empty((n_e, pre + post + 1), dtype=np.float64) for k in ("Y", "I", "K", "B", "d", "TQ")}
    for idx_e, (i, k0, _) in enumerate(ev):
        sl = slice(k0 - pre, k0 + post + 1)
        for k in win:
            win[k][idx_e] = sim[k][i, sl]

    return dict(
        t=t_axis,
        n_ep=n_e,
        dur_mean=float(durs.mean()),
        dur_med=float(np.median(durs)),
        share_gt2=float((durs > 2.0).mean()),
        Y_rel_med=np.median(100.0 * (win["Y"] / means["Y"] - 1.0), axis=0),
        I_rel_med=np.median(100.0 * (win["I"] / means["I"] - 1.0), axis=0),
        K_rel_med=np.median(100.0 * (win["K"] / means["K"] - 1.0), axis=0),
        BY_med=np.median(100.0 * (win["B"] / np.maximum(win["Y"], 1e-8)), axis=0),
        TQ_med=np.median(win["TQ"], axis=0),
        in_def_mean=100.0 * (win["d"] > 1e-9).mean(axis=0),
    )


# ----------------------------------------------------------------------------- Main Evaluation Driver


def run_evaluation(
    ckpt_path: str,
    out_dir: str,
    ref_dir: str,
    tag: str = "final",
    sim_paths: int = 400,
    sim_years: float = 250.0,
) -> Tuple[str, str]:
    t0 = time.perf_counter()
    par = ModelParams()
    os.makedirs(out_dir, exist_ok=True)

    print(f"=== Evaluating {ckpt_path} against FD reference {ref_dir} ===", flush=True)
    fd = load_fd_solution(ref_dir)
    B_g, K_g, z_g = fd["B"], fd["K"], fd["z"]
    net_params, cfg = load_ckpt(ckpt_path)

    nn = evaluate_raw_on_grid(net_params, B_g, K_g, z_g, par, tau=0.0)
    print(
        f"Grid eval ({B_g.size}x{K_g.size}x{z_g.size}) done in {time.perf_counter()-t0:.1f}s | "
        f"med|rV|={np.median(np.abs(nn['rV'])):.2e}, med|rq|={np.median(np.abs(nn['rq'])):.2e}",
        flush=True,
    )

    # Ergodic density of NN
    t_erg = time.perf_counter()
    g_nn = solve_ergodic_3d(nn["SB"], nn["SK"], B_g, K_g, z_g, par)
    nn["g"] = g_nn
    g_fd = fd["g"]
    print(f"3D ergodic density solved in {time.perf_counter()-t_erg:.1f}s", flush=True)

    # Pointwise & ergodic-weighted accuracy vs FD
    sp_nn = par.coupon / np.maximum(nn["q"], 1e-12) - (par.delta + par.r)
    sp_fd = par.coupon / np.maximum(fd["q"], 1e-12) - (par.delta + par.r)
    BB, KK, ZZ = np.meshgrid(B_g, K_g, z_g, indexing="ij")
    TQ_nn = 1.0 + par.chi * (nn["SK"] / KK)
    TQ_fd = 1.0 + par.chi * (fd["SK"] / KK)

    fields = [
        ("V", nn["V"], fd["V"]),
        ("q", nn["q"], fd["q"]),
        ("c", nn["c"], fd["c"]),
        ("SB", nn["SB"], fd["SB"]),
        ("SK", nn["SK"], fd["SK"]),
        ("inv", nn["inv"], fd["inv"]),
        ("TQ", TQ_nn, TQ_fd),
        ("d", nn["d"], fd["d"]),
        ("spread", sp_nn, sp_fd),
    ]
    acc = {}
    for name, a_nn, a_fd in fields:
        diff = np.abs(a_nn - a_fd)
        acc[name] = dict(
            rmse=float(np.sqrt(np.mean(diff ** 2))),
            erg_l1=float(np.sum(g_fd * diff)),
            max=float(np.max(diff)),
        )

    # Common-productivity-path simulation for annual moments & default episodes
    t_sim = time.perf_counter()
    zf = generate_z_paths(par, n_paths=sim_paths, years=100.0 + sim_years, dt=0.02, seed=11)
    B0_fd = float(np.sum(g_fd * BB)); K0_fd = float(np.sum(g_fd * KK))
    B0_nn = float(np.sum(g_nn * BB)); K0_nn = float(np.sum(g_nn * KK))
    sim_fd = simulate_economy(fd, par, zf, B0_fd, K0_fd)
    sim_nn = simulate_economy(nn, par, zf, B0_nn, K0_nn)

    mom_fd = compute_annual_moments(sim_fd, par)
    mom_nn = compute_annual_moments(sim_nn, par)
    ep_fd = episode_summary(sim_fd, par)
    ep_nn = episode_summary(sim_nn, par)
    print(f"Simulations & episodes ({sim_paths} paths x {sim_years:.0f}y) done in {time.perf_counter()-t_sim:.1f}s", flush=True)

    # Save npz
    npz_path = os.path.join(out_dir, f"nn_eval_{tag}.npz")
    save_dict = dict(
        B=B_g, K=K_g, z=z_g,
        V=nn["V"], q=nn["q"], SB=nn["SB"], SK=nn["SK"], c=nn["c"], d=nn["d"], inv=nn["inv"], g=g_nn,
        rV=nn["rV"], rq=nn["rq"], TQ=TQ_nn,
        V_fd=fd["V"], q_fd=fd["q"], SB_fd=fd["SB"], SK_fd=fd["SK"], c_fd=fd["c"], d_fd=fd["d"], inv_fd=fd["inv"], g_fd=g_fd,
        TQ_fd=TQ_fd,
        ep_t=ep_fd["t"],
        ep_fd_Y=ep_fd["Y_rel_med"], ep_nn_Y=ep_nn["Y_rel_med"],
        ep_fd_I=ep_fd["I_rel_med"], ep_nn_I=ep_nn["I_rel_med"],
        ep_fd_K=ep_fd["K_rel_med"], ep_nn_K=ep_nn["K_rel_med"],
        ep_fd_BY=ep_fd["BY_med"], ep_nn_BY=ep_nn["BY_med"],
        ep_fd_TQ=ep_fd["TQ_med"], ep_nn_TQ=ep_nn["TQ_med"],
        ep_fd_in=ep_fd["in_def_mean"], ep_nn_in=ep_nn["in_def_mean"],
        metrics_json=json.dumps(dict(acc=acc, mom_fd=mom_fd, mom_nn=mom_nn,
                                     ep_fd_stats={k: ep_fd[k] for k in ("n_ep", "dur_mean", "dur_med", "share_gt2")},
                                     ep_nn_stats={k: ep_nn[k] for k in ("n_ep", "dur_mean", "dur_med", "share_gt2")})),
    )
    np.savez_compressed(npz_path, **save_dict)

    # Write Markdown report
    md_path = os.path.join(out_dir, f"report_{tag}.md")
    lines = [
        f"# Partial-Capital-PINN Evaluation Report (`{tag}`)",
        "",
        f"- Checkpoint: `{ckpt_path}`",
        f"- FD Reference: `{ref_dir}` (`{B_g.size} x {K_g.size} x {z_g.size}` grid)",
        f"- Continuous-time residuals (exact $\\tau=0$): median $|R_V| = {np.median(np.abs(nn['rV'])):.2e}$, "
        f"median $|R_q| = {np.median(np.abs(nn['rq'])):.2e}$",
        "",
        "## Pointwise & Ergodic-Weighted Accuracy vs. FD",
        "",
        "| Field | RMSE | Ergodic L1 | Max |",
        "|---|---:|---:|---:|",
    ]
    for name, st in acc.items():
        lines.append(f"| `{name}` | `{st['rmse']:.3e}` | `{st['erg_l1']:.3e}` | `{st['max']:.3e}` |")

    lines += [
        "",
        "## Annual-Accounting Moments (Common Productivity Paths)",
        "",
        "| Moment | Data | FD | PINN (NN) | NN - FD |",
        "|---|---:|---:|---:|---:|",
    ]
    rows_m = [
        ("Partial default: frequency", 0.360, "pd_freq"),
        ("Partial default: mean | d>0", 0.380, "pd_mean_cond"),
        ("Partial default: s.d. | d>0", 0.220, "pd_sd_cond"),
        ("Debt / output: mean", 0.320, "debt_y_mean"),
        ("Debt / output: s.d.", 0.180, "debt_y_sd"),
        ("Debt service / output: mean", 0.036, "ds_y_mean"),
        ("Debt service / output: s.d.", 0.021, "ds_y_sd"),
        ("Debt due / output: mean", 0.049, "dd_y_mean"),
        ("Spread: s.d.", 0.041, "spread_sd"),
        ("Output: persistence", 0.890, "y_persist"),
        ("Output: s.d.", 0.100, "y_sd"),
        ("Investment s.d. / output s.d.", 3.100, "log_i_sd_rel"),
        ("Spread: mean (untargeted)", 0.053, "spread_mean"),
        ("Consumption s.d. / output s.d.", 1.000, "c_sd_rel"),
        ("Investment / output: mean", None, "i_y_mean"),
        ("Capital stock: mean", None, "K_mean"),
        ("Corr(I, Y)", None, "corr_i_y"),
        ("Calibration loss", None, "cal_loss"),
    ]
    for label, dat, key in rows_m:
        ds = f"{dat:.3f}" if dat is not None else "—"
        fv, nv = mom_fd[key], mom_nn[key]
        lines.append(f"| {label} | {ds} | {fv:.4f} | **{nv:.4f}** | `{nv - fv:+.4f}` |")

    lines += [
        "",
        "## Default Episode Dynamics",
        "",
        "| Episode Statistic | FD | PINN (NN) | NN - FD |",
        "|---|---:|---:|---:|",
        f"| Number of episodes | {ep_fd['n_ep']} | {ep_nn['n_ep']} | `{ep_nn['n_ep'] - ep_fd['n_ep']:+d}` |",
        f"| Mean duration (years) | {ep_fd['dur_mean']:.2f} | **{ep_nn['dur_mean']:.2f}** | `{ep_nn['dur_mean'] - ep_fd['dur_mean']:+.2f}` |",
        f"| Median duration (years) | {ep_fd['dur_med']:.2f} | **{ep_nn['dur_med']:.2f}** | `{ep_nn['dur_med'] - ep_fd['dur_med']:+.2f}` |",
        f"| Share > 2 years | {ep_fd['share_gt2']:.3f} | **{ep_nn['share_gt2']:.3f}** | `{ep_nn['share_gt2'] - ep_fd['share_gt2']:+.3f}` |",
    ]

    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved {npz_path} and {md_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return npz_path, md_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(REPO_ROOT / "results" / "pinn_final.pkl"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results"))
    ap.add_argument("--ref", default=str(REPO_ROOT.parent / "partial_capital" / "results" / "final_tfp" / "best"))
    ap.add_argument("--tag", default="final")
    ap.add_argument("--paths", type=int, default=400)
    ap.add_argument("--years", type=float, default=250.0)
    args = ap.parse_args()
    run_evaluation(args.ckpt, args.out, args.ref, tag=args.tag, sim_paths=args.paths, sim_years=args.years)
