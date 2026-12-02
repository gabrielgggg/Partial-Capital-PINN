"""
gpinn.py -- Stage 3: Balanced Smooth-Mask Dual-Costate (V_B and V_K) gPINN Refinement.

Adds BOTH exact differentiated HJB (Envelope / Costate) PDEs for the 3D capital model:
  1. Debt costate PDE (d/dB R_V = 0) for V_B(B, K, z):
     - Slack underwriting standard:
         rho * V_B = u'(c*) * [ R_B(d*, q) + ell* * q_B ] + SB* * V_BB + SK* * V_BK + L_z(V_B)
     - Binding hard standard (q < q_floor, ell = 0):
         rho * V_B = -u'(c*) * (1 - d*)(delta + lam) - a(d*) * V_B + SB* * V_BB + SK* * V_BK + L_z(V_B)
  2. Capital costate PDE (d/dK R_V = 0, investment Euler / Tobin's Q equation) for V_K(B, K, z):
     - Both slack and binding hard-standard regimes:
         rho * V_K = u'(c*) * [ phi(d*, z) * y_K(K, z) - delta_K + (chi / (2 K^2)) * SK*^2 + ell* * q_K ]
                     + SB* * V_BK + SK* * V_KK + L_z(V_K)

Uses stage-frozen C^infinity smooth masks away from kinks for clean L-BFGS-B line searches
and forward-over-reverse autodiff (jax.jvp) for fast 3rd-order derivatives (V_Bzz, V_Kzz).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.optimize import minimize

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from model import ModelParams, policies, xi_fn, a_fn, y_K_fn, F_fix, phi_pos
from nets import (
    eval_V_raw,
    eval_q_raw,
    eval_V_derivs_raw,
    eval_q_derivs_raw,
    eval_V_costates_single,
    evaluate_raw_on_grid,
    pack_params,
    unpack_params,
    load_ckpt,
    save_ckpt,
)
from neural_timestep import _sobol_unit, sample_collocation

REPO_ROOT = Path(__file__).resolve().parent.parent


def compute_stage_masks(net_params, B_int, K_int, z_int, par: ModelParams, tau_mask: float = 1e-3):
    """Smooth stage-frozen masks (w_slack, w_bind) away from default-jump, standard-band,
    and state-constraint boundary kinks.
    """
    eval_V = jax.jit(jax.vmap(eval_V_derivs_raw, in_axes=(None, 0, 0, 0, None)), static_argnums=(4,))
    eval_q = jax.jit(jax.vmap(eval_q_derivs_raw, in_axes=(None, 0, 0, 0, None)), static_argnums=(4,))
    _, VB, VK, _, _ = eval_V(net_params["V"], B_int, K_int, z_int, par)
    q, _, _, _, _ = eval_q(net_params["q"], B_int, K_int, z_int, par)
    pol = policies(B_int, K_int, z_int, VB, VK, q, par, tau=tau_mask, b_mode=0, k_mode=0)
    p_def = pol["p_def"]
    SB = pol["SB"]
    ad = a_fn(pol["d"], par)

    m_def = (1.0 - 2.0 * p_def) ** 4
    m_slack = jax.nn.sigmoid((q - (par.q_floor + par.q_band + 0.02)) / 0.008)
    iss_zero = jax.nn.sigmoid((1e-3 - jnp.abs(SB + ad * B_int)) / 3e-4)
    m_bind = jax.nn.sigmoid(((par.q_floor - 0.02) - q) / 0.008) * iss_zero
    m_int_B = (
        jax.nn.sigmoid((B_int - 0.025) / 0.006)
        * jax.nn.sigmoid(((par.B_max - 0.025) - B_int) / 0.006)
    )
    m_int_K = (
        jax.nn.sigmoid((K_int - (par.K_min + 0.10)) / 0.03)
        * jax.nn.sigmoid(((par.K_max - 0.10) - K_int) / 0.03)
    )

    m_base = m_def * m_int_B * m_int_K
    w_slack = np.asarray(m_base * m_slack, dtype=np.float64)
    w_bind = np.asarray(m_base * m_bind, dtype=np.float64)
    return jnp.array(w_slack), jnp.array(w_bind)


def sample_gpinn_points(
    net_params, n_int: int, n_b0: int, n_b1: int, n_k0: int, n_k1: int, n_zbc: int,
    par: ModelParams, n_pool: int = 24576, seed: int = 0,
):
    rng = np.random.default_rng(seed)
    n_unif = int(round(0.40 * n_int))
    n_bl = int(round(0.20 * n_int))
    n_rad = n_int - n_unif - n_bl

    uu = _sobol_unit(3, n_unif, seed)
    B_u = par.B_min + 1e-4 + (par.B_max - par.B_min - 2e-4) * uu[:, 0]
    K_u = par.K_min + 1e-3 + (par.K_max - par.K_min - 2e-3) * uu[:, 1]
    z_u = par.z_min + 1e-5 + (par.z_max - par.z_min - 2e-5) * uu[:, 2]

    ub = _sobol_unit(3, n_bl, seed + 500)
    B_bl = par.B_min + 1e-4 + (par.B_max - par.B_min - 2e-4) * ub[:, 0]
    K_bl = par.K_min + 1e-3 + (par.K_max - par.K_min - 2e-3) * ub[:, 1]
    half_bl = n_bl // 2
    bl_w = 0.055
    z_bl = np.concatenate([
        par.z_min + 1e-5 + bl_w * ub[:half_bl, 2],
        par.z_max - 1e-5 - bl_w * ub[half_bl:, 2],
    ])

    up = _sobol_unit(3, n_pool, seed + 1000)
    B_p = par.B_min + 1e-4 + (par.B_max - par.B_min - 2e-4) * up[:, 0]
    K_p = par.K_min + 1e-3 + (par.K_max - par.K_min - 2e-3) * up[:, 1]
    z_p = par.z_min + 1e-5 + (par.z_max - par.z_min - 2e-5) * up[:, 2]

    eval_V = jax.jit(jax.vmap(eval_V_derivs_raw, in_axes=(None, 0, 0, 0, None)), static_argnums=(4,))
    eval_q = jax.jit(jax.vmap(eval_q_derivs_raw, in_axes=(None, 0, 0, 0, None)), static_argnums=(4,))
    half_sig2 = 0.5 * (par.sigma ** 2)

    res_mag = np.empty(n_pool, dtype=np.float64)
    chunk = 4096
    for i in range(0, n_pool, chunk):
        sl = slice(i, min(i + chunk, n_pool))
        bc, kc, zc = jnp.array(B_p[sl]), jnp.array(K_p[sl]), jnp.array(z_p[sl])
        V, VB, VK, Vz, Vzz = eval_V(net_params["V"], bc, kc, zc, par)
        q, qB, qK, qz, qzz = eval_q(net_params["q"], bc, kc, zc, par)
        pol = policies(bc, kc, zc, VB, VK, q, par, tau=0.0, b_mode=0, k_mode=0)
        rV = par.rho * V - pol["H"] - (-par.mu * zc * Vz + half_sig2 * Vzz)
        rq = (
            xi_fn(pol["d"], par) * q - (1.0 - pol["d"]) * par.coupon
            - pol["SB"] * qB - pol["SK"] * qK - (-par.mu * zc * qz + half_sig2 * qzz)
        )
        res_mag[sl] = np.sqrt(16.0 * (np.asarray(rV) / par.rho) ** 2 + 8.0 * (np.asarray(rq) / par.coupon) ** 2)

    weights = (res_mag ** 0.8) + 0.15 * np.mean(res_mag ** 0.8)
    probs = weights / weights.sum()
    idx = rng.choice(n_pool, size=n_rad, replace=False, p=probs)

    B_int = jnp.array(np.concatenate([B_u, B_bl, B_p[idx]]))
    K_int = jnp.array(np.concatenate([K_u, K_bl, K_p[idx]]))
    z_int = jnp.array(np.concatenate([z_u, z_bl, z_p[idx]]))
    w_slack, w_bind = compute_stage_masks(net_params, B_int, K_int, z_int, par, tau_mask=1e-3)

    faces = sample_collocation(2, n_b0, n_b1, n_k0, n_k1, n_zbc, par, seed=seed)
    return (
        B_int, K_int, z_int, w_slack, w_bind,
        faces["B_b0"], faces["K_b0"], faces["z_b0"],
        faces["B_b1"], faces["K_b1"], faces["z_b1"],
        faces["B_k0"], faces["K_k0"], faces["z_k0"],
        faces["B_k1"], faces["K_k1"], faces["z_k1"],
        faces["B_zbc"], faces["K_zbc"], faces["z_zbc"],
    )


def build_gpinn_loss(
    par: ModelParams, tau: float,
    w_V: float = 16.0, w_q: float = 8.0,
    w_gB: float = 0.15, w_gK: float = 0.15,
    w_b0: float = 2.0, w_b1: float = 1.0,
    w_k0: float = 0.5, w_k1: float = 0.5,
    w_neu: float = 6.0, w_mono: float = 1.0,
):
    half_sig2 = 0.5 * (par.sigma ** 2)
    z_scale = par.z_max

    vmap_Vc = jax.vmap(eval_V_costates_single, in_axes=(None, 0, 0, 0, None))
    vmap_V = jax.vmap(eval_V_derivs_raw, in_axes=(None, 0, 0, 0, None))
    vmap_q = jax.vmap(eval_q_derivs_raw, in_axes=(None, 0, 0, 0, None))
    vmap_Vz = jax.vmap(lambda nv, b, k, z: jax.grad(eval_V_raw, argnums=3)(nv, b, k, z, par), in_axes=(None, 0, 0, 0))
    vmap_qz = jax.vmap(lambda nq, b, k, z: jax.grad(eval_q_raw, argnums=3)(nq, b, k, z, par), in_axes=(None, 0, 0, 0))

    def boundary_set(net_params, B, K, z, b_mode, k_mode):
        V, VB, VK, Vz, Vzz = vmap_V(net_params["V"], B, K, z, par)
        q, qB, qK, qz, qzz = vmap_q(net_params["q"], B, K, z, par)
        pol = policies(B, K, z, VB, VK, q, par, tau=tau, b_mode=b_mode, k_mode=k_mode)
        rV = par.rho * V - pol["H"] - (-par.mu * z * Vz + half_sig2 * Vzz)
        rq = (
            xi_fn(pol["d"], par) * q - (1.0 - pol["d"]) * par.coupon
            - pol["SB"] * qB - pol["SK"] * qK - (-par.mu * z * qz + half_sig2 * qzz)
        )
        return rV / par.rho, rq / par.coupon

    def loss_and_aux(
        net_params,
        B_int, K_int, z_int, w_slack, w_bind,
        B_b0, K_b0, z_b0, B_b1, K_b1, z_b1,
        B_k0, K_k0, z_k0, B_k1, K_k1, z_k1,
        B_zbc, K_zbc, z_zbc,
    ):
        V, VB, VK, Vz, Vzz, VBB, VBK, VKK, VBz, VBzz, VKz, VKzz = vmap_Vc(
            net_params["V"], B_int, K_int, z_int, par
        )
        q, qB, qK, qz, qzz = vmap_q(net_params["q"], B_int, K_int, z_int, par)
        pol = policies(B_int, K_int, z_int, VB, VK, q, par, tau=tau, b_mode=0, k_mode=0)
        d, SB, SK, c, H = pol["d"], pol["SB"], pol["SK"], pol["c"], pol["H"]

        # Primal HJB & bond pricing PDE residuals
        rV_i = par.rho * V - H - (-par.mu * z_int * Vz + half_sig2 * Vzz)
        rq_i = (
            xi_fn(d, par) * q - (1.0 - d) * par.coupon
            - SB * qB - SK * qK - (-par.mu * z_int * qz + half_sig2 * qzz)
        )

        # Dual costate PDE residuals: V_B (debt) and V_K (capital / investment Euler)
        ad = a_fn(d, par)
        ell = SB + ad * B_int
        up_c = c ** (-par.nu)
        LzVB = -par.mu * z_int * VBz + half_sig2 * VBzz
        LzVK = -par.mu * z_int * VKz + half_sig2 * VKzz

        RB = -(1.0 - d) * par.coupon + q * ad
        rVB_slack = par.rho * VB - up_c * (RB + ell * qB) - SB * VBB - SK * VBK - LzVB
        rVB_bind = par.rho * VB - (-up_c * (1.0 - d) * par.coupon - ad * VB) - SB * VBB - SK * VBK - LzVB

        # For V_K costate: smooth phi(d, z) using p_def so it matches the homotopy HJB smoothly
        Ff = F_fix(z_int, par)
        ph = (1.0 - pol["p_def"]) + pol["p_def"] * phi_pos(pol["d_pos"], Ff, par)
        yK = y_K_fn(K_int, z_int, par)
        rVK = (
            par.rho * VK
            - up_c * (ph * yK - par.delta_K + 0.5 * par.chi * (SK ** 2) / (K_int ** 2) + ell * qK)
            - SB * VBK - SK * VKK - LzVK
        )

        w_tot = w_slack + w_bind
        denom = jnp.maximum(jnp.sum(w_tot), 1.0)
        l_gB = jnp.sum(w_slack * ((rVB_slack / par.rho) ** 2) + w_bind * ((rVB_bind / par.rho) ** 2)) / denom
        l_gK = jnp.sum(w_tot * ((rVK / par.rho) ** 2)) / denom
        rms_rVB = jnp.sqrt(jnp.sum(w_slack * (rVB_slack ** 2) + w_bind * (rVB_bind ** 2)) / denom)
        rms_rVK = jnp.sqrt(jnp.sum(w_tot * (rVK ** 2)) / denom)

        rVs_b0, rqs_b0 = boundary_set(net_params, B_b0, K_b0, z_b0, 1, 0)
        rVs_b1, rqs_b1 = boundary_set(net_params, B_b1, K_b1, z_b1, -1, 0)
        rVs_k0, rqs_k0 = boundary_set(net_params, B_k0, K_k0, z_k0, 0, 1)
        rVs_k1, rqs_k1 = boundary_set(net_params, B_k1, K_k1, z_k1, 0, -1)
        Vz_bc = vmap_Vz(net_params["V"], B_zbc, K_zbc, z_zbc)
        qz_bc = vmap_qz(net_params["q"], B_zbc, K_zbc, z_zbc)

        l_V = (
            jnp.mean((rV_i / par.rho) ** 2)
            + w_b0 * jnp.mean(rVs_b0 ** 2) + w_b1 * jnp.mean(rVs_b1 ** 2)
            + w_k0 * jnp.mean(rVs_k0 ** 2) + w_k1 * jnp.mean(rVs_k1 ** 2)
        )
        l_q = (
            jnp.mean((rq_i / par.coupon) ** 2)
            + w_b0 * jnp.mean(rqs_b0 ** 2) + w_b1 * jnp.mean(rqs_b1 ** 2)
            + w_k0 * jnp.mean(rqs_k0 ** 2) + w_k1 * jnp.mean(rqs_k1 ** 2)
        )
        l_neu = jnp.mean((z_scale * Vz_bc) ** 2) + jnp.mean((z_scale * qz_bc) ** 2)
        l_mono = jnp.mean(jnp.maximum(0.0, qB) ** 2) + jnp.mean(jnp.maximum(0.0, -qK) ** 2)

        total = w_V * l_V + w_q * l_q + w_gB * l_gB + w_gK * l_gK + w_neu * l_neu + w_mono * l_mono
        aux = {
            "loss": total,
            "rms_rV": jnp.sqrt(jnp.mean(rV_i ** 2)),
            "rms_rq": jnp.sqrt(jnp.mean(rq_i ** 2)),
            "rms_rVB": rms_rVB,
            "rms_rVK": rms_rVK,
            "rms_neu": jnp.sqrt(l_neu),
            "q_min": jnp.min(q),
            "q_max": jnp.max(q),
            "SB_min": jnp.min(SB),
            "SB_max": jnp.max(SB),
            "SK_min": jnp.min(SK),
            "SK_max": jnp.max(SK),
            "mask_frac": jnp.mean(w_tot),
        }
        return total, aux

    return jax.jit(jax.value_and_grad(loss_and_aux, has_aux=True))


def run_gpinn(
    ckpt_in: str,
    out_dir: str,
    tag: str = "final",
    taus: Tuple[float, ...] = (5e-4, 2e-4),
    w_gBs: Tuple[float, ...] = (0.25, 0.25),
    w_gKs: Tuple[float, ...] = (0.25, 0.25),
    iters: Tuple[int, ...] = (500, 600),
    n_ints: Tuple[int, ...] = (4096, 6144),
    seed: int = 888,
) -> str:
    par = ModelParams()
    net_params, cfg = load_ckpt(ckpt_in)
    t_total = time.perf_counter()
    ckpt_out = os.path.join(out_dir, f"pinn_{tag}.pkl")

    print(f"=== Stage 3: Balanced Smooth-Mask Dual-Costate gPINN ({tag}) from {ckpt_in} ===", flush=True)
    B_chk = np.linspace(par.B_min, par.B_max, 21)
    K_chk = np.linspace(par.K_min, par.K_max, 15)
    z_chk = np.linspace(par.z_min, par.z_max, 11)

    for s_idx, (tau, w_gB, w_gK, maxiter, n_int) in enumerate(zip(taus, w_gBs, w_gKs, iters, n_ints)):
        pts = sample_gpinn_points(
            net_params, n_int, 256, 128, 128, 128, 384, par,
            n_pool=max(16384, 4 * n_int), seed=seed + 100 * s_idx,
        )
        vg = build_gpinn_loss(par, tau=tau, w_V=16.0, w_q=8.0, w_gB=w_gB, w_gK=w_gK)

        x0, meta = pack_params(net_params)
        best = {"loss": float("inf"), "x": x0.copy()}
        last_aux = [None]
        cnt = [0]
        t_st = time.perf_counter()

        def fg(x_flat):
            p = unpack_params(x_flat, meta)
            (val, aux), grads = vg(p, *pts)
            vf = float(val)
            gf, _ = pack_params(grads)
            if not np.isfinite(vf) or not np.all(np.isfinite(gf)):
                return 1e12, np.zeros_like(x_flat)
            if vf < best["loss"]:
                best["loss"] = vf
                best["x"] = x_flat.copy()
            last_aux[0] = aux
            return vf, gf

        def cb(_xk):
            cnt[0] += 1
            if cnt[0] == 1 or cnt[0] % 100 == 0:
                a = last_aux[0]
                print(
                    f"[gPINN S{s_idx+1} tau={tau:.1e} wgB={w_gB:.2f} wgK={w_gK:.2f}] iter {cnt[0]:4d}/{maxiter} | "
                    f"loss={float(a['loss']):.3e} rV={float(a['rms_rV']):.2e} rq={float(a['rms_rq']):.2e} "
                    f"rVB={float(a['rms_rVB']):.2e} rVK={float(a['rms_rVK']):.2e} "
                    f"q=[{float(a['q_min']):.3f},{float(a['q_max']):.3f}] t={time.perf_counter()-t_st:.1f}s",
                    flush=True,
                )

        res = minimize(
            fg, x0, method="L-BFGS-B", jac=True, callback=cb,
            options={"maxiter": maxiter, "maxfun": int(maxiter * 2.5), "ftol": 1e-14, "gtol": 1e-9, "maxcor": 50},
        )
        net_params = unpack_params(best["x"], meta)

        ev = evaluate_raw_on_grid(net_params, B_chk, K_chk, z_chk, par, tau=0.0)
        print(
            f"[gPINN S{s_idx+1} DONE iters={res.nit}] exact tau=0 (21x15x11): "
            f"RMS(rV)={np.sqrt(np.mean(ev['rV']**2)):.2e} (med {np.median(np.abs(ev['rV'])):.2e}) | "
            f"RMS(rq)={np.sqrt(np.mean(ev['rq']**2)):.2e} (med {np.median(np.abs(ev['rq'])):.2e})",
            flush=True,
        )

        cfg_out = dict(cfg)
        cfg_out.update(
            tag=tag, gpinn_stage=s_idx + 1, gpinn_taus=list(taus),
            gpinn_w_gBs=list(w_gBs), gpinn_w_gKs=list(w_gKs),
            elapsed_sec=cfg.get("elapsed_sec", 0.0) + (time.perf_counter() - t_total),
        )
        save_ckpt(ckpt_out, net_params, cfg_out)

    print(f"=== Stage 3 DONE in {time.perf_counter()-t_total:.1f}s | saved {ckpt_out} ===", flush=True)
    return ckpt_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-in", default=str(REPO_ROOT / "results" / "pinn_stage2_pol.pkl"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results"))
    ap.add_argument("--tag", default="final")
    ap.add_argument("--iters", default="400,500")
    ap.add_argument("--n-ints", default="4096,5120")
    args = ap.parse_args()
    iters_t = tuple(int(x) for x in args.iters.split(","))
    n_ints_t = tuple(int(x) for x in args.n_ints.split(","))
    run_gpinn(args.ckpt_in, args.out, tag=args.tag, iters=iters_t, n_ints=n_ints_t)
