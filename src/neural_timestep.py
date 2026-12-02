"""
neural_timestep.py -- Stage 1: Grid-Free 3D Neural Implicit Time-Stepping Solver
for the continuous-time sovereign partial default model with capital accumulation.

Mirrors the joint implicit time stepping of the finite-difference solver on 3D Sobol + RAD
collocation points with exact (tau = 0) Hamiltonian policies, selecting the unique
finite-horizon-limit equilibrium and eliminating growing-bubble modes (q_B > 0, SB > 0).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from model import ModelParams, policies, xi_fn, u_fn, initial_guess_analytical
from nets import (
    init_nets,
    eval_V_raw,
    eval_q_raw,
    eval_V_derivs_raw,
    eval_q_derivs_raw,
    pack_params,
    unpack_params,
    adam_init,
    adam_step,
    save_ckpt,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sobol_unit(d: int, n: int, seed: int) -> np.ndarray:
    eng = qmc.Sobol(d=d, scramble=True, seed=seed)
    m_pow = int(math.ceil(math.log2(max(n, 2))))
    return eng.random_base2(m_pow)[:n]


def sample_collocation(
    n_int: int, n_b0: int, n_b1: int, n_k0: int, n_k1: int, n_zbc: int,
    par: ModelParams, seed: int = 0,
):
    """Uniform 3D Sobol interior + B=0, B=Bmax, K=Kmin, K=Kmax state-constraint faces
    + z=+/-z_max Neumann boundary faces.
    """
    u = _sobol_unit(3, n_int, seed)
    B_int = par.B_min + 1e-4 + (par.B_max - par.B_min - 2e-4) * u[:, 0]
    K_int = par.K_min + 1e-3 + (par.K_max - par.K_min - 2e-3) * u[:, 1]
    z_int = par.z_min + 1e-5 + (par.z_max - par.z_min - 2e-5) * u[:, 2]

    # B = 0 face (K interior, z full)
    u_b0 = _sobol_unit(2, n_b0, seed + 10)
    B_b0 = np.full(n_b0, par.B_min)
    K_b0 = par.K_min + 1e-3 + (par.K_max - par.K_min - 2e-3) * u_b0[:, 0]
    z_b0 = par.z_min + (par.z_max - par.z_min) * u_b0[:, 1]

    # B = B_max face
    u_b1 = _sobol_unit(2, n_b1, seed + 20)
    B_b1 = np.full(n_b1, par.B_max)
    K_b1 = par.K_min + 1e-3 + (par.K_max - par.K_min - 2e-3) * u_b1[:, 0]
    z_b1 = par.z_min + (par.z_max - par.z_min) * u_b1[:, 1]

    # K = K_min face
    u_k0 = _sobol_unit(2, n_k0, seed + 30)
    B_k0 = par.B_min + 1e-4 + (par.B_max - par.B_min - 2e-4) * u_k0[:, 0]
    K_k0 = np.full(n_k0, par.K_min)
    z_k0 = par.z_min + (par.z_max - par.z_min) * u_k0[:, 1]

    # K = K_max face
    u_k1 = _sobol_unit(2, n_k1, seed + 40)
    B_k1 = par.B_min + 1e-4 + (par.B_max - par.B_min - 2e-4) * u_k1[:, 0]
    K_k1 = np.full(n_k1, par.K_max)
    z_k1 = par.z_min + (par.z_max - par.z_min) * u_k1[:, 1]

    # z = +/- z_max Neumann faces
    n_half = n_zbc // 2
    u_zm = _sobol_unit(2, n_half, seed + 50)
    u_zp = _sobol_unit(2, n_zbc - n_half, seed + 60)
    B_zbc = np.concatenate([
        par.B_min + (par.B_max - par.B_min) * u_zm[:, 0],
        par.B_min + (par.B_max - par.B_min) * u_zp[:, 0],
    ])
    K_zbc = np.concatenate([
        par.K_min + (par.K_max - par.K_min) * u_zm[:, 1],
        par.K_min + (par.K_max - par.K_min) * u_zp[:, 1],
    ])
    z_zbc = np.concatenate([np.full(n_half, par.z_min), np.full(n_zbc - n_half, par.z_max)])

    return dict(
        B_int=jnp.array(B_int), K_int=jnp.array(K_int), z_int=jnp.array(z_int),
        B_b0=jnp.array(B_b0), K_b0=jnp.array(K_b0), z_b0=jnp.array(z_b0),
        B_b1=jnp.array(B_b1), K_b1=jnp.array(K_b1), z_b1=jnp.array(z_b1),
        B_k0=jnp.array(B_k0), K_k0=jnp.array(K_k0), z_k0=jnp.array(z_k0),
        B_k1=jnp.array(B_k1), K_k1=jnp.array(K_k1), z_k1=jnp.array(z_k1),
        B_zbc=jnp.array(B_zbc), K_zbc=jnp.array(K_zbc), z_zbc=jnp.array(z_zbc),
    )


def sample_rad_collocation(
    net_params, n_int: int, n_b0: int, n_b1: int, n_k0: int, n_k1: int, n_zbc: int,
    par: ModelParams, n_pool: int = 24576, rad_frac: float = 0.5, rad_power: float = 0.8, seed: int = 0,
):
    """Mix of uniform 3D Sobol points and Residual-based Adaptive Distribution (RAD) points."""
    rng = np.random.default_rng(seed)
    n_unif = int(round(n_int * (1.0 - rad_frac)))
    n_rad = n_int - n_unif

    uu = _sobol_unit(3, n_unif, seed)
    B_u = par.B_min + 1e-4 + (par.B_max - par.B_min - 2e-4) * uu[:, 0]
    K_u = par.K_min + 1e-3 + (par.K_max - par.K_min - 2e-3) * uu[:, 1]
    z_u = par.z_min + 1e-5 + (par.z_max - par.z_min - 2e-5) * uu[:, 2]

    up = _sobol_unit(3, n_pool, seed + 1000)
    B_p = par.B_min + 1e-4 + (par.B_max - par.B_min - 2e-4) * up[:, 0]
    K_p = par.K_min + 1e-3 + (par.K_max - par.K_min - 2e-3) * up[:, 1]
    z_p = par.z_min + 1e-5 + (par.z_max - par.z_min - 2e-5) * up[:, 2]

    eval_V = jax.jit(jax.vmap(eval_V_derivs_raw, in_axes=(None, 0, 0, 0, None)), static_argnums=(4,))
    eval_q = jax.jit(jax.vmap(eval_q_derivs_raw, in_axes=(None, 0, 0, 0, None)), static_argnums=(4,))

    res_mag = np.empty(n_pool, dtype=np.float64)
    half_sig2 = 0.5 * (par.sigma ** 2)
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
        res_mag[sl] = np.sqrt((np.asarray(rV) / par.rho) ** 2 + (np.asarray(rq) / par.coupon) ** 2)

    weights = (res_mag ** rad_power) + 0.15 * np.mean(res_mag ** rad_power)
    probs = weights / weights.sum()
    idx = rng.choice(n_pool, size=n_rad, replace=False, p=probs)

    base = sample_collocation(2, n_b0, n_b1, n_k0, n_k1, n_zbc, par, seed=seed)
    base["B_int"] = jnp.array(np.concatenate([B_u, B_p[idx]]))
    base["K_int"] = jnp.array(np.concatenate([K_u, K_p[idx]]))
    base["z_int"] = jnp.array(np.concatenate([z_u, z_p[idx]]))
    return base


def warmup_prior(net_params, par: ModelParams, steps: int = 400, q_init: str = "static", seed: int = 0):
    pts = sample_collocation(4096, 128, 128, 128, 128, 256, par, seed=seed)
    B_all = jnp.concatenate([pts["B_int"], pts["B_b0"], pts["B_b1"], pts["B_k0"], pts["B_k1"], pts["B_zbc"]])
    K_all = jnp.concatenate([pts["K_int"], pts["K_b0"], pts["K_b1"], pts["K_k0"], pts["K_k1"], pts["K_zbc"]])
    z_all = jnp.concatenate([pts["z_int"], pts["z_b0"], pts["z_b1"], pts["z_k0"], pts["z_k1"], pts["z_zbc"]])
    V_tgt, q_tgt = initial_guess_analytical(B_all, K_all, z_all, par, q_mode=q_init)

    def prior_loss(p):
        Vp = jax.vmap(eval_V_raw, in_axes=(None, 0, 0, 0, None))(p["V"], B_all, K_all, z_all, par)
        qp = jax.vmap(eval_q_raw, in_axes=(None, 0, 0, 0, None))(p["q"], B_all, K_all, z_all, par)
        return jnp.mean((Vp - V_tgt) ** 2) + 4.0 * jnp.mean((qp - q_tgt) ** 2)

    vg = jax.jit(jax.value_and_grad(prior_loss))
    state = adam_init(net_params)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        lr = 5e-3 * (0.1 ** (step / steps))
        val, grads = vg(net_params)
        net_params, state, _ = adam_step(net_params, grads, state, lr)
    print(f"[Warmup ({q_init})] {steps} steps in {time.perf_counter()-t0:.2f}s | MSE={float(val):.3e}", flush=True)
    return net_params


def build_step_solvers(
    par: ModelParams, w_b0: float = 1.5, w_b1: float = 1.0,
    w_k0: float = 0.5, w_k1: float = 0.5, w_neu: float = 2.0,
):
    half_sig2 = 0.5 * (par.sigma ** 2)
    z_scale = par.z_max

    vmap_V = jax.vmap(eval_V_derivs_raw, in_axes=(None, 0, 0, 0, None))
    vmap_q = jax.vmap(eval_q_derivs_raw, in_axes=(None, 0, 0, 0, None))
    vmap_Vz = jax.vmap(lambda nv, b, k, z: jax.grad(eval_V_raw, argnums=3)(nv, b, k, z, par), in_axes=(None, 0, 0, 0))
    vmap_qz = jax.vmap(lambda nq, b, k, z: jax.grad(eval_q_raw, argnums=3)(nq, b, k, z, par), in_axes=(None, 0, 0, 0))

    @jax.jit
    def compute_targets(
        net_V, net_q,
        B_int, K_int, z_int,
        B_b0, K_b0, z_b0, B_b1, K_b1, z_b1,
        B_k0, K_k0, z_k0, B_k1, K_k1, z_k1,
        B_zbc, K_zbc, z_zbc,
    ):
        def one_set(B, K, z, b_mode, k_mode):
            V, VB, VK, Vz, Vzz = vmap_V(net_V, B, K, z, par)
            q, qB, qK, qz, qzz = vmap_q(net_q, B, K, z, par)
            pol = policies(B, K, z, VB, VK, q, par, tau=0.0, b_mode=b_mode, k_mode=k_mode)
            SB, SK, c, d, H = pol["SB"], pol["SK"], pol["c"], pol["d"], pol["H"]
            u = u_fn(c, par.nu)
            LzV = -par.mu * z * Vz + half_sig2 * Vzz
            Lzq = -par.mu * z * qz + half_sig2 * qzz
            rV = par.rho * V - H - LzV
            rq = xi_fn(d, par) * q - (1.0 - d) * par.coupon - SB * qB - SK * qK - Lzq
            return dict(V=V, q=q, SB=SB, SK=SK, u=u, d=d, xi=xi_fn(d, par), rV=rV, rq=rq)

        ti = one_set(B_int, K_int, z_int, 0, 0)
        tb0 = one_set(B_b0, K_b0, z_b0, 1, 0)
        tb1 = one_set(B_b1, K_b1, z_b1, -1, 0)
        tk0 = one_set(B_k0, K_k0, z_k0, 0, 1)
        tk1 = one_set(B_k1, K_k1, z_k1, 0, -1)
        Vz_bc = vmap_Vz(net_V, B_zbc, K_zbc, z_zbc)
        qz_bc = vmap_qz(net_q, B_zbc, K_zbc, z_zbc)

        stats = dict(
            rms_rV=jnp.sqrt(jnp.mean(ti["rV"] ** 2)),
            rms_rq=jnp.sqrt(jnp.mean(ti["rq"] ** 2)),
            rms_Vz_bc=jnp.sqrt(jnp.mean((z_scale * Vz_bc) ** 2)),
            rms_qz_bc=jnp.sqrt(jnp.mean((z_scale * qz_bc) ** 2)),
            q_min=jnp.min(ti["q"]),
            q_max=jnp.max(ti["q"]),
            SB_min=jnp.min(ti["SB"]),
            SB_max=jnp.max(ti["SB"]),
            SK_min=jnp.min(ti["SK"]),
            SK_max=jnp.max(ti["SK"]),
            frac_d=jnp.mean(ti["d"] > 1e-9),
        )
        return ti, tb0, tb1, tk0, tk1, stats

    def loss_V_step(
        net_V, dt,
        B_int, K_int, z_int, V_i, SB_i, SK_i, u_i,
        B_b0, K_b0, z_b0, V_b0, SB_b0, SK_b0, u_b0,
        B_b1, K_b1, z_b1, V_b1, SB_b1, SK_b1, u_b1,
        B_k0, K_k0, z_k0, V_k0, SB_k0, SK_k0, u_k0,
        B_k1, K_k1, z_k1, V_k1, SB_k1, SK_k1, u_k1,
        B_zbc, K_zbc, z_zbc,
    ):
        inv_dt = 1.0 / dt
        coeff = par.rho + inv_dt

        def mse_set(B, K, z, V_old, SB_old, SK_old, u_old):
            V, VB, VK, Vz, Vzz = vmap_V(net_V, B, K, z, par)
            LzV = -par.mu * z * Vz + half_sig2 * Vzz
            res = (coeff * V - u_old - SB_old * VB - SK_old * VK - LzV - inv_dt * V_old) / coeff
            return jnp.mean(res ** 2)

        l_i = mse_set(B_int, K_int, z_int, V_i, SB_i, SK_i, u_i)
        l_b0 = mse_set(B_b0, K_b0, z_b0, V_b0, SB_b0, SK_b0, u_b0)
        l_b1 = mse_set(B_b1, K_b1, z_b1, V_b1, SB_b1, SK_b1, u_b1)
        l_k0 = mse_set(B_k0, K_k0, z_k0, V_k0, SB_k0, SK_k0, u_k0)
        l_k1 = mse_set(B_k1, K_k1, z_k1, V_k1, SB_k1, SK_k1, u_k1)
        Vz_bc = vmap_Vz(net_V, B_zbc, K_zbc, z_zbc)
        return l_i + w_b0 * l_b0 + w_b1 * l_b1 + w_k0 * l_k0 + w_k1 * l_k1 + w_neu * jnp.mean((z_scale * Vz_bc) ** 2)

    def loss_q_step(
        net_q, dt,
        B_int, K_int, z_int, q_i, SB_i, SK_i, d_i, xi_i,
        B_b0, K_b0, z_b0, q_b0, SB_b0, SK_b0, d_b0, xi_b0,
        B_b1, K_b1, z_b1, q_b1, SB_b1, SK_b1, d_b1, xi_b1,
        B_k0, K_k0, z_k0, q_k0, SB_k0, SK_k0, d_k0, xi_k0,
        B_k1, K_k1, z_k1, q_k1, SB_k1, SK_k1, d_k1, xi_k1,
        B_zbc, K_zbc, z_zbc,
    ):
        inv_dt = 1.0 / dt
        scale = par.coupon + inv_dt

        def mse_set(B, K, z, q_old, SB_old, SK_old, d_old, xi_old):
            q, qB, qK, qz, qzz = vmap_q(net_q, B, K, z, par)
            Lzq = -par.mu * z * qz + half_sig2 * qzz
            res = (
                (xi_old + inv_dt) * q - (1.0 - d_old) * par.coupon
                - SB_old * qB - SK_old * qK - Lzq - inv_dt * q_old
            ) / scale
            return jnp.mean(res ** 2)

        l_i = mse_set(B_int, K_int, z_int, q_i, SB_i, SK_i, d_i, xi_i)
        l_b0 = mse_set(B_b0, K_b0, z_b0, q_b0, SB_b0, SK_b0, d_b0, xi_b0)
        l_b1 = mse_set(B_b1, K_b1, z_b1, q_b1, SB_b1, SK_b1, d_b1, xi_b1)
        l_k0 = mse_set(B_k0, K_k0, z_k0, q_k0, SB_k0, SK_k0, d_k0, xi_k0)
        l_k1 = mse_set(B_k1, K_k1, z_k1, q_k1, SB_k1, SK_k1, d_k1, xi_k1)
        qz_bc = vmap_qz(net_q, B_zbc, K_zbc, z_zbc)
        return l_i + w_b0 * l_b0 + w_b1 * l_b1 + w_k0 * l_k0 + w_k1 * l_k1 + w_neu * jnp.mean((z_scale * qz_bc) ** 2)

    return compute_targets, jax.jit(jax.value_and_grad(loss_V_step)), jax.jit(jax.value_and_grad(loss_q_step))


def lbfgs_substep(net_sub, vg_fn, args, maxiter: int = 20, maxcor: int = 20):
    x0, meta = pack_params(net_sub)
    best = {"loss": float("inf"), "x": x0.copy()}

    def fg(x_flat):
        p = unpack_params(x_flat, meta)
        val, grads = vg_fn(p, *args)
        vf = float(val)
        gf, _ = pack_params(grads)
        if not np.isfinite(vf) or not np.all(np.isfinite(gf)):
            return 1e12, np.zeros_like(x_flat)
        if vf < best["loss"]:
            best["loss"] = vf
            best["x"] = x_flat.copy()
        return vf, gf

    minimize(
        fg, x0, method="L-BFGS-B", jac=True,
        options={"maxiter": maxiter, "maxfun": int(maxiter * 2), "ftol": 1e-13, "gtol": 1e-9, "maxcor": maxcor},
    )
    return unpack_params(best["x"], meta), best["loss"]


def train_neural_timestep(
    out_dir: str,
    width: int = 64,
    depth: int = 4,
    seed: int = 42,
    q_init: str = "static",
    n_steps: int = 100,
    dt0: float = 0.10,
    dt_grow: float = 1.05,
    dt_max: float = 1.5,
    inner_iters: int = 25,
    n_int: int = 4096,
    tag: str = "stage1_nts",
) -> str:
    par = ModelParams()
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, f"pinn_{tag}.pkl")

    net_params = init_nets(seed=seed, width=width, depth=depth)
    n_total = int(pack_params(net_params)[0].size)
    print(f"=== Stage 1: Grid-Free 3D Neural Implicit Time Stepping ({tag}) ===", flush=True)
    print(f"Network: Modified MLP width={width}, depth={depth}, total params={n_total}", flush=True)

    net_params = warmup_prior(net_params, par, steps=400, q_init=q_init, seed=seed)
    compute_targets, vg_V, vg_q = build_step_solvers(par)

    pts = sample_collocation(n_int, 256, 128, 128, 128, 384, par, seed=seed + 1)
    dt = dt0
    T_cum = 0.0
    for k in range(1, n_steps + 1):
        if k > 1 and (k - 1) % 25 == 0:
            pts = sample_rad_collocation(
                net_params, n_int, 256, 128, 128, 128, 384, par,
                n_pool=max(16384, 4 * n_int), rad_frac=0.5, rad_power=0.8, seed=seed + 100 * k,
            )

        ti, tb0, tb1, tk0, tk1, st = compute_targets(
            net_params["V"], net_params["q"],
            pts["B_int"], pts["K_int"], pts["z_int"],
            pts["B_b0"], pts["K_b0"], pts["z_b0"], pts["B_b1"], pts["K_b1"], pts["z_b1"],
            pts["B_k0"], pts["K_k0"], pts["z_k0"], pts["B_k1"], pts["K_k1"], pts["z_k1"],
            pts["B_zbc"], pts["K_zbc"], pts["z_zbc"],
        )
        args_V = (
            dt,
            pts["B_int"], pts["K_int"], pts["z_int"], ti["V"], ti["SB"], ti["SK"], ti["u"],
            pts["B_b0"], pts["K_b0"], pts["z_b0"], tb0["V"], tb0["SB"], tb0["SK"], tb0["u"],
            pts["B_b1"], pts["K_b1"], pts["z_b1"], tb1["V"], tb1["SB"], tb1["SK"], tb1["u"],
            pts["B_k0"], pts["K_k0"], pts["z_k0"], tk0["V"], tk0["SB"], tk0["SK"], tk0["u"],
            pts["B_k1"], pts["K_k1"], pts["z_k1"], tk1["V"], tk1["SB"], tk1["SK"], tk1["u"],
            pts["B_zbc"], pts["K_zbc"], pts["z_zbc"],
        )
        net_params["V"], _ = lbfgs_substep(net_params["V"], vg_V, args_V, maxiter=inner_iters)

        args_q = (
            dt,
            pts["B_int"], pts["K_int"], pts["z_int"], ti["q"], ti["SB"], ti["SK"], ti["d"], ti["xi"],
            pts["B_b0"], pts["K_b0"], pts["z_b0"], tb0["q"], tb0["SB"], tb0["SK"], tb0["d"], tb0["xi"],
            pts["B_b1"], pts["K_b1"], pts["z_b1"], tb1["q"], tb1["SB"], tb1["SK"], tb1["d"], tb1["xi"],
            pts["B_k0"], pts["K_k0"], pts["z_k0"], tk0["q"], tk0["SB"], tk0["SK"], tk0["d"], tk0["xi"],
            pts["B_k1"], pts["K_k1"], pts["z_k1"], tk1["q"], tk1["SB"], tk1["SK"], tk1["d"], tk1["xi"],
            pts["B_zbc"], pts["K_zbc"], pts["z_zbc"],
        )
        net_params["q"], _ = lbfgs_substep(net_params["q"], vg_q, args_q, maxiter=inner_iters)

        T_cum += dt
        if k == 1 or k % 10 == 0 or k == n_steps:
            print(
                f"[NTS k={k:3d}/{n_steps} dt={dt:4.2f} T={T_cum:5.1f}] "
                f"rV={float(st['rms_rV']):.2e} rq={float(st['rms_rq']):.2e} "
                f"q=[{float(st['q_min']):.3f},{float(st['q_max']):.3f}] "
                f"SB=[{float(st['SB_min']):+.3f},{float(st['SB_max']):+.3f}] "
                f"SK=[{float(st['SK_min']):+.3f},{float(st['SK_max']):+.3f}] "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        dt = min(dt * dt_grow, dt_max)

    cfg = dict(
        tag=tag, encoding="raw", width=width, depth=depth, seed=seed, q_init=q_init,
        n_int=n_int, n_steps=n_steps, elapsed_sec=time.perf_counter() - t0,
    )
    save_ckpt(ckpt_path, net_params, cfg)
    print(f"=== Stage 1 DONE in {time.perf_counter()-t0:.1f}s | saved {ckpt_path} ===", flush=True)
    return ckpt_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "results"))
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--q-init", default="static", choices=["static", "one"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--n-int", type=int, default=4096)
    ap.add_argument("--tag", default="stage1_nts")
    args = ap.parse_args()
    train_neural_timestep(
        out_dir=args.out, width=args.width, depth=args.depth, seed=args.seed,
        q_init=args.q_init, n_steps=args.steps, n_int=args.n_int, tag=args.tag,
    )
