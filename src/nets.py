"""
nets.py -- 3D Modified MLP architecture, autodiff derivative & dual-costate kernels,
checkpointing, PyTree packing for SciPy L-BFGS-B, and pure-JAX Adam optimizer.
"""

from __future__ import annotations

import math
import os
import pickle
from typing import Dict, Tuple

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from model import ModelParams, policies, xi_fn


# ----------------------------------------------------------------------------- Modified MLP (3D)


def init_modified_mlp(key, in_dim: int, width: int, depth: int):
    """Modified MLP (Wang, Teng & Perdikaris 2021) with Glorot initialization in float64."""
    keys = jax.random.split(key, depth + 4)

    def linear(k, d_in, d_out, scale=1.0):
        std = scale * math.sqrt(2.0 / (d_in + d_out))
        W = jax.random.normal(k, (d_in, d_out), dtype=jnp.float64) * std
        b = jnp.zeros((d_out,), dtype=jnp.float64)
        return (W, b)

    return {
        "U": linear(keys[0], in_dim, width),
        "V": linear(keys[1], in_dim, width),
        "first": linear(keys[2], in_dim, width),
        "hidden": [linear(keys[3 + i], width, width) for i in range(depth - 1)],
        "out": linear(keys[-1], width, 1, scale=0.2),
    }


def apply_modified_mlp(params, x):
    """Evaluate Modified MLP at a single 3D feature vector x."""
    U = jnp.tanh(x @ params["U"][0] + params["U"][1])
    V = jnp.tanh(x @ params["V"][0] + params["V"][1])
    h = jnp.tanh(x @ params["first"][0] + params["first"][1])
    for W, b in params["hidden"]:
        z_gate = jnp.tanh(h @ W + b)
        h = (1.0 - z_gate) * U + z_gate * V
    return (h @ params["out"][0] + params["out"][1])[0]


def encode_raw(B, K, z, par: ModelParams):
    """Linear normalization of (B, K, z) onto [-1, 1]^3."""
    B_tilde = 2.0 * (B - par.B_min) / (par.B_max - par.B_min) - 1.0
    K_tilde = 2.0 * (K - par.K_min) / (par.K_max - par.K_min) - 1.0
    z_tilde = 2.0 * (z - par.z_min) / (par.z_max - par.z_min) - 1.0
    return jnp.stack([B_tilde, K_tilde, z_tilde], axis=-1)


def init_nets(seed: int = 42, width: int = 64, depth: int = 4):
    """Initialize separate 3D Modified MLPs for V(B, K, z) and q(B, K, z)."""
    key = jax.random.PRNGKey(seed)
    kV, kq = jax.random.split(key)
    return {
        "V": init_modified_mlp(kV, 3, width, depth),
        "q": init_modified_mlp(kq, 3, width, depth),
    }


# ----------------------------------------------------------------------------- Evaluation & Autodiff kernels


def eval_V_raw(net_V, B, K, z, par: ModelParams):
    x = encode_raw(B, K, z, par)
    c_ss = 1.0 - par.delta_K * par.K_star
    V_base = -1.0 / (c_ss * par.rho)
    return V_base - 1.5 * B + 0.5 * (K - par.K_star) + apply_modified_mlp(net_V, x)


def eval_q_raw(net_q, B, K, z, par: ModelParams):
    x = encode_raw(B, K, z, par)
    return jax.nn.sigmoid(2.0 + apply_modified_mlp(net_q, x))


def eval_V_derivs_raw(net_V, B, K, z, par: ModelParams):
    """Return (V, V_B, V_K, V_z, V_zz) at a single (B, K, z)."""
    f = lambda b_, k_, z_: eval_V_raw(net_V, b_, k_, z_, par)
    V = f(B, K, z)
    VB, VK, Vz = jax.grad(f, argnums=(0, 1, 2))(B, K, z)
    fz = lambda z_: jax.grad(f, argnums=2)(B, K, z_)
    Vzz = jax.grad(fz)(z)
    return V, VB, VK, Vz, Vzz


def eval_q_derivs_raw(net_q, B, K, z, par: ModelParams):
    """Return (q, q_B, q_K, q_z, q_zz) at a single (B, K, z)."""
    f = lambda b_, k_, z_: eval_q_raw(net_q, b_, k_, z_, par)
    q = f(B, K, z)
    qB, qK, qz = jax.grad(f, argnums=(0, 1, 2))(B, K, z)
    fz = lambda z_: jax.grad(f, argnums=2)(B, K, z_)
    qzz = jax.grad(fz)(z)
    return q, qB, qK, qz, qzz


def eval_V_costates_single(net_V, B, K, z, par: ModelParams):
    """Compute all derivatives needed for HJB + BOTH costate PDEs (V_B and V_K) at a single (B, K, z):
      (V, V_B, V_K, V_z, V_zz, V_BB, V_BK, V_KK, V_Bz, V_Bzz, V_Kz, V_Kzz)
    Uses forward-over-reverse jax.jvp in B and K over the z-derivatives.
    """
    def V_and_z(b_, k_):
        f_z = lambda zz: eval_V_raw(net_V, b_, k_, zz, par)
        V = f_z(z)
        fz = jax.grad(f_z)
        Vz = fz(z)
        Vzz = jax.grad(fz)(z)
        return V, Vz, Vzz

    (V, Vz, Vzz), (VB, VBz, VBzz) = jax.jvp(V_and_z, (B, K), (1.0, 0.0))
    _, (VK, VKz, VKzz) = jax.jvp(V_and_z, (B, K), (0.0, 1.0))

    def grad_BK(b_, k_):
        return jax.grad(lambda bb, kk: eval_V_raw(net_V, bb, kk, z, par), argnums=(0, 1))(b_, k_)

    _, (VBB, VBK) = jax.jvp(grad_BK, (B, K), (1.0, 0.0))
    _, (_, VKK) = jax.jvp(grad_BK, (B, K), (0.0, 1.0))
    return V, VB, VK, Vz, Vzz, VBB, VBK, VKK, VBz, VBzz, VKz, VKzz


def evaluate_raw_on_grid(
    net_params,
    B_grid: np.ndarray,
    K_grid: np.ndarray,
    z_grid: np.ndarray,
    par: ModelParams,
    tau: float = 0.0,
    chunk: int = 8192,
) -> Dict[str, np.ndarray]:
    """Evaluate trained 3D NN and exact (tau=0) policies on an (nB, nK, nz) grid."""
    nB, nK, nz = B_grid.size, K_grid.size, z_grid.size
    BB, KK, ZZ = np.meshgrid(B_grid, K_grid, z_grid, indexing="ij")
    Bf_np = BB.ravel()
    Kf_np = KK.ravel()
    zf_np = ZZ.ravel()
    N = Bf_np.size

    eval_V = jax.jit(jax.vmap(eval_V_derivs_raw, in_axes=(None, 0, 0, 0, None)), static_argnums=(4,))
    eval_q = jax.jit(jax.vmap(eval_q_derivs_raw, in_axes=(None, 0, 0, 0, None)), static_argnums=(4,))

    V_arr = np.empty(N, dtype=np.float64)
    VB_arr = np.empty(N, dtype=np.float64)
    VK_arr = np.empty(N, dtype=np.float64)
    Vz_arr = np.empty(N, dtype=np.float64)
    Vzz_arr = np.empty(N, dtype=np.float64)
    q_arr = np.empty(N, dtype=np.float64)
    qB_arr = np.empty(N, dtype=np.float64)
    qK_arr = np.empty(N, dtype=np.float64)
    qz_arr = np.empty(N, dtype=np.float64)
    qzz_arr = np.empty(N, dtype=np.float64)

    for i in range(0, N, chunk):
        sl = slice(i, min(i + chunk, N))
        bc, kc, zc = jnp.array(Bf_np[sl]), jnp.array(Kf_np[sl]), jnp.array(zf_np[sl])
        V, VB, VK, Vz, Vzz = eval_V(net_params["V"], bc, kc, zc, par)
        q, qB, qK, qz, qzz = eval_q(net_params["q"], bc, kc, zc, par)
        V_arr[sl] = np.asarray(V); VB_arr[sl] = np.asarray(VB); VK_arr[sl] = np.asarray(VK)
        Vz_arr[sl] = np.asarray(Vz); Vzz_arr[sl] = np.asarray(Vzz)
        q_arr[sl] = np.asarray(q); qB_arr[sl] = np.asarray(qB); qK_arr[sl] = np.asarray(qK)
        qz_arr[sl] = np.asarray(qz); qzz_arr[sl] = np.asarray(qzz)

    sh = (nB, nK, nz)
    V3 = V_arr.reshape(sh); VB3 = VB_arr.reshape(sh); VK3 = VK_arr.reshape(sh)
    Vz3 = Vz_arr.reshape(sh); Vzz3 = Vzz_arr.reshape(sh)
    q3 = q_arr.reshape(sh); qB3 = qB_arr.reshape(sh); qK3 = qK_arr.reshape(sh)
    qz3 = qz_arr.reshape(sh); qzz3 = qzz_arr.reshape(sh)

    SB3 = np.empty(sh, dtype=np.float64)
    SK3 = np.empty(sh, dtype=np.float64)
    c3 = np.empty(sh, dtype=np.float64)
    d3 = np.empty(sh, dtype=np.float64)
    H3 = np.empty(sh, dtype=np.float64)

    # Evaluate policies respecting all 9 (b_mode, k_mode) combinations on faces/edges/interior
    pol_jit = {}
    for bm in (0, 1, -1):
        for km in (0, 1, -1):
            pol_jit[(bm, km)] = jax.jit(
                lambda b_, k_, z_, vb_, vk_, q_, bm_=bm, km_=km: policies(
                    b_, k_, z_, vb_, vk_, q_, par, tau=tau, b_mode=bm_, k_mode=km_
                )
            )

    b_slices = [(1, slice(0, 1)), (0, slice(1, nB - 1)), (-1, slice(nB - 1, nB))]
    k_slices = [(1, slice(0, 1)), (0, slice(1, nK - 1)), (-1, slice(nK - 1, nK))]

    for bm, bs in b_slices:
        for km, ks in k_slices:
            sub_B = jnp.array(BB[bs, ks, :].ravel())
            sub_K = jnp.array(KK[bs, ks, :].ravel())
            sub_z = jnp.array(ZZ[bs, ks, :].ravel())
            sub_VB = jnp.array(VB3[bs, ks, :].ravel())
            sub_VK = jnp.array(VK3[bs, ks, :].ravel())
            sub_q = jnp.array(q3[bs, ks, :].ravel())
            sub_sh = BB[bs, ks, :].shape
            p = pol_jit[(bm, km)](sub_B, sub_K, sub_z, sub_VB, sub_VK, sub_q)
            SB3[bs, ks, :] = np.asarray(p["SB"]).reshape(sub_sh)
            SK3[bs, ks, :] = np.asarray(p["SK"]).reshape(sub_sh)
            c3[bs, ks, :] = np.asarray(p["c"]).reshape(sub_sh)
            d3[bs, ks, :] = np.asarray(p["d"]).reshape(sub_sh)
            H3[bs, ks, :] = np.asarray(p["H"]).reshape(sub_sh)

    half_sig2 = 0.5 * (par.sigma ** 2)
    rV = par.rho * V3 - H3 - (-par.mu * ZZ * Vz3 + half_sig2 * Vzz3)
    rq = (
        np.asarray(xi_fn(jnp.array(d3), par)) * q3
        - (1.0 - d3) * par.coupon
        - SB3 * qB3
        - SK3 * qK3
        - (-par.mu * ZZ * qz3 + half_sig2 * qzz3)
    )
    inv3 = SK3 + par.delta_K * KK
    return dict(
        B=B_grid, K=K_grid, z=z_grid,
        V=V3, VB=VB3, VK=VK3, Vz=Vz3,
        q=q3, qB=qB3, qK=qK3, qz=qz3,
        SB=SB3, SK=SK3, c=c3, d=d3, inv=inv3, H=H3, rV=rV, rq=rq,
    )


# ----------------------------------------------------------------------------- PyTree <-> flat vector, Adam, Checkpointing


def pack_params(params) -> Tuple[np.ndarray, object]:
    leaves, treedef = jax.tree_util.tree_flatten(params)
    shapes = [l.shape for l in leaves]
    flat = np.concatenate([np.asarray(l, dtype=np.float64).ravel() for l in leaves])
    return flat, (treedef, shapes)


def unpack_params(flat: np.ndarray, meta):
    treedef, shapes = meta
    leaves = []
    idx = 0
    for sh in shapes:
        sz = int(np.prod(sh))
        leaves.append(jnp.array(flat[idx:idx + sz].reshape(sh), dtype=jnp.float64))
        idx += sz
    return jax.tree_util.tree_unflatten(treedef, leaves)


def adam_init(params):
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return (m, v, 0)


def adam_step(params, grads, state, lr, beta1=0.9, beta2=0.999, eps=1e-8, max_grad_norm=10.0):
    m, v, t = state
    t = t + 1
    gnorm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)) + 1e-16)
    clip_coef = jnp.minimum(1.0, max_grad_norm / gnorm)
    grads = jax.tree_util.tree_map(lambda g: g * clip_coef, grads)

    m = jax.tree_util.tree_map(lambda m_, g_: beta1 * m_ + (1.0 - beta1) * g_, m, grads)
    v = jax.tree_util.tree_map(lambda v_, g_: beta2 * v_ + (1.0 - beta2) * (g_ ** 2), v, grads)
    m_hat = jax.tree_util.tree_map(lambda m_: m_ / (1.0 - beta1 ** t), m)
    v_hat = jax.tree_util.tree_map(lambda v_: v_ / (1.0 - beta2 ** t), v)
    params = jax.tree_util.tree_map(
        lambda p_, mh_, vh_: p_ - lr * mh_ / (jnp.sqrt(vh_) + eps), params, m_hat, v_hat
    )
    return params, (m, v, t), gnorm


def save_ckpt(path: str, net_params, config: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np_params = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float64), net_params)
    with open(path, "wb") as f:
        pickle.dump({"params": np_params, "config": config}, f)


def load_ckpt(path: str):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    net_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), obj["params"])
    return net_params, obj["config"]
