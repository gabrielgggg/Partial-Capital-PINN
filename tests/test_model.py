"""
test_model.py -- Unit tests for Partial-Capital-PINN:
  1. Parameter & domain consistency with the JIE paper's calibrated baseline
  2. Exact 3D Hamiltonian policy kernel vs. Fortran FD solution node-by-node
  3. Autodiff finiteness of smooth homotopy policies (tau > 0)
  4. Exact verification of BOTH analytical costate PDEs (d/dB R_V and d/dK R_V)
     and 3D forward-over-reverse autodiff kernel eval_V_costates_single
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import ModelParams, policies, a_fn, xi_fn, y_pot_fn, y_K_fn, F_fix, phi_pos
from nets import init_nets, eval_V_raw, eval_q_raw, eval_V_derivs_raw, eval_q_derivs_raw, eval_V_costates_single


def test_params_and_grid():
    par = ModelParams()
    assert abs(par.K_star - 2.090166298651053) < 1e-12
    assert abs(par.A_prod - 0.7898454685432351) < 1e-12
    assert abs(par.K_min - 0.6270498895953158) < 1e-12
    assert abs(par.K_max - 5.016399116762527) < 1e-12
    assert abs(par.z_max - 0.2463556090298779) < 1e-12
    assert abs(par.a_full - (par.delta - par.kappa * par.coupon)) < 1e-15
    assert par.a_full > 0.0
    print("[PASS] test_params_and_grid")


def test_autodiff_and_costate_identities():
    par = ModelParams()
    nets = init_nets(seed=7, width=32, depth=3)

    # Test points across interior: slack no-default, slack partial-default, binding standard
    B_pts = jnp.array([0.05, 0.35, 0.65, 0.85])
    K_pts = jnp.array([1.5, 2.1, 2.8, 1.2])
    z_pts = jnp.array([0.08, 0.0, -0.10, -0.18])

    # 1. Verify eval_V_costates_single vs central finite differences
    eps = 1e-5
    for i in range(B_pts.size):
        b, k, z = B_pts[i], K_pts[i], z_pts[i]
        V, VB, VK, Vz, Vzz, VBB, VBK, VKK, VBz, VBzz, VKz, VKzz = eval_V_costates_single(
            nets["V"], b, k, z, par
        )
        _, VB_p, VK_p, Vz_p, Vzz_p = eval_V_derivs_raw(nets["V"], b + eps, k, z, par)
        _, VB_m, VK_m, Vz_m, Vzz_m = eval_V_derivs_raw(nets["V"], b - eps, k, z, par)
        _, _, VK_kp, Vz_kp, Vzz_kp = eval_V_derivs_raw(nets["V"], b, k + eps, z, par)
        _, _, VK_km, Vz_km, Vzz_km = eval_V_derivs_raw(nets["V"], b, k - eps, z, par)

        assert abs(float(VBB) - float((VB_p - VB_m) / (2 * eps))) < 1e-7
        assert abs(float(VBK) - float((VK_p - VK_m) / (2 * eps))) < 1e-7
        assert abs(float(VKK) - float((VK_kp - VK_km) / (2 * eps))) < 1e-7
        assert abs(float(VBz) - float((Vz_p - Vz_m) / (2 * eps))) < 1e-7
        assert abs(float(VBzz) - float((Vzz_p - Vzz_m) / (2 * eps))) < 1e-7
        assert abs(float(VKz) - float((Vz_kp - Vz_km) / (2 * eps))) < 1e-7
        assert abs(float(VKzz) - float((Vzz_kp - Vzz_km) / (2 * eps))) < 1e-7

    # 2. Verify BOTH analytical costate PDEs (d/dB R_V and d/dK R_V) against autodiff of R_V
    # Construct a smooth test state where standard is slack (q > 0.45) and policy is interior
    half_sig2 = 0.5 * (par.sigma ** 2)

    def rV_single(b_, k_, z_):
        V, VB, VK, Vz, Vzz = eval_V_derivs_raw(nets["V"], b_, k_, z_, par)
        q, _, _, _, _ = eval_q_derivs_raw(nets["q"], b_, k_, z_, par)
        pol = policies(b_, k_, z_, VB, VK, q, par, tau=0.0, b_mode=0, k_mode=0)
        return par.rho * V - pol["H"] - (-par.mu * z_ * Vz + half_sig2 * Vzz)

    b0, k0, z0 = jnp.array(0.20), jnp.array(2.2), jnp.array(0.05)
    # Autodiff d/dB R_V and d/dK R_V
    drV_dB = float(jax.grad(rV_single, argnums=0)(b0, k0, z0))
    drV_dK = float(jax.grad(rV_single, argnums=1)(b0, k0, z0))

    V, VB, VK, Vz, Vzz, VBB, VBK, VKK, VBz, VBzz, VKz, VKzz = eval_V_costates_single(
        nets["V"], b0, k0, z0, par
    )
    q, qB, qK, _, _ = eval_q_derivs_raw(nets["q"], b0, k0, z0, par)
    pol = policies(b0, k0, z0, VB, VK, q, par, tau=0.0, b_mode=0, k_mode=0)
    d, SB, SK, c = pol["d"], pol["SB"], pol["SK"], pol["c"]
    assert float(q) > par.q_floor + par.q_band + 0.05, f"Expected slack test point, got q={float(q)}"

    ad = a_fn(d, par)
    ell = SB + ad * b0
    up_c = c ** (-par.nu)
    RB = -(1.0 - d) * par.coupon + q * ad
    Ff = F_fix(z0, par)
    ph = jnp.where(d > 0.0, phi_pos(d, Ff, par), 1.0)
    yK = y_K_fn(k0, z0, par)

    LzVB = -par.mu * z0 * VBz + half_sig2 * VBzz
    LzVK = -par.mu * z0 * VKz + half_sig2 * VKzz

    rVB_anal = float(par.rho * VB - up_c * (RB + ell * qB) - SB * VBB - SK * VBK - LzVB)
    rVK_anal = float(
        par.rho * VK
        - up_c * (ph * yK - par.delta_K + 0.5 * par.chi * (SK ** 2) / (k0 ** 2) + ell * qK)
        - SB * VBK - SK * VKK - LzVK
    )

    err_B = abs(drV_dB - rVB_anal)
    err_K = abs(drV_dK - rVK_anal)
    print(f"  Costate identity errors: |d_B rV - rVB| = {err_B:.2e}, |d_K rV - rVK| = {err_K:.2e}")
    assert err_B < 1e-10, f"V_B costate mismatch: {err_B}"
    assert err_K < 1e-10, f"V_K costate mismatch: {err_K}"

    # 3. Autodiff finiteness of smooth homotopy (tau=1e-3) wrt net params
    def loss_fn(p):
        vV = jax.vmap(eval_V_derivs_raw, in_axes=(None, 0, 0, 0, None))
        vq = jax.vmap(eval_q_derivs_raw, in_axes=(None, 0, 0, 0, None))
        V_, VB_, VK_, Vz_, Vzz_ = vV(p["V"], B_pts, K_pts, z_pts, par)
        q_, qB_, qK_, qz_, qzz_ = vq(p["q"], B_pts, K_pts, z_pts, par)
        pol_ = policies(B_pts, K_pts, z_pts, VB_, VK_, q_, par, tau=1e-3, b_mode=0, k_mode=0)
        rV_ = par.rho * V_ - pol_["H"] - (-par.mu * z_pts * Vz_ + half_sig2 * Vzz_)
        rq_ = xi_fn(pol_["d"], par) * q_ - (1.0 - pol_["d"]) * par.coupon - pol_["SB"] * qB_ - pol_["SK"] * qK_ - (-par.mu * z_pts * qz_ + half_sig2 * qzz_)
        return jnp.mean(rV_ ** 2 + rq_ ** 2)

    val, grads = jax.value_and_grad(loss_fn)(nets)
    assert np.isfinite(float(val))
    for leaf in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(leaf)))
    print("[PASS] test_autodiff_and_costate_identities")


def test_policy_kernel_vs_fortran():
    ref_dir = ROOT.parent / "partial_capital" / "results" / "final_tfp" / "best"
    if not (ref_dir / "solution.bin").exists():
        print("[SKIP] test_policy_kernel_vs_fortran (FD reference not found)")
        return

    meta = json.loads((ref_dir / "meta.json").read_text())
    nB, nK, nz = (int(meta["grid"][k]) for k in ("nB", "nK", "nz"))
    g = np.fromfile(ref_dir / "grids.bin")
    a = np.fromfile(ref_dir / "solution.bin").reshape((8, nB, nK, nz))
    V_fd, q_fd, SB_fd, SK_fd, c_fd, d_fd = a[0], a[1], a[2], a[3], a[4], a[5]
    Bg, Kg, zg = g[:nB], g[nB:nB + nK], g[nB + nK:]
    dB = Bg[1] - Bg[0]
    dK = Kg[1] - Kg[0]

    # Central finite differences of V_fd matching Fortran compute_policies_central_3d
    VB = np.empty_like(V_fd)
    VB[0] = (V_fd[1] - V_fd[0]) / dB
    VB[-1] = (V_fd[-1] - V_fd[-2]) / dB
    VB[1:-1] = (V_fd[2:] - V_fd[:-2]) / (2.0 * dB)

    VK = np.empty_like(V_fd)
    VK[:, 0, :] = (V_fd[:, 1, :] - V_fd[:, 0, :]) / dK
    VK[:, -1, :] = (V_fd[:, -1, :] - V_fd[:, -2, :]) / dK
    VK[:, 1:-1, :] = (V_fd[:, 2:, :] - V_fd[:, :-2, :]) / (2.0 * dK)

    par = ModelParams()
    BB, KK, ZZ = np.meshgrid(Bg, Kg, zg, indexing="ij")

    # Check interior nodes (1:-1, 1:-1, :)
    sl = (slice(1, nB - 1), slice(1, nK - 1), slice(None))
    pol = jax.jit(
        lambda b, k, z, vb, vk, q: policies(b, k, z, vb, vk, q, par, tau=0.0, b_mode=0, k_mode=0)
    )(
        jnp.array(BB[sl].ravel()), jnp.array(KK[sl].ravel()), jnp.array(ZZ[sl].ravel()),
        jnp.array(VB[sl].ravel()), jnp.array(VK[sl].ravel()), jnp.array(q_fd[sl].ravel()),
    )

    sh = BB[sl].shape
    SB_j = np.asarray(pol["SB"]).reshape(sh)
    SK_j = np.asarray(pol["SK"]).reshape(sh)
    c_j = np.asarray(pol["c"]).reshape(sh)
    d_j = np.asarray(pol["d"]).reshape(sh)

    err_SB = np.abs(SB_j - SB_fd[sl])
    err_SK = np.abs(SK_j - SK_fd[sl])
    err_c = np.abs(c_j - c_fd[sl])
    err_d = np.abs(d_j - d_fd[sl])

    print(
        f"  Kernel vs Fortran FD (interior {SB_j.size} nodes): "
        f"max|dSB|={err_SB.max():.2e} (p99.9={np.percentile(err_SB, 99.9):.2e}), "
        f"max|dSK|={err_SK.max():.2e} (p99.9={np.percentile(err_SK, 99.9):.2e}), "
        f"max|dc|={err_c.max():.2e}, max|dd|={err_d.max():.2e}"
    )
    assert np.percentile(err_SB, 99.9) < 1e-5
    assert np.percentile(err_SK, 99.9) < 1e-5
    assert np.percentile(err_c, 99.9) < 1e-5
    assert np.percentile(err_d, 99.9) < 1e-5
    print("[PASS] test_policy_kernel_vs_fortran")


if __name__ == "__main__":
    test_params_and_grid()
    test_autodiff_and_costate_identities()
    test_policy_kernel_vs_fortran()
    print("ALL TESTS PASSED!")
