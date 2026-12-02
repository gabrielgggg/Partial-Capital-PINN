"""
model.py -- Economic primitives and 3D Hamiltonian policy solvers in JAX (float64)
for the continuous-time sovereign partial default model with capital accumulation
(Gabriel Mihalache, "Arrears, Investment, and the Persistence of Crises").

Provides:
  - ModelParams: calibrated parameters of Table 1 / results/final_tfp/best/meta.json
  - Exact 3D Hamiltonian maximizer (Propositions 1 & 2, smooth underwriting standard,
    state constraints on B and K, consumption floor)
  - Smooth homotopy Hamiltonian maximizer (temperature tau -> 0) for coupled PINN training
  - Analytical initial-guess functions (zero FD data used)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class ModelParams:
    """Calibrated parameters of the 3D partial default model with capital (Table 1)."""
    # Fixed parameters
    nu: float = 2.0
    r: float = math.log(1.04)
    lam: float = math.log(1.04)
    kappa: float = 0.7
    delta: float = -math.log(0.88)
    alpha: float = 0.32
    delta_K: float = 0.10

    # Calibrated parameters (results/final_tfp/best/meta.json)
    rho: float = 0.05309786604373105
    g0: float = 0.031811663440375344
    g1: float = 3.653321936240816
    g2: float = 0.04021829497103916
    ztilde: float = -0.34324757463625893
    rho_z: float = 0.7948205742340414
    sig_eps: float = 0.059799819170148795
    chi: float = 1.8287655469151465

    # Smooth underwriting standard
    q_floor: float = 0.40
    q_band: float = 0.03
    l_band: float = 0.10

    # State-space domain & numerical bounds (matching Fortran solver)
    B_min: float = 0.0
    B_max: float = 1.0
    n_sd: float = 2.5
    cmin_frac: float = 0.05
    SB_cap: float = 10.0
    gk_cap: float = 1.0
    F_min: float = 0.10

    @property
    def mu(self) -> float:
        return -math.log(self.rho_z)

    @property
    def sd_z(self) -> float:
        return self.sig_eps / math.sqrt(1.0 - self.rho_z ** 2)

    @property
    def sigma(self) -> float:
        return self.sd_z * math.sqrt(2.0 * self.mu)

    @property
    def z_max(self) -> float:
        return self.n_sd * self.sd_z

    @property
    def z_min(self) -> float:
        return -self.z_max

    @property
    def coupon(self) -> float:
        return self.delta + self.lam

    @property
    def a_full(self) -> float:
        return self.delta - self.kappa * (self.delta + self.lam)

    @property
    def K_star(self) -> float:
        return self.alpha / (self.rho + self.delta_K)

    @property
    def A_prod(self) -> float:
        return self.K_star ** (-self.alpha)

    @property
    def K_min(self) -> float:
        return 0.3 * self.K_star

    @property
    def K_max(self) -> float:
        return 2.4 * self.K_star


def u_fn(c, nu: float):
    """CRRA utility."""
    if nu == 1.0:
        return jnp.log(c)
    return (c ** (1.0 - nu)) / (1.0 - nu)


def safe_pow(x, p):
    """Differentiable power x**p avoiding NaN gradients at x <= 0."""
    pos = x > 1e-18
    xs = jnp.where(pos, x, 1.0)
    return jnp.where(pos, xs ** p, 0.0)


def safe_sqrt(x):
    """Differentiable sqrt(max(x, 0)) avoiding NaN gradients at x <= 0."""
    pos = x > 1e-18
    xs = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.sqrt(xs), 0.0)


def y_pot_fn(K, z, par: ModelParams):
    """Full-repayment output y(K, z) = A * exp(z) * K^alpha."""
    return par.A_prod * jnp.exp(z) * (K ** par.alpha)


def y_K_fn(K, z, par: ModelParams):
    """Marginal product of capital y_K(K, z) = alpha * A * exp(z) * K^(alpha - 1)."""
    return par.alpha * par.A_prod * jnp.exp(z) * (K ** (par.alpha - 1.0))


def F_fix(z, par: ModelParams):
    """Fixed default cost factor F(z) in TFP form: max(F_min, 1 - g2 * max(0, exp(z) - exp(ztilde)))."""
    excess = jnp.maximum(0.0, jnp.exp(z) - math.exp(par.ztilde))
    return jnp.maximum(par.F_min, 1.0 - par.g2 * excess)


def phi_pos(d, Ff, par: ModelParams):
    """Output share kept for d > 0: (1 - g0 * d^g1) * F(z)."""
    return (1.0 - par.g0 * safe_pow(d, par.g1)) * Ff


def a_fn(d, par: ModelParams):
    """Net debt decay rate without issuance: delta - kappa*(delta+lam)*d."""
    return par.delta - par.kappa * par.coupon * d


def xi_fn(d, par: ModelParams):
    """Effective bond discount rate: r + delta - kappa*(delta+lam)*d."""
    return par.r + par.delta - par.kappa * par.coupon * d


def issue_cap_L(q, par: ModelParams):
    """Smooth underwriting standard L(q).
    Returns (capped_mask, L_val) where L_val is finite (1e6) when uncapped.
    """
    qf = par.q_floor
    band = par.q_band
    lband = par.l_band
    if qf <= 0.0:
        return jnp.zeros_like(q, dtype=bool), jnp.full_like(q, 1e6)
    if band <= 0.0:
        capped = q < qf
        return capped, jnp.where(capped, 0.0, 1e6)
    below = q < qf
    in_band = (q >= qf) & (q < qf + band)
    capped = below | in_band
    w_raw = (q - qf) / band
    w = jnp.where(in_band, jnp.clip(w_raw, 0.0, 1.0 - 1e-7), 0.0)
    L_band = jnp.minimum(lband * w / (1.0 - w), 1e6)
    L = jnp.where(below, 0.0, jnp.where(in_band, L_band, 1e6))
    return capped, L


def _best_Sk_fixed_SB(SB_fix, R, q, K, cmin, VK, par: ModelParams, Sk_lo, Sk_hi, n_iter: int = 18):
    """Maximize u(M - Sk - 0.5*(chi/K)*Sk^2) + Sk*VK over Sk in [Sk_lo, Sk_hi]
    subject to c(Sk) >= cmin, where M = R + q*SB_fix.
    Returns (H_part, Sk, c, feasible), where H_part = u(c) + Sk*VK (caller adds SB_fix*VB).
    Uses stop_gradient on the Newton-bisection loop + 1 differentiable Newton step for clean autodiff.
    """
    M = R + q * SB_fix
    chi_k = par.chi / K

    p_lo = Sk_lo + 0.5 * chi_k * (Sk_lo ** 2)
    lo_ok = (M - p_lo) >= (cmin - 1e-12)
    disc = 1.0 + 2.0 * chi_k * (M - cmin)
    disc_ok = disc >= 0.0
    Sk_cap = (safe_sqrt(disc) - 1.0) / chi_k

    a0 = Sk_lo
    b0 = jnp.minimum(Sk_hi, Sk_cap)
    feasible = lo_ok & disc_ok & (a0 <= b0 + 1e-12)
    b0_eff = jnp.maximum(a0, b0)

    # Check boundary derivatives: g(Sk) = -c(Sk)^(-nu)*(1 + chi_k*Sk) + VK (strictly decreasing)
    ca = jnp.maximum(cmin, M - a0 - 0.5 * chi_k * (a0 ** 2))
    ga = -(ca ** (-par.nu)) * (1.0 + chi_k * a0) + VK

    cb = jnp.maximum(cmin, M - b0_eff - 0.5 * chi_k * (b0_eff ** 2))
    gb = -(cb ** (-par.nu)) * (1.0 + chi_k * b0_eff) + VK

    # Safeguarded Newton-bisection in stop_gradient for the root on (a0, b0_eff)
    M_sg = jax.lax.stop_gradient(M)
    chi_k_sg = jax.lax.stop_gradient(chi_k)
    VK_sg = jax.lax.stop_gradient(VK)
    cmin_sg = jax.lax.stop_gradient(cmin)
    a_sg = jax.lax.stop_gradient(a0)
    b_sg = jax.lax.stop_gradient(b0_eff)
    x_sg = 0.5 * (a_sg + b_sg)

    def body(_, state):
        x, a, b = state
        cx = jnp.maximum(cmin_sg * 0.5, M_sg - x - 0.5 * chi_k_sg * (x ** 2))
        fac = 1.0 + chi_k_sg * x
        c_nu = cx ** (-par.nu)
        gx = -c_nu * fac + VK_sg
        a_n = jnp.where(gx > 0.0, x, a)
        b_n = jnp.where(gx > 0.0, b, x)
        gpx = -par.nu * (c_nu / cx) * (fac ** 2) - c_nu * chi_k_sg
        x_newt = x - gx / jnp.minimum(gpx, -1e-20)
        use_newt = (x_newt > a_n) & (x_newt < b_n)
        x_n = jnp.where(use_newt, x_newt, 0.5 * (a_n + b_n))
        return (x_n, a_n, b_n)

    x_root, _, _ = jax.lax.fori_loop(0, n_iter, body, (x_sg, a_sg, b_sg))

    # One differentiable implicit-function Newton step at x_root (preserves exact dSk/d(M, VK))
    cx_r = jnp.maximum(cmin * 0.5, M - x_root - 0.5 * chi_k * (x_root ** 2))
    fac_r = 1.0 + chi_k * x_root
    c_nu_r = cx_r ** (-par.nu)
    gx_r = -c_nu_r * fac_r + VK
    gpx_r = -par.nu * (c_nu_r / cx_r) * (fac_r ** 2) - c_nu_r * chi_k
    x_diff = jnp.clip(x_root - gx_r / jnp.minimum(gpx_r, -1e-20), a0, b0_eff)

    at_a = ga <= 0.0
    at_b = (~at_a) & (gb >= 0.0)
    Sk = jnp.where(at_a, a0, jnp.where(at_b, b0_eff, x_diff))
    c = jnp.maximum(cmin * 0.5, M - Sk - 0.5 * chi_k * (Sk ** 2))
    H_part = u_fn(c, par.nu) + Sk * VK
    H_part = jnp.where(feasible, H_part, -1e10)
    return H_part, Sk, c, feasible


def _best_SB_Sk_given_d(
    d, is_pos, VB, VK, q, B, K, ypot, Ff, par: ModelParams, b_mode: int, k_mode: int
):
    """Exact optimal (SB, SK, c) for a fixed default intensity d.
    Matches Fortran best_Sk_Sb_given_d:
      - Interior SB optimum when feasible
      - Active SB = SB_hi or SB = SB_lo boundary via _best_Sk_fixed_SB
      - Consumption floor c = cmin boundary
    b_mode / k_mode: 0 interior, +1 lower boundary (S >= 0), -1 upper boundary (S <= 0).
    """
    ph = jnp.where(is_pos, phi_pos(d, Ff, par), 1.0)
    ad = a_fn(d, par) * B
    q_safe = jnp.maximum(q, 1e-8)
    R = ph * ypot - par.delta_K * K - (1.0 - d) * par.coupon * B + q_safe * ad
    cmin = par.cmin_frac * ypot
    chi_k = par.chi / K

    capped, Lq = issue_cap_L(q_safe, par)

    # Admissible SK box (keep marginal investment cost 1 + (chi/K)*SK > 0)
    Sk_lo = jnp.maximum(-par.gk_cap * K, -K / par.chi + 1e-8)
    Sk_hi = par.gk_cap * K
    if k_mode == 1:
        Sk_lo = jnp.maximum(0.0, Sk_lo)
    elif k_mode == -1:
        Sk_hi = jnp.minimum(0.0, Sk_hi)

    # Admissible SB box
    SB_lo = jnp.full_like(B, -par.SB_cap)
    SB_hi = jnp.where(capped, jnp.minimum(par.SB_cap, Lq - ad), par.SB_cap)
    if b_mode == 1:
        SB_lo = jnp.maximum(0.0, SB_lo)
    elif b_mode == -1:
        SB_hi = jnp.minimum(0.0, SB_hi)

    box_ok = (SB_lo <= SB_hi + 1e-12) & (Sk_lo <= Sk_hi + 1e-12)
    SB_hi_eff = jnp.maximum(SB_lo, SB_hi)
    Sk_hi_eff = jnp.maximum(Sk_lo, Sk_hi)

    # Candidate 1: Exact interior SB optimum (Proposition 2, part 1)
    neg_VB = VB < -1e-12
    ratio = jnp.where(neg_VB, (-VB) / q_safe, 1.0)
    c_int = jnp.where(neg_VB, ratio ** (-1.0 / par.nu), 1e6)
    Q_tob = jnp.where(neg_VB, (q_safe * VK) / jnp.maximum(-VB, 1e-12), 1.0)
    Sk_int = jnp.clip((K / par.chi) * (Q_tob - 1.0), Sk_lo, Sk_hi_eff)
    SB_int = (c_int - R + Sk_int + 0.5 * chi_k * (Sk_int ** 2)) / q_safe
    int_ok = box_ok & neg_VB & (c_int > cmin) & (SB_int >= SB_lo) & (SB_int <= SB_hi_eff)
    H_int = jnp.where(int_ok, u_fn(jnp.maximum(c_int, cmin * 0.5), par.nu) + SB_int * VB + Sk_int * VK, -1e10)

    # Candidate 2: Active upper SB boundary (SB = SB_hi_eff)
    Hp_hi, Sk_bhi, c_bhi, ok_hi = _best_Sk_fixed_SB(SB_hi_eff, R, q_safe, K, cmin, VK, par, Sk_lo, Sk_hi_eff)
    H_bhi = jnp.where(box_ok & ok_hi, Hp_hi + SB_hi_eff * VB, -1e10)

    # Candidate 3: Active lower SB boundary (SB = SB_lo)
    Hp_lo, Sk_blo, c_blo, ok_lo = _best_Sk_fixed_SB(SB_lo, R, q_safe, K, cmin, VK, par, Sk_lo, Sk_hi_eff)
    H_blo = jnp.where(box_ok & ok_lo, Hp_lo + SB_lo * VB, -1e10)

    # Pick best among (interior, SB_hi, SB_lo)
    use_hi = H_bhi > H_int
    Hb = jnp.where(use_hi, H_bhi, H_int)
    SBb = jnp.where(use_hi, SB_hi_eff, SB_int)
    Skb = jnp.where(use_hi, Sk_bhi, Sk_int)
    cb = jnp.where(use_hi, c_bhi, c_int)

    use_lo = H_blo > Hb
    Hb = jnp.where(use_lo, H_blo, Hb)
    SBb = jnp.where(use_lo, SB_lo, SBb)
    Skb = jnp.where(use_lo, Sk_blo, Skb)
    cb = jnp.where(use_lo, c_blo, cb)

    # Candidate 4: Consumption floor c = cmin (rare, only at extreme low-K / high-B corner)
    p_min = q_safe * SB_lo + R - cmin
    p_max = q_safe * SB_hi_eff + R - cmin
    disc_hi = 1.0 + 2.0 * chi_k * p_max
    disc_lo = 1.0 + 2.0 * chi_k * p_min
    b_c = jnp.minimum(Sk_hi_eff, (safe_sqrt(disc_hi) - 1.0) / chi_k)
    a_c_raw = (safe_sqrt(disc_lo) - 1.0) / chi_k
    a_c = jnp.where(disc_lo >= 0.0, jnp.maximum(Sk_lo, a_c_raw), Sk_lo)
    cfloor_ok = box_ok & (disc_hi >= 0.0) & (a_c <= b_c + 1e-12)
    b_c_eff = jnp.maximum(a_c, b_c)

    Sk_c_opt = jnp.where(neg_VB, jnp.clip((K / par.chi) * (Q_tob - 1.0), a_c, b_c_eff), b_c_eff)
    for Sk_cand in (a_c, b_c_eff, Sk_c_opt):
        SB_cand = jnp.clip((cmin - R + Sk_cand + 0.5 * chi_k * (Sk_cand ** 2)) / q_safe, SB_lo, SB_hi_eff)
        Hc = jnp.where(cfloor_ok, u_fn(cmin, par.nu) + SB_cand * VB + Sk_cand * VK, -1e10)
        better = Hc > Hb
        Hb = jnp.where(better, Hc, Hb)
        SBb = jnp.where(better, SB_cand, SBb)
        Skb = jnp.where(better, Sk_cand, Skb)
        cb = jnp.where(better, cmin, cb)

    feasible = Hb > -1e9
    return Hb, SBb, Skb, cb, feasible


def _d_int_closed(B, ypot, Ff, q, par: ModelParams):
    """Unconstrained optimal d > 0 (Proposition 1)."""
    num = jnp.maximum(0.0, 1.0 - par.kappa * q) * par.coupon * B
    den = par.g0 * par.g1 * Ff * ypot
    rhs = num / den
    return jnp.minimum(1.0, safe_pow(rhs, 1.0 / (par.g1 - 1.0)))


def _solve_d_constrained_golden(
    B, K, ypot, Ff, VB, VK, q, par: ModelParams, b_mode: int, k_mode: int, n_iter: int = 22
):
    """Golden-section maximization of H(d) over d in (0, 1] when the underwriting standard
    or state constraints bind (matches Fortran fallback in best_node_3d).
    """
    invphi = (math.sqrt(5.0) - 1.0) * 0.5
    a0 = jnp.full_like(B, 1e-7)
    b0 = jnp.ones_like(B)
    x1_0 = b0 - invphi * (b0 - a0)
    x2_0 = a0 + invphi * (b0 - a0)

    # Run search in stop_gradient, then re-evaluate at the maximizer for clean autodiff
    B_sg = jax.lax.stop_gradient(B)
    K_sg = jax.lax.stop_gradient(K)
    y_sg = jax.lax.stop_gradient(ypot)
    F_sg = jax.lax.stop_gradient(Ff)
    VB_sg = jax.lax.stop_gradient(VB)
    VK_sg = jax.lax.stop_gradient(VK)
    q_sg = jax.lax.stop_gradient(q)

    def eval_H(d_):
        H_, _, _, _, _ = _best_SB_Sk_given_d(
            d_, True, VB_sg, VK_sg, q_sg, B_sg, K_sg, y_sg, F_sg, par, b_mode, k_mode
        )
        return H_

    f1_0 = eval_H(x1_0)
    f2_0 = eval_H(x2_0)

    def body(_, state):
        a, b, x1, x2, f1, f2 = state
        go_right = f1 <= f2
        a_n = jnp.where(go_right, x1, a)
        b_n = jnp.where(go_right, b, x2)
        x1_n = jnp.where(go_right, x2, b_n - invphi * (b_n - a_n))
        x2_n = jnp.where(go_right, a_n + invphi * (b_n - a_n), x1)
        f1_n = jnp.where(go_right, f2, eval_H(x1_n))
        f2_n = jnp.where(go_right, eval_H(x2_n), f1)
        return (a_n, b_n, x1_n, x2_n, f1_n, f2_n)

    a_f, b_f, _, _, _, _ = jax.lax.fori_loop(0, n_iter, body, (a0, b0, x1_0, x2_0, f1_0, f2_0))
    return jnp.clip(0.5 * (a_f + b_f), 1e-7, 1.0)


def policies(
    B, K, z, VB, VK, q, par: ModelParams, tau: float = 0.0, b_mode: int = 0, k_mode: int = 0
):
    """3D Hamiltonian maximization at (B, K, z) given (VB, VK, q).

    When tau == 0.0: exact optimal policies (matching Fortran best_node_3d).
    When tau > 0.0: smooth homotopy across the lumpy default jump (width O(tau)).
    """
    ypot = y_pot_fn(K, z, par)
    Ff = F_fix(z, par)
    q_safe = jnp.maximum(q, 1e-8)

    # 1. d = 0 candidate
    H0, SB0, SK0, c0, _ = _best_SB_Sk_given_d(
        jnp.zeros_like(B), False, VB, VK, q_safe, B, K, ypot, Ff, par, b_mode, k_mode
    )

    # 2. Closed-form interior default intensity (Proposition 1)
    d_int = _d_int_closed(B, ypot, Ff, q_safe, par)
    H_int, SB_int, SK_int, c_int, _ = _best_SB_Sk_given_d(
        d_int, True, VB, VK, q_safe, B, K, ypot, Ff, par, b_mode, k_mode
    )

    # 3. Constrained default intensity (when underwriting standard / B-boundary / cmin binds)
    capped, Lq = issue_cap_L(q_safe, par)
    ad_int = a_fn(d_int, par) * B
    cmin = par.cmin_frac * ypot
    need_con = (capped & (SB_int >= Lq - ad_int - 1e-9)) | (c_int <= cmin * (1.0 + 1e-8)) | (b_mode != 0)
    d_con = _solve_d_constrained_golden(B, K, ypot, Ff, VB, VK, q_safe, par, b_mode, k_mode, n_iter=28)
    H_con, SB_con, SK_con, c_con, _ = _best_SB_Sk_given_d(
        d_con, True, VB, VK, q_safe, B, K, ypot, Ff, par, b_mode, k_mode
    )

    # 4. Full default candidate d = 1
    H_1, SB_1, SK_1, c_1, _ = _best_SB_Sk_given_d(
        jnp.ones_like(B), True, VB, VK, q_safe, B, K, ypot, Ff, par, b_mode, k_mode
    )

    # Best d > 0 candidate
    use_con = need_con & (H_con > H_int)
    H_pos = jnp.where(use_con, H_con, H_int)
    SB_pos = jnp.where(use_con, SB_con, SB_int)
    SK_pos = jnp.where(use_con, SK_con, SK_int)
    c_pos = jnp.where(use_con, c_con, c_int)
    d_pos = jnp.where(use_con, d_con, d_int)

    use_1 = H_1 > H_pos
    H_pos = jnp.where(use_1, H_1, H_pos)
    SB_pos = jnp.where(use_1, SB_1, SB_pos)
    SK_pos = jnp.where(use_1, SK_1, SK_pos)
    c_pos = jnp.where(use_1, c_1, c_pos)
    d_pos = jnp.where(use_1, jnp.ones_like(B), d_pos)

    zero_B = B <= 1e-12

    if tau > 0.0:
        diff = (H_pos - H0) / tau
        p_def = jnp.where(zero_B, 0.0, jax.nn.sigmoid(diff))
        H = jnp.where(zero_B, H0, H0 + tau * jax.nn.softplus(diff))
        d = p_def * d_pos
        SB = (1.0 - p_def) * SB0 + p_def * SB_pos
        SK = (1.0 - p_def) * SK0 + p_def * SK_pos
        c = (1.0 - p_def) * c0 + p_def * c_pos
    else:
        choose_pos = (~zero_B) & (H_pos > H0)
        p_def = choose_pos.astype(jnp.float64)
        H = jnp.where(choose_pos, H_pos, H0)
        d = jnp.where(choose_pos, d_pos, 0.0)
        SB = jnp.where(choose_pos, SB_pos, SB0)
        SK = jnp.where(choose_pos, SK_pos, SK0)
        c = jnp.where(choose_pos, c_pos, c0)

    return dict(
        H=H, SB=SB, SK=SK, c=c, d=d, p_def=p_def,
        H0=H0, Hpos=H_pos, d_pos=d_pos, SB0=SB0, SBpos=SB_pos, SK0=SK0, SKpos=SK_pos,
    )


def initial_guess_analytical(B, K, z, par: ModelParams, q_mode: str = "static"):
    """Analytical initial guess for 3D (B, K, z) model (uses ZERO FD data)."""
    ypot = y_pot_fn(K, z, par)
    c0 = jnp.maximum(ypot - par.delta_K * K - par.rho * B, par.cmin_frac * ypot)
    V0 = u_fn(c0, par.nu) / par.rho
    if q_mode == "one":
        q0 = jnp.full_like(B, 0.99)
    else:
        Ff = F_fix(z, par)
        dint = _d_int_closed(B, ypot, Ff, jnp.ones_like(B), par)
        q0 = (1.0 - dint) * par.coupon / xi_fn(dint, par)
        q0 = jnp.clip(q0, 0.05, 0.995)
    return V0, q0
