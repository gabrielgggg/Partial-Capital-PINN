# Technical Notes: 3D Equilibrium-Informed Dual-Costate gPINN Design

Extending the mesh-free Costate gPINN methodology of [`Partial-Default-PINN`](https://github.com/gabrielgggg/Partial-Default-PINN)
from the 2D endowment model to the 3D sovereign partial default model with endogenous capital accumulation
(Gabriel Mihalache, *Arrears, Investment, and the Persistence of Crises*) introduces three new structural elements
alongside the core PDE challenges of the endowment model.

## 1. Spurious Growing-Bubble Modes in 3D

The 3D bond pricing PDE is
$$\xi(d)\,q = (1 - d)(\lambda + \delta) + S^B q_B + S^K q_K + \mathcal{L}_z q.$$
As in the 2D endowment model, minimizing stationary squared PDE residuals from scratch allows the optimizer to slide
into a rational-expectations bubble ($q_B > 0, S^B > 0$) where expected capital gains sustain an artificially high
bond price.

**Fix (Stage 1 — `src/neural_timestep.py`)**: Mirror the finite-difference joint implicit time stepping on 3D Sobol + RAD
collocation points with exact ($\tau = 0$) Hamiltonian policies:
$$\left(\rho + \tfrac{1}{\Delta t} - \mathcal{A}(S^{B,k}, S^{K,k})\right) V^{k+1} = u(c^k) + \tfrac{V^k}{\Delta t}, \qquad
  \left(\xi(d^k) + \tfrac{1}{\Delta t} - \mathcal{A}(S^{B,k}, S^{K,k})\right) q^{k+1} = (1-d^k)(\lambda+\delta) + \tfrac{q^k}{\Delta t}.$$
Each outer step is strictly coercive, enforces the Feynman–Kac valuation, and decouples into two linear-in-PDE subproblems.
In Stages 2–3, coupled `L-BFGS-B` adds zero-bias economic monotonicity safeguards $\mathbb{E}[\max(0, q_B)^2] + \mathbb{E}[\max(0, -q_K)^2]$.

## 2. Exact & Differentiable 3D Hamiltonian Maximization

With endogenous capital and quadratic adjustment costs $\Phi(i, K) = i + \frac{\chi}{2}(i/K - \delta_K)^2 K$, the static
Hamiltonian maximization chooses $(d, S^B, S^K, c)$ jointly given $(V_B, V_K, q)$:
- **Interior $S^B$ optimum (Proposition 2)**: Closed-form $c^* = (-V_B/q)^{-1/\nu}$, Tobin's $\mathcal{Q} = q V_K / (-V_B)$,
  $S^{K*} = \mathrm{clip}((K/\chi)(\mathcal{Q} - 1), S^K_{\mathrm{lo}}, S^K_{\mathrm{hi}})$, and
  $S^{B*} = (c^* - \mathcal{R} + S^{K*} + \frac{\chi}{2K}(S^{K*})^2)/q$.
- **Constrained $S^B$ optimum** (underwriting standard $\ell \le L(q)$ or state constraints $B \in \{0, \bar B\}$):
  Vectorized safeguarded Newton–bisection solves the strictly concave 1D problem for $S^K$ given $S^B$. Running the
  loop under `jax.lax.stop_gradient` followed by **one** differentiable implicit-function Newton step gives exact
  derivatives $\partial S^K / \partial(V_B, V_K, q)$ with $O(1)$ autodiff overhead.
- **Safe branch differentiation**: All unused `jnp.where` square-root and power branches use double-`where`
  (`safe_sqrt`, `safe_pow`) to guarantee finite, NaN-free gradients across all regimes.

## 3. Dual-Costate gPINN ($V_B$ and $V_K$ / Investment Euler)

With two endogenous state variables $(B, K)$, small ripples in $V$ propagate into **both** $S^B$ (via $V_B$) and
investment $S^K$ / Tobin's $\mathcal{Q}$ (via $V_K / (-V_B)$). By the envelope theorem, the primal HJB residual $R_V$
is only second-order sensitive to errors in $(c^*, S^{B*}, S^{K*})$.

**Fix (Stage 3 — `src/gpinn.py`)**: Enforce **both** exact envelope-theorem costate PDEs simultaneously:
1. **Debt costate ($\partial_B R_V = 0$)** for $V_B$:
   - Slack standard:
     $$\rho V_B - u'(c^*)\big(\mathcal{R}_B(d^*, q) + \ell^* q_B\big) - S^{B*} V_{BB} - S^{K*} V_{BK} - \mathcal{L}_z V_B = 0.$$
   - Binding hard standard ($q < \underline{q}$, $\ell = 0$):
     $$\rho V_B + u'(c^*)(1 - d^*)(\delta + \lambda) + a(d^*) V_B - S^{B*} V_{BB} - S^{K*} V_{BK} - \mathcal{L}_z V_B = 0.$$
2. **Capital costate ($\partial_K R_V = 0$, Investment Euler equation)** for $V_K$ (holds in both slack and binding hard-standard regimes):
   $$\rho V_K - u'(c^*)\left(\phi(d^*, z)\,y_K(K, z) - \delta_K + \frac{\chi}{2 K^2}(S^{K*})^2 + \ell^* q_K\right) - S^{B*} V_{BK} - S^{K*} V_{KK} - \mathcal{L}_z V_K = 0.$$

Both identities are verified to machine precision ($5.55 \times 10^{-17}$) in `tests/test_model.py`, computed efficiently
via forward-over-reverse `jax.jvp` in `eval_V_costates_single`, and weighted by stage-frozen $C^\infty$ smooth masks
away from the lumpy default jump, underwriting transition band, and state-constraint boundaries.
