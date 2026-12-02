# Partial-Capital-PINN

> **Note:** Mesh-free 3D Dual-Costate Physics-Informed Neural Network (gPINN) solver in JAX (`float64`) for the
> continuous-time sovereign partial default model with endogenous capital accumulation of Gabriel Mihalache
> (*Arrears, Investment, and the Persistence of Crises*), benchmarked against the Fortran finite-difference (FD)
> upwind solution. Extends [`gabrielgggg/Partial-Default-PINN`](https://github.com/gabrielgggg/Partial-Default-PINN)
> from 2D $(B, z)$ to 3D $(B, K, z)$ with **both** debt ($V_B$) and capital ($V_K$ / investment Euler) costate PDEs.

The full report (tables and vector comparison figures) is [`report/report.pdf`](report/report.pdf).
Design notes and 3D equilibrium-specific lessons are in [`NOTES.md`](NOTES.md).

## Method

The solver is 100% grid-free and trained strictly from an analytical initial guess (`initial_guess_analytical`, using
**no** FD data during initialization or training):

1. **3D Architecture (`src/nets.py`)**: Two separate **Modified MLPs** (Wang, Teng, and Perdikaris 2021; width 64,
   depth 4, `tanh`, 26,626 parameters total in `float64`) for $V(B, K, z)$ and $q(B, K, z)$ on linearly normalized
   inputs $(\tilde B, \tilde K, \tilde z) \in [-1, 1]^3$, with economic output heads
   $V = V_{\mathrm{ss}} - 1.5 B + 0.5(K - K^*) + \mathcal{N}_V$ and $q = \sigma(2 + \mathcal{N}_q) \in (0, 1)$,
   explicit state-constraint faces at $B \in \{0, \bar B\}$ and $K \in \{K_{\min}, K_{\max}\}$, and explicit Neumann
   boundary faces $V_z = q_z = 0$ at $z = \pm \bar z$.
2. **Exact & Differentiable 3D Hamiltonian Policies (`src/model.py`)**: $(d^*, S^{B*}, S^{K*}, c^*)$ are obtained
   directly from the static 3D Hamiltonian maximization (Propositions 1 and 2)—closed-form where $S^B$ is interior,
   and vectorized safeguarded Newton–bisection (with 1-step implicit differentiation) where the smooth underwriting
   standard ($\underline q = 0.40, \omega = 0.03, \bar\ell = 0.10$) or state constraints bind. Verified node-by-node
   against the Fortran kernel across all 101,673 interior nodes (99.9th percentile error $< 10^{-6}$).
3. **Three-Stage Training Pipeline (`src/run_all.py`)**:
   - **Stage 1 — Grid-Free 3D Neural Implicit Time Stepping (`src/neural_timestep.py`)**: Mirrors joint implicit
     time stepping ($\Delta t: 0.10 \to 1.50$, 100 steps) on 3D Sobol + RAD collocation points with exact ($\tau = 0$)
     policies to select the finite-horizon-limit equilibrium and eliminate growing-bubble modes ($q_B > 0, S^B > 0$).
   - **Stage 2 — Coupled Homotopy PINN Polish (`src/polish.py`)**: Joint `float64` `L-BFGS-B` optimization of both
     HJB and pricing residuals while annealing $\tau: 2\times 10^{-3} \to 1.5\times 10^{-4}$ across the lumpy default
     jump, with 3D RAD + $z$-boundary-layer sampling and zero-bias monotonicity guards ($q_B \le 0, q_K \ge 0$).
   - **Stage 3 — Balanced Smooth-Mask Dual-Costate gPINN (`src/gpinn.py`)**: Adds **both** exact envelope-theorem
     costate PDEs—the debt costate $\partial_B R_V = 0$ for $V_B$ and the capital costate / investment Euler PDE
     $\partial_K R_V = 0$ for $V_K$—via forward-over-reverse `jax.jvp` with stage-frozen $C^\infty$ smooth masks.
4. **Evaluation (`src/evaluate.py`, `src/make_final_pdf.py`)**: Evaluates exact ($\tau = 0$) policies on the
   $81 \times 41 \times 33$ Fortran grid, solves the 3D upwind ergodic density $A^\top g = 0$, and compares annual
   moments and **default episode dynamics** on 600 common productivity paths $\times$ 250 years.

## Usage

Install dependencies (for OSC GPUs, install CUDA-enabled `jaxlib`):

```bash
pip install -r requirements.txt
```

Run unit tests (verifying both analytical costate PDEs to $5.55\times 10^{-17}$ and the 3D policy kernel vs. Fortran):

```bash
python tests/test_model.py
```

Run the full 3-stage pipeline locally (or evaluate the included CPU-trained checkpoint directly):

```bash
# Full 3-stage training from analytical initial guess -> evaluation
python src/run_all.py --out results --ref ../partial_capital/results/final_tfp/best

# Or evaluate the included final checkpoint directly (no retraining needed)
python src/evaluate.py --ckpt results/pinn_final.pkl --out results --ref ../partial_capital/results/final_tfp/best --tag final
python src/make_final_pdf.py --nn results/nn_eval_final.npz --out-dir report/figures
```

### Scaling up on OSC GPUs (Ascend / Cardinal)

Ready-to-submit Slurm scripts (`#SBATCH --account=PAS2493`) for wider 3D networks (`width=96`, 16k–20k collocation
points) are included in `cluster/`:

```bash
sbatch cluster/run_ascend.sh    # or cluster/run_cardinal.sh
```

## Results (81 × 41 × 33 Grid, Local CPU Width-64 Checkpoint)

All NN numbers below come from [`results/pinn_final.pkl`](results/pinn_final.pkl) with exact ($\tau = 0$) policies,
benchmarked against the Fortran FD solution (`results/final_tfp/best/`) on 600 common productivity paths $\times$ 250 years:

| Moment | Data | FD (Fortran) | gPINN (3D JAX) | NN $-$ FD |
|---|---:|---:|---:|---:|
| Partial default: frequency | 0.360 | 0.3441 | **0.4510** | `+0.1069` |
| Partial default: mean $\mid d>0$ | 0.380 | 0.4928 | **0.5333** | `+0.0404` |
| Partial default: s.d. $\mid d>0$ | 0.220 | 0.2372 | **0.2555** | `+0.0183` |
| Debt / output: mean | 0.320 | 0.2960 | **0.3663** | `+0.0704` |
| Debt / output: s.d. | 0.180 | 0.1708 | **0.1824** | `+0.0115` |
| Debt service / output: mean | 0.036 | 0.0351 | **0.0385** | `+0.0034` |
| Debt service / output: s.d. | 0.021 | 0.0183 | **0.0169** | `-0.0014` |
| Debt due / output: mean | 0.049 | 0.0494 | **0.0611** | `+0.0118` |
| Spread: s.d. | 0.041 | 0.0271 | **0.0404** | `+0.0133` |
| Output: persistence | 0.890 | 0.8934 | **0.8960** | `+0.0026` |
| Output: s.d. | 0.100 | 0.1203 | **0.1228** | `+0.0025` |
| Investment s.d. / output s.d. | 3.100 | 1.8648 | **1.8985** | `+0.0336` |
| Investment / output: mean | — | 0.2147 | **0.2142** | `-0.0004` |
| Capital stock: mean | — | 2.2132 | **2.2017** | `-0.0115` |
| $\mathrm{Corr}(\log I, \log Y)$ | — | 0.9253 | **0.9244** | `-0.0009` |
| **Episode mean duration (yrs)** | 9.0 | 7.35 | **7.97** | `+0.62` |
| **Episode median duration (yrs)** | — | 3.50 | **3.30** | `-0.20` |
| **Share of episodes $> 2$ yrs** | 0.65 | 0.712 | **0.684** | `-0.028` |

**Pointwise & ergodic-weighted accuracy vs. FD (109,593 3D nodes)**:
- $V(B,K,z)$: ergodic $L_1 = 4.59\times 10^{-2}$ (~0.18%), RMSE $= 7.29\times 10^{-2}$
- $q(B,K,z)$: ergodic $L_1 = 1.73\times 10^{-2}$, RMSE $= 2.18\times 10^{-2}$
- $c(B,K,z)$: ergodic $L_1 = 3.97\times 10^{-3}$, RMSE $= 6.60\times 10^{-3}$
- $S^B(B,K,z)$: ergodic $L_1 = 9.92\times 10^{-3}$, RMSE $= 2.17\times 10^{-2}$
- $S^K(B,K,z)$: ergodic $L_1 = 6.20\times 10^{-3}$, RMSE $= 1.67\times 10^{-2}$
- Tobin's $\mathcal{Q}(B,K,z)$: ergodic $L_1 = 4.95\times 10^{-3}$ (0.5%), RMSE $= 1.59\times 10^{-2}$
- Spread: ergodic $L_1 = 3.61\times 10^{-3}$ (**36 bps**)
- Continuous-time PDE residuals (exact $\tau = 0$): median $|R_V| = 8.77\times 10^{-4}$, median $|R_q| = 2.61\times 10^{-3}$

## Repository Layout

| Path | Contents |
|---|---|
| `src/model.py` | Calibrated 3D parameters (Table 1), exact & homotopy 3D Hamiltonian solvers, analytical prior |
| `src/nets.py` | 3D Modified MLP architecture, autodiff & dual-costate (`jax.jvp`) kernels, Adam & PyTree utils |
| `src/neural_timestep.py` | Stage 1: Grid-free 3D Neural Implicit Time Stepping |
| `src/polish.py` | Stage 2: Coupled Homotopy PINN (`L-BFGS-B` + 3D RAD) |
| `src/gpinn.py` | Stage 3: Balanced Smooth-Mask Dual-Costate ($V_B$ & $V_K$) gPINN |
| `src/run_all.py` | Single-command driver for the full 3-stage pipeline |
| `src/evaluate.py` | 3D FD benchmark comparison, upwind ergodic density, annual moments & default episodes |
| `src/make_final_pdf.py` | Generates publication-clean vector PDF figures for `report/report.pdf` |
| `tests/test_model.py` | Unit tests verifying 3D Hamiltonian policies vs. Fortran and both costate PDE identities |
| `cluster/` | OSC Ascend & Cardinal GPU Slurm scripts (`#SBATCH --account=PAS2493`) |
| `results/` | Trained checkpoint (`pinn_final.pkl`), evaluated 3D arrays (`nn_eval_final.npz`), report (`report_final.md`) |
| `report/` | LaTeX source (`report.tex`), vector figures (`figures/*.pdf`), and compiled `report.pdf` |
