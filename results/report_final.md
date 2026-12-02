# Partial-Capital-PINN Evaluation Report (`final`)

- Checkpoint: `results/pinn_final.pkl`
- FD Reference: `results/final_tfp/best` (`81 x 41 x 33` grid)
- Continuous-time residuals (exact $\tau=0$): median $|R_V| = 8.77\times 10^{-4}$, median $|R_q| = 2.61\times 10^{-3}$

## Pointwise & Ergodic-Weighted Accuracy vs. FD

| Field | RMSE | Ergodic L1 | Max |
|---|---:|---:|---:|
| `V` | `7.290e-02` | `4.591e-02` | `2.607e-01` |
| `q` | `2.182e-02` | `1.726e-02` | `1.269e-01` |
| `c` | `6.601e-03` | `3.970e-03` | `1.981e-01` |
| `SB` | `2.170e-02` | `9.921e-03` | `2.120e-01` |
| `SK` | `1.672e-02` | `6.199e-03` | `1.988e-01` |
| `inv` | `1.672e-02` | `6.199e-03` | `1.988e-01` |
| `TQ` | `1.594e-02` | `4.954e-03` | `1.327e-01` |
| `d` | `5.500e-02` | `1.082e-02` | `7.306e-01` |
| `spread` | `3.142e-02` | `3.608e-03` | `2.653e-01` |

## Annual-Accounting Moments (Common Productivity Paths)

| Moment | Data | FD | PINN (NN) | NN - FD |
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
| Spread: mean (untargeted) | 0.053 | 0.0177 | **0.0293** | `+0.0115` |
| Consumption s.d. / output s.d. | 1.000 | 0.7678 | **0.7569** | `-0.0109` |
| Investment / output: mean | — | 0.2147 | **0.2142** | `-0.0004` |
| Capital stock: mean | — | 2.2132 | **2.2017** | `-0.0115` |
| Corr(I, Y) | — | 0.9253 | **0.9244** | `-0.0009` |
| Calibration loss | — | 0.4653 | **0.7030** | `+0.2377` |

## Default Episode Dynamics

| Episode Statistic | FD | PINN (NN) | NN - FD |
|---|---:|---:|---:|
| Number of episodes | 2597 | 2967 | `+370` |
| Mean duration (years) | 7.35 | **7.97** | `+0.62` |
| Median duration (years) | 3.50 | **3.30** | `-0.20` |
| Share > 2 years | 0.712 | **0.684** | `-0.028` |
