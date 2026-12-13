# 16-Body Transmission Cloak 4x4 Comparison

16-body 2-ring penetrable (transmission) acoustic cloaking study sweeping $\alpha_{\text{reg}} \in \{0, 10^{-3}, 10^{-2}, 10^{-1}\}$ and $N - 1 \in \{5, 10, 15, 20\}$ ($N \in \{6, 11, 16, 21\}$).

## Supplemental Information (not in JSON)
- **Hardware:** Miyabi-G (NVIDIA GH200, 1 GPU per $\alpha_{\text{reg}}$ job).
- **Initial geometry:** Two staggered rings of 8 circles ($R_{\text{in}} = 2.3$, $R_{\text{out}} = 3.45$, $r_0 = 0.38$).
- **Constraints:** Convex diamond bounds $r_{\min} = 0.16$, $R_{\max} = 1.4$; Method 2b clearance barrier $d_{\min} = 0.10$, $d_{\text{buf}} = 0.20$, $\mu = 10^{-3}$.
- **Optimizer:** $W$-metric Barzilai–Borwein (`barzilai_borwein=True`, 8-step non-monotone Armijo), 200 steps.
- **Blind evaluation (`summary.json`, `blind_eval_fields.npz`):** 50 random smooth star-shaped hidden objects ($N - 1 = 5$, same $k_1 = 5.0, \lambda = 1.0$) inside the unit disk, evaluated at $n_{\text{ref}} = 72$.
- **Reproduce / replace:**
  ```bash
  uv run biem-helmholtz-2d optimize --objective cloak16 --k-interior 5.0 --move-centers --free-radius --barzilai-borwein --n-steps 200 --no-save-near-field --out optimization/cloak_16body_4x4
  uv run biem-helmholtz-2d eval-cloak --path optimization/cloak_16body_4x4
  uv run biem-helmholtz-2d plot-optimize --path optimization/cloak_16body_4x4
  uv run biem-helmholtz-2d plot-eval-cloak optimization/cloak_16body_4x4/alpha_reg_0/n_modes_5 optimization/cloak_16body_4x4/alpha_reg_1e-1/n_modes_20 --out optimization/cloak_16body_4x4/plots_a1e-1_N21_vs_a0_N6
  ```
