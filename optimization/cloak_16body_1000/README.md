# 16-Body Transmission Cloak 1000-Step Comparison

Long-horizon comparison of $\alpha_{\text{reg}} = 0$ (`r16_k25_bb_1000_a0`) vs. $\alpha_{\text{reg}} = 10^{-2}$ (`r16_k25_bb_1000_a1e-2`) at $N - 1 = 15$ ($N = 16$) over 1000 Barzilai–Borwein steps.

## Supplemental Information (not in JSON)
- **Hardware:** Miyabi-G (NVIDIA GH200, ~66 min per run; ~3.95 s/step).
- **Initial geometry:** Two staggered rings of 8 circles ($R_{\text{in}} = 2.3$, $R_{\text{out}} = 3.45$, $r_0 = 0.38$).
- **Constraints:** $r_{\min} = 0.16$, $R_{\max} = 1.4$, clearance barrier $d_{\min} = 0.10$, $d_{\text{buf}} = 0.20$, $\mu = 10^{-3}$.
- **Optimizer:** $W$-metric Barzilai–Borwein (`barzilai_borwein=True`), 1000 steps.
- **Blind evaluation:** 50 random hidden objects inside the unit disk at $n_{\text{ref}} = 72$.
- **Reproduce / replace:**
  ```bash
  uv run biem-helmholtz-2d plot-eval-cloak optimization/cloak_16body_1000/r16_k25_bb_1000_a0 optimization/cloak_16body_1000/r16_k25_bb_1000_a1e-2 --out optimization/cloak_16body_1000/plots
  ```
