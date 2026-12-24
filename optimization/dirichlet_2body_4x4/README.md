# 2-Scatterer Dirichlet 4x4 Comparison

2-body sound-soft (Dirichlet) point-field minimization study sweeping $\alpha_{\text{reg}} \in \{0, 10^{-2}, 10^{-1}, 1\}$ and maximum Fourier degree $N \in \{5, 10, 15, 20\}$.

## Supplemental Information (not in JSON)
- **Optimizer:** Normalized $W$-metric steepest descent (`barzilai_borwein=False`, `lbfgs=False`), 50 steps, fixed centers (`move_centers=False`), fixed mean radius (`free_radius=False`), radial lower bound $r_{\min} = \delta = 0.1$ ($\sum_m \sqrt{a_m^2 + b_m^2} \le 0.9$).
- **Hardware:** NVIDIA GeForce RTX 4070 SUPER (CUDA).
- **Reproduce / replace:**
  ```bash
  uv run biem-helmholtz-2d optimize --objective point --n-steps 50 --out optimization/dirichlet_2body_4x4
  uv run biem-helmholtz-2d plot-optimize --overwrite --path optimization/dirichlet_2body_4x4
  ```
