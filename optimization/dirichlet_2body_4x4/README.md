# 2-Scatterer Dirichlet 4x4 Comparison

2-body sound-soft (Dirichlet) point-field minimization study sweeping $\alpha_{\text{reg}} \in \{0, 10^{-4}, 10^{-2}, 1\}$ and $N - 1 \in \{3, 6, 9, 12\}$ ($N \in \{4, 7, 10, 13\}$).

## Supplemental Information (not in JSON)
- **Optimizer:** Normalized $W$-metric steepest descent (`barzilai_borwein=False`, `lbfgs=False`), 25 steps, fixed centers (`move_centers=False`), fixed mean radius (`free_radius=False`).
- **Source run:** Originally `optimization/20261117_165807` (preserved in git history).
- **Reproduce / replace:**
  ```bash
  uv run biem-helmholtz-2d optimize --objective point --out optimization/dirichlet_2body_4x4
  uv run biem-helmholtz-2d plot-optimize --path optimization/dirichlet_2body_4x4
  ```
