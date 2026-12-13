# Cloaking Optimization Failure Examples

Two failure modes illustrating why both wavenumber/geometry design and moving centers are essential for acoustic cloaking:

1. **`k15_bb/`** (originally `bb_r12_k15_w05`):
   - 12 bodies (2 rings of 6), $k_0 = 1.5, k_1 = 3.0, \lambda = 1.0$, $w_{\text{target}} = 0.5$, $\alpha_{\text{reg}} = 10^{-2}$, $N - 1 = 10$, 250 BB steps (`move_centers=True`, `free_radius=True`, $R_{\max} = 1.8$).
   - Achieves $91.2\%$ field reduction inside the unit disk, but the cloak itself scatters strongly ($\sigma_{\text{cloak}} = 6.32$ vs. bare median $2.32$), giving $-191.8\%$ blind scattering reduction.
2. **`k25_fixed_centers/`** (originally Miyabi `runs_convex_verify/cvx_r16_tight`):
   - 16 bodies (2 rings of 8), $k_0 = 2.5, k_1 = 5.0, \lambda = 1.0$, $w_{\text{target}} = 1.0$, $\alpha_{\text{reg}} = 10^{-2}$, $N - 1 = 10$, **fixed centers** (`move_centers=False`, `free_radius=True`), 236 steps (normalized $W$-metric SD).
   - Achieves $84.9\%$ field reduction inside the unit disk, but fixed centers cannot arrange phase-matched forward cancellation ($\sigma_{\text{cloak}} = 2.98$), giving $-9.7\%$ blind scattering reduction.

## Hardware & Blind Evaluation
- **Hardware:** Miyabi-G (NVIDIA GH200).
- **Blind evaluation:** 50 random smooth star-shaped hidden objects inside the unit disk at $n_{\text{ref}} = 72$.
- **Re-plot:**
  ```bash
  uv run biem-helmholtz-2d plot-eval-cloak optimization/cloak_failure/k15_bb --out optimization/cloak_failure/k15_bb/plots
  uv run biem-helmholtz-2d plot-eval-cloak optimization/cloak_failure/k25_fixed_centers --out optimization/cloak_failure/k25_fixed_centers/plots
  ```
