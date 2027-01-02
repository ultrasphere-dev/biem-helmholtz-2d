from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import array_api_compat.numpy as np_compat
import orjson
from array_api.latest import Array
from array_api_compat import array_namespace
from array_api_shape_check import check_shapes
from ie_circle import NystromInterpolant, trapezoidal_quadrature
from matplotlib import colors as mcolors
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from tqdm import tqdm

from biem_helmholtz_2d._acoustic import plot_near_field_prepare, scattering_dirichlet
from biem_helmholtz_2d._incident import plane_wave, plane_wave_grad, plane_wave_hessian
from biem_helmholtz_2d._objective import (
    field_objective,
    field_objective_derivative,
)
from biem_helmholtz_2d._pairs import off_diagonal_indices
from biem_helmholtz_2d._transmission import (
    far_field_transmission,
    interior_field_transmission,
    near_field_transmission,
    scattering_transmission,
    transmission_field_objective,
    transmission_field_objective_derivative,
)
from biem_helmholtz_2d.optimization._shape import ParameterShape
from biem_helmholtz_2d.optimization._style import (
    CUD_COLORS,
    CUD_HATCHES,
    CUD_MARKERS,
    cud_line_style,
)


def project_coefficients(
    coefficients: Array, /, *, weights: Array | None = None, bound: float | Array = 1.0
) -> Array:
    r"""
    Project Fourier pairs onto $\sum_m\sqrt{a_m^2+b_m^2}\leq1$.

    Parameters
    ----------
    coefficients : Array
        Real cosine and sine coefficients of shape (..., n_modes, 2).
    weights : Array or None
        Positive metric weights of shape (n_modes,). None selects the
        Euclidean projection from the constrained optimization theorem.
    bound : float or Array
        Non-negative upper bound(s) on $\sum_m \sqrt{a_m^2 + b_m^2}$.

    Returns
    -------
    Array
        Metric projection with the same shape. For weights $w_m$, the
        projected radii are $\max(r_m-\lambda/w_m,0)$.

    Examples
    --------
    >>> import array_api_compat.numpy as xp
    >>> project_coefficients(xp.asarray([[3., 0.], [0., 1.]]))
    array([[1., 0.],
           [0., 0.]])

    """
    info = check_shapes("...MC,C", coefficients, (2,), names="coefficients,components")
    # A singleton component axis must not broadcast to a cosine/sine pair.
    if coefficients.shape[-1] != 2:
        raise ValueError("coefficients must contain cosine/sine pairs")
    n_modes = info.unique["M"].shape_broadcasted[0]
    xp = array_namespace(coefficients, weights)
    if not xp.isdtype(coefficients.dtype, "real floating"):
        raise ValueError("coefficients must have a real floating dtype")
    if weights is None:
        weights = xp.ones(n_modes, device=coefficients.device, dtype=coefficients.dtype)
    check_shapes("...MC,M,C", coefficients, weights, (2,), names="coefficients,weights,components")
    weights = xp.broadcast_to(weights, (n_modes,))
    if not bool(xp.all(xp.isfinite(weights) & (weights > 0))):
        raise ValueError("weights must be positive and finite")
    if n_modes == 0:
        return xp.asarray(coefficients, copy=True)
    radii = xp.linalg.vector_norm(coefficients, axis=-1)
    bound_arr = xp.asarray(bound, device=coefficients.device, dtype=coefficients.dtype)
    bound_arr = xp.broadcast_to(bound_arr, radii.shape[:-1])
    weights = xp.broadcast_to(weights, radii.shape)
    order = xp.argsort(weights * radii, axis=-1, descending=True)
    ordered_radii = xp.take_along_axis(radii, order, axis=-1)
    ordered_weights = xp.take_along_axis(weights, order, axis=-1)
    thresholds = (xp.cumulative_sum(ordered_radii, axis=-1) - bound_arr[..., None]) / (
        xp.cumulative_sum(1 / ordered_weights, axis=-1)
    )
    active = ordered_weights * ordered_radii > thresholds
    threshold = xp.clip(xp.max(xp.where(active, thresholds, -xp.inf), axis=-1), min=0)
    scale = xp.clip(radii - threshold[..., None] / weights, min=0) / xp.where(radii > 0, radii, 1)
    return xp.where(
        (bound_arr <= 0)[..., None, None],
        xp.zeros_like(coefficients),
        xp.where(
            (xp.sum(radii, axis=-1) <= bound_arr)[..., None, None],
            coefficients,
            coefficients * scale[..., None],
        ),
    )


def project_star_coefficients(
    a0: Array,
    coefficients: Array,
    /,
    *,
    weights: Array,
    r_min: float,
    r_max: Array,
    w0: float = 1.0,
) -> tuple[Array, Array]:
    r"""
    Exact $W$-metric projection onto the convex star-shaped diamond.

    Solves $\min w_0 (a_0 - \hat{a}_0)^2 + \sum_m w_m \|p_m - \hat{p}_m\|_2^2$
    subject to $a_0 - S \ge r_{\min}$ and $a_0 + S \le R_{\max}$, where
    $S = \sum_m \|p_m\|_2$.

    Parameters
    ----------
    a0 : Array
        Target mean radii of shape (...,).
    coefficients : Array
        Target cosine/sine mode pairs of shape (..., M, 2).
    weights : Array
        Positive mode metric weights of shape (M,).
    r_min : float
        Strict positive lower bound on $r(t)$.
    r_max : Array
        Per-body outer disk upper bound $R_{\max}$ of shape broadcastable to ``a0``.
    w0 : float
        Positive metric weight on ``a0``.

    Returns
    -------
    tuple[Array, Array]
        Projected ``(a0, coefficients)`` with the same shapes as the inputs.

    """
    xp = array_namespace(a0, coefficients, weights, r_max)
    r_max_arr = xp.broadcast_to(xp.asarray(r_max, device=a0.device, dtype=a0.dtype), a0.shape)
    n_modes = coefficients.shape[-2]
    if n_modes == 0:
        return xp.clip(a0, min=r_min, max=r_max_arr), xp.asarray(coefficients, copy=True)
    radii = xp.linalg.vector_norm(coefficients, axis=-1)
    s_hat = xp.sum(radii, axis=-1)
    s_max = xp.clip((r_max_arr - r_min) / 2, min=0)
    s_hi = xp.minimum(s_hat, s_max)
    w_b = xp.broadcast_to(weights, radii.shape)
    order = xp.argsort(w_b * radii, axis=-1, descending=True)
    ordered_radii = xp.take_along_axis(radii, order, axis=-1)
    ordered_weights = xp.take_along_axis(w_b, order, axis=-1)
    cum_radii = xp.cumulative_sum(ordered_radii, axis=-1)
    cum_inv_w = xp.cumulative_sum(1 / ordered_weights, axis=-1)
    wr = ordered_weights * ordered_radii

    def lam_of(s: Array, /) -> Array:
        thr = (cum_radii - s[..., None]) / cum_inv_w
        active = wr > thr
        lam = xp.clip(xp.max(xp.where(active, thr, -xp.inf), axis=-1), min=0)
        return xp.where(s <= 0, wr[..., 0], lam)

    def half_grad(s: Array, /) -> Array:
        return w0 * (xp.clip(r_min + s - a0, min=0) + xp.clip(a0 - r_max_arr + s, min=0)) - lam_of(
            s
        )

    lo = xp.zeros_like(s_hi)
    hi = s_hi
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        pos = half_grad(mid) > 0
        hi = xp.where(pos, mid, hi)
        lo = xp.where(pos, lo, mid)
    zero = xp.zeros_like(s_hi)
    s_star = xp.where(
        half_grad(zero) >= 0, zero, xp.where(half_grad(s_hi) <= 0, s_hi, 0.5 * (lo + hi))
    )
    feasible = (a0 >= r_min + s_hat) & (a0 <= r_max_arr - s_hat)
    a0_proj = xp.where(feasible, a0, xp.clip(a0, min=r_min + s_star, max=r_max_arr - s_star))
    lam_star = lam_of(s_star)
    scale = xp.clip(radii - lam_star[..., None] / w_b, min=0) / xp.where(radii > 0, radii, 1)
    coeffs_proj = xp.where(
        feasible[..., None, None],
        coefficients,
        xp.where(
            (s_star <= 0)[..., None, None],
            xp.zeros_like(coefficients),
            coefficients * scale[..., None],
        ),
    )
    return a0_proj, coeffs_proj


def _clearance_barrier_and_grad(
    centers: Array,
    a0: Array,
    modes: Array,
    target: Array,
    /,
    *,
    min_clearance: float,
    barrier_weight: float,
    barrier_buffer: float,
    eps: float = 1e-4,
) -> tuple[float, Array, Array, Array]:
    r"""
    Evaluate the localized $C^1$ logarithmic clearance barrier and its gradient.

    Uses smooth conservative bounding radii
    $\tilde{R}_a = a_{a,0} + \sum_m \sqrt{a_{a,m}^2 + b_{a,m}^2 + \varepsilon^2}$.
    Returns ``math.inf`` with zero gradients whenever any clearance gap is
    non-positive.
    """
    xp = array_namespace(centers, a0, modes, target)
    n_bodies = centers.shape[0]
    zeros_c = xp.zeros_like(centers)
    zeros_a0 = xp.zeros_like(a0)
    zeros_m = xp.zeros_like(modes)
    smooth_norm = xp.sqrt(xp.sum(modes**2, axis=-1) + eps**2)
    r_tilde = a0[:, 0] + xp.sum(smooth_norm, axis=-1)

    def _phi_and_dphi(gap: Array) -> tuple[Array, Array]:
        active = (gap > 0) & (gap < barrier_buffer)
        safe = xp.where(active, gap, barrier_buffer)
        phi = xp.where(
            active,
            barrier_weight * (-xp.log(safe / barrier_buffer) + safe / barrier_buffer - 1),
            0,
        )
        dphi = xp.where(active, barrier_weight * (-1 / safe + 1 / barrier_buffer), 0)
        return phi, dphi

    diff_t = centers[None, :, :] - target[:, None, :]
    dist_t = xp.linalg.vector_norm(diff_t, axis=-1)
    gap_t = dist_t - r_tilde[None, :] - min_clearance
    if bool(xp.any(gap_t <= 0)):
        return math.inf, zeros_c, zeros_a0, zeros_m
    phi_t, dphi_t = _phi_and_dphi(gap_t)
    val = float(xp.sum(phi_t))
    unit_t = diff_t / xp.where(dist_t > 0, dist_t, 1)[..., None]
    grad_c = xp.sum(dphi_t[..., None] * unit_t, axis=0)
    grad_r = -xp.sum(dphi_t, axis=0)

    if n_bodies > 1:
        diff_p = centers[:, None, :] - centers[None, :, :]
        dist_p = xp.linalg.vector_norm(diff_p, axis=-1)
        eye = xp.eye(n_bodies, dtype=xp.bool, device=centers.device)
        gap_p = xp.where(
            eye, barrier_buffer, dist_p - r_tilde[:, None] - r_tilde[None, :] - min_clearance
        )
        if bool(xp.any(gap_p <= 0)):
            return math.inf, zeros_c, zeros_a0, zeros_m
        phi_p, dphi_p = _phi_and_dphi(gap_p)
        val += 0.5 * float(xp.sum(phi_p))
        unit_p = diff_p / xp.where(eye | (dist_p == 0), 1, dist_p)[..., None]
        grad_c = grad_c + xp.sum(dphi_p[..., None] * unit_p, axis=1)
        grad_r = grad_r - xp.sum(dphi_p, axis=1)

    grad_a0 = grad_r[:, None]
    grad_modes = grad_r[:, None, None] * (modes / smooth_norm[..., None])
    return val, grad_c, grad_a0, grad_modes


def _two_way_backtracking(
    x: Array,
    /,
    *,
    fun: Callable[[Array], float],
    value: float,
    derivative: Array,
    direction: Array,
    weights: Array,
    step: float,
    tau: float,
    c: float,
    project: Callable[[Array], Array] | None = None,
) -> tuple[Array, float, float] | None:
    r"""
    Find a projected Armijo step using two-way backtracking.

    A trial $y=P_C^W(x-sd)$ is accepted when
    $f(y)\leq f(x)+c\,\nabla f(x)\cdot(y-x)$. The search expands an
    accepted step or contracts a rejected step, returning the best accepted
    trial. Expansion is capped at step size 1.

    Parameters
    ----------
    x : Array
        Current feasible coefficients of shape (..., M, 2).
    fun : Callable[[Array], float]
        Objective evaluated at coefficients of shape (..., M, 2).
    value : float
        Objective value at ``x``.
    derivative : Array
        Euclidean objective derivative of shape (..., M, 2).
    direction : Array
        Descent direction of shape (..., M, 2), subtracted from ``x``.
    weights : Array
        Positive projection metric weights of shape (M,).
    step : float
        Positive initial trial step, normally the previously accepted step.
    tau : float
        Contraction factor in $(0, 1)$; expansion divides by this factor.
    c : float
        Armijo sufficient-decrease coefficient in $(0, 1)$.
    project : Callable[[Array], Array] or None
        Optional custom projection mapping trial states back to the feasible set.

    Returns
    -------
    tuple[Array, float, float] or None
        Accepted coefficients, objective value and step, or None if no descent
        can be verified for the projected step.

    Raises
    ------
    ValueError
        If ``tau`` or ``c`` is outside $(0, 1)$.
    FloatingPointError
        If the projected slope is not finite.
    RuntimeError
        If the projected slope is materially positive or the search fails.

    Warns
    -----
    RuntimeWarning
        If the projected slope is zero or nonnegative within roundoff.

    Examples
    --------
    >>> _two_way_backtracking(
    ...     np_compat.asarray([[0., 0.]]),
    ...     fun=lambda y: float(np_compat.sum((y - np_compat.asarray([[0.2, 0.]])) ** 2) / 2),
    ...     value=0.02, derivative=np_compat.asarray([[-0.2, 0.]]),
    ...     direction=np_compat.asarray([[-1., 0.]]), weights=np_compat.ones(1),
    ...     step=0.1, tau=0.5, c=1e-4,
    ... )[2]
    0.2

    """
    if not 0 < tau < 1:
        raise ValueError("tau must be between 0 and 1")
    if not 0 < c < 1:
        raise ValueError("c must be between 0 and 1")
    xp = array_namespace(x, derivative, direction, weights)
    projector = (
        project if project is not None else lambda y: project_coefficients(y, weights=weights)
    )
    best = None
    shrinking = False
    while step >= xp.finfo(x.dtype).eps:
        candidate = projector(x - step * direction)
        slope = float(xp.sum(derivative * (candidate - x)))
        if not math.isfinite(slope):
            raise FloatingPointError(f"Projected slope is not finite: {slope}")
        if slope >= 0:
            # Projection can round a stationary step by a few ulps.
            scale = xp.sum(xp.abs(derivative) * (xp.abs(candidate) + xp.abs(x)))
            roundoff = 8 * xp.finfo(x.dtype).eps * float(scale)
            if slope > roundoff:
                raise RuntimeError(f"Projected slope is positive: {slope}")
            warnings.warn(
                f"Projected slope is nonnegative ({slope}); no descent can be verified.",
                RuntimeWarning,
                stacklevel=2,
            )
            return best
        trial = fun(candidate)
        if math.isfinite(trial) and trial <= value + c * slope:
            best = candidate, trial, step
            if shrinking or step >= 1:
                break
            step = min(step / tau, 1)
        else:
            if best is not None:
                break
            shrinking = True
            step *= tau
    if best is None:
        raise RuntimeError("Armijo line search failed to find a decreasing step")
    return best


def example_optimization(
    *,
    path: Path,
    centers: Array,
    target: Array,
    weight_target: float,
    far_angles: Array | None,
    k: complex,
    alpha: complex,
    eta: complex,
    n: int,
    n_quad: int | None = None,
    n_steps: int = 10,
    n_modes: int = 20,
    alpha_reg: float = 0.1,
    k_reg: int = 3,
    desired_total_field: complex = 0j,
    move_centers: bool = False,
    free_radius: bool = False,
    initial_radius: float = 1.0,
    r_min: float = 0.1,
    r_max: float = 2.0,
    min_clearance: float = 0.1,
    barrier_weight: float = 1e-3,
    barrier_buffer: float = 0.2,
    barzilai_borwein: bool = False,
    lbfgs: bool = False,
    lbfgs_memory: int = 10,
    k_interior: complex | None = None,
    transmission_lambda: float = 1.0,
    save_near_field: bool = True,
) -> None:
    r"""
    Example optimization using regularized projected gradient descent.

    Minimizes the mean squared total-field error at ``target``, optionally
    adding the mean far-field intensity, subject to
    $\sum \sqrt{a_n^2 + b_n^2} \le 1 - r_{\min}$, where
    $u_{\mathrm{total}} = u_{\mathrm{scat}} + u_{\mathrm{inc}}$.
    The constant Fourier coefficient is fixed to $1$ on each body. The
    coefficients of each body are projected independently. Centers are fixed
    and separated by more than $4$. With $0 < r_{\min} < 1$, every feasible
    boundary satisfies $r_{\min} \le r_a(t) \le 2 - r_{\min}$, guaranteeing a
    regular star-shaped curve without self-intersection.

    Saves plot-ready data as JSON files in ``path``. Use
    :func:`example_optimization_plot` to generate figures.

    Parameters
    ----------
    path : Path
        Directory to save JSON files.
    n : int
        Nyström parameter; the forward and adjoint solves use $2n-1$ nodes.
    n_quad : int or None
        Integration parameter for field and sensitivity, independent of the solve.
        None uses ``n``; the number of integration nodes is $2n_{\rm quad}-1$.
    centers : Array
        Fixed scatterer centers of shape (n_scatterers, 2), pairwise separated
        by more than 4. The target must be more than 2 from every center.
    n_modes : int
        Number of nonconstant Fourier modes.
    n_steps : int
        Number of optimization steps.
    alpha_reg : float
        Hilbertian regularization weight $\alpha$ in the inner product

        $$
        \langle \phi, \psi \rangle_{H_{2\pi}^k}
        = \tfrac{1}{2} a_0(\phi) a_0(\psi)
        + \sum_{m=1}^{\infty} (1 + \alpha m^2)^k
            \bigl(a_m(\phi) a_m(\psi) + b_m(\phi) b_m(\psi)\bigr).
        $$
    k_reg : int
        Sobolev exponent $k$. $H_{2\pi}^3(\mathbb{R}) \subset C_{2\pi}^2(\mathbb{R})$.
    desired_total_field : complex
        Desired total field value $c$ at each target.
    k : complex
        The wave number.
    alpha : complex
        The coupling parameter for the double-layer potential.
    eta : complex
        The coupling parameter for the single-layer potential.
    target : Array
        Observation points of shape (n_targets, 2).
    weight_target : float
        Weight of the mean squared point-field error.
    far_angles : Array or None
        Observation angles in radians of shape (M,).
    move_centers : bool
        Allow scatterer centers to move subject to disk-clearance bounds.
    free_radius : bool
        Allow each scatterer's mean radius $a_0$ to vary in ``[r_min, r_max]``.
    initial_radius : float
        Initial mean radius $a_{a,0}$ of each scatterer.
    r_min : float
        Strict positive lower bound on the radial profile $r_a(t)$.
    r_max : float
        Upper bound on the mean radius $a_{a,0}$ when ``free_radius`` is True.
    min_clearance : float
        Minimum separation between bounding disks and target points.
    barrier_weight : float
        Positive weight $\mu$ of the localized logarithmic clearance barrier
        when ``move_centers`` is True.
    barrier_buffer : float
        Positive buffer width $d_{\mathrm{buf}}$ beyond ``min_clearance`` where
        the clearance barrier is active.
    barzilai_borwein : bool
        Use alternating $W$-metric Barzilai--Borwein (SPG) step sizes with a
        non-monotone Armijo reference window.
    lbfgs : bool
        Use $W$-metric projected L-BFGS with automatic fallback to a $W$-metric
        Riesz step whenever an active bound destroys projected descent.
    lbfgs_memory : int
        Number of curvature pairs retained by L-BFGS.
    k_interior : complex or None
        Interior wavenumber for indirect transmission scattering; None uses Dirichlet.
    transmission_lambda : float
        Flux ratio parameter $\lambda$ for transmission scattering.
    save_near_field : bool
        Save final-step ``optimized_shape.json`` and ``optimized_near_field.json``.

    """
    xp = array_namespace(centers, target)
    if n_quad is None:
        n_quad = n
    if n < 1 or n_quad < 1:
        raise ValueError("n and n_quad must be positive")
    if barzilai_borwein and lbfgs:
        raise ValueError("barzilai_borwein and lbfgs cannot both be True")
    if lbfgs_memory < 1:
        raise ValueError("lbfgs_memory must be at least 1")
    dtype, device = centers.dtype, centers.device
    if not xp.isdtype(dtype, "real floating"):
        raise ValueError("centers must have a real floating dtype")
    info = check_shapes("CD,D", centers, (2,), names="centers,coordinate_dimension")
    if centers.shape[-1] != 2:
        raise ValueError("centers must contain two coordinates")
    n_scatterers = info.unique["C"].shape_broadcasted[0]
    if n_scatterers == 0:
        raise ValueError("at least one center is required")
    if not bool(xp.all(xp.isfinite(centers))):
        raise ValueError("centers must be finite")
    rows, columns = off_diagonal_indices(n_scatterers, xp=xp, device=device)
    separation = xp.linalg.vector_norm(
        xp.take(centers, rows, axis=0) - xp.take(centers, columns, axis=0), axis=-1
    )
    evolved = move_centers or free_radius or not math.isclose(initial_radius, 1.0)
    if not evolved and not 0 < r_min < 1:
        raise ValueError("r_min must satisfy 0 < r_min < 1")
    if not evolved and bool(xp.any(separation <= 4)):
        raise ValueError("centers must be separated by more than 4")
    if target.ndim != 2 or target.shape[0] == 0 or target.shape[1] != 2:
        raise ValueError("target must have shape (n_targets, 2) with n_targets > 0")
    if not xp.isdtype(target.dtype, "real floating") or not bool(xp.all(xp.isfinite(target))):
        raise ValueError("target must contain finite real floating-point coordinates")
    if not evolved and bool(
        xp.any(xp.linalg.vector_norm(centers[None, :, :] - target[:, None, :], axis=-1) <= 2)
    ):
        raise ValueError("each target must be more than 2 from every center")
    if evolved and (
        r_min <= 0
        or r_max < r_min
        or min_clearance < 0
        or barrier_weight <= 0
        or barrier_buffer <= 0
        or not r_min <= initial_radius <= r_max
    ):
        raise ValueError(
            "r_min, barrier_weight, barrier_buffer must be positive, "
            "r_min <= initial_radius <= r_max, and min_clearance >= 0"
        )
    init_smooth_r = initial_radius + n_modes * 1e-4 if move_centers else initial_radius
    if evolved and (
        bool(xp.any(separation <= 2 * init_smooth_r + min_clearance))
        or bool(
            xp.any(
                xp.linalg.vector_norm(centers[None, :, :] - target[:, None, :], axis=-1)
                <= init_smooth_r + min_clearance
            )
        )
    ):
        raise ValueError("initial disks violate min_clearance from each other or targets")
    if not math.isfinite(weight_target):
        raise ValueError("weight_target must be finite")
    path.mkdir(parents=True, exist_ok=True)
    k = xp.asarray(k, device=device, dtype=xp.result_type(dtype, k))
    eta = xp.asarray(eta, device=device, dtype=xp.result_type(dtype, eta))
    alpha = xp.asarray(alpha, device=device, dtype=xp.result_type(dtype, alpha))
    k1 = (
        xp.asarray(k_interior, device=device, dtype=xp.result_type(dtype, k_interior))
        if k_interior is not None
        else None
    )
    lam = xp.asarray(transmission_lambda, device=device, dtype=dtype)
    direction = xp.asarray([1, 0], device=device, dtype=dtype)
    incident_field = plane_wave(k, direction)
    incident_field_grad = plane_wave_grad(k, direction)
    incident_field_hess = plane_wave_hessian(k, direction)

    # Each perturbation batch varies one parameter per boundary.
    eye_modes = xp.eye(n_modes, dtype=dtype, device=device)
    eye_bodies = xp.eye(n_scatterers, dtype=dtype, device=device)
    zeros = xp.zeros((n_scatterers, n_scatterers, n_modes), dtype=dtype, device=device)
    zero_constant = xp.zeros((n_scatterers, n_scatterers, 1), dtype=dtype, device=device)
    zero_centers = xp.zeros((n_scatterers, n_scatterers, 2), dtype=dtype, device=device)
    mode_basis = [
        (
            ParameterShape(
                cos_coefs=xp.concat([zero_constant, eye_bodies[..., None] * eye_modes[m]], axis=-1),
                sin_coefs=zeros,
                center=zero_centers,
            ),
            ParameterShape(
                cos_coefs=xp.concat([zero_constant, zeros], axis=-1),
                sin_coefs=eye_bodies[..., None] * eye_modes[m],
                center=zero_centers,
            ),
        )
        for m in range(n_modes)
    ]
    a0_basis = ParameterShape(
        cos_coefs=xp.concat([eye_bodies[..., None], zeros], axis=-1),
        sin_coefs=zeros,
        center=zero_centers,
    )
    eye_xy = xp.eye(2, dtype=dtype, device=device)
    center_basis = [
        ParameterShape(
            cos_coefs=xp.concat([zero_constant, zeros], axis=-1),
            sin_coefs=zeros,
            center=eye_bodies[..., None] * eye_xy[axis],
        )
        for axis in (0, 1)
    ]

    n_mode_params = 2 * n_modes
    a0_slice = slice(n_mode_params, n_mode_params + int(free_radius))
    center_slice = slice(a0_slice.stop, a0_slice.stop + 2 * int(move_centers))

    def unpack_state(state: Array, /) -> tuple[Array, Array, Array]:
        modes_arr = xp.reshape(state[:, :n_mode_params], (n_scatterers, n_modes, 2))
        a0_arr = (
            state[:, a0_slice]
            if free_radius
            else xp.full((n_scatterers, 1), initial_radius, dtype=dtype, device=device)
        )
        ctr_arr = state[:, center_slice] if move_centers else centers
        return ctr_arr, a0_arr, modes_arr

    def make_shapes(state: Array, /) -> ParameterShape:
        ctr_arr, a0_arr, modes_arr = unpack_state(state)
        cos = xp.concat([a0_arr, modes_arr[..., 0]], axis=-1)
        return ParameterShape(cos_coefs=cos, sin_coefs=modes_arr[..., 1], center=ctr_arr)

    def evaluate(state: Array, /) -> tuple[ParameterShape, NystromInterpolant, Array, Any]:
        shapes = make_shapes(state)
        if k1 is not None:
            phi = scattering_transmission(
                k0=k,
                k1=k1,
                lam=lam,
                shape=shapes,
                incident_field=incident_field,
                incident_gradient=incident_field_grad,
                n=n,
            )
            value, terms = transmission_field_objective(
                phi,
                target=target,
                weight_target=weight_target,
                far_angles=far_angles,
                shape=shapes,
                incident_field=incident_field,
                k0=k,
                n_quad=n_quad,
                desired_total_field=desired_total_field,
            )
            return shapes, phi, value, terms
        phi = scattering_dirichlet(
            k=k, shape=shapes, incident_field=incident_field, alpha=alpha, eta=eta, n=n
        )
        value, terms = field_objective(
            phi,
            target=target,
            weight_target=weight_target,
            far_angles=far_angles,
            shape=shapes,
            incident_field=incident_field,
            k=k,
            alpha=alpha,
            eta=eta,
            n_quad=n_quad,
            desired_total_field=desired_total_field,
        )
        return shapes, phi, value, terms

    def fun(state: Array, /) -> float:
        barrier_val = 0.0
        if move_centers:
            ctr_arr, a0_arr, modes_arr = unpack_state(state)
            barrier_val = _clearance_barrier_and_grad(
                ctr_arr,
                a0_arr,
                modes_arr,
                target,
                min_clearance=min_clearance,
                barrier_weight=barrier_weight,
                barrier_buffer=barrier_buffer,
            )[0]
            if not math.isfinite(barrier_val):
                return math.inf
        return float(evaluate(state)[2]) + barrier_val

    def jac(state: Array, /) -> Array:
        if state.shape[1] == 0:
            return xp.zeros_like(state)
        shapes, phi, _, terms = evaluate(state)
        t, _ = trapezoidal_quadrature(
            n_quad,
            xp=xp,
            device=device,
            dtype=xp.result_type(xp.real(k), xp.real(alpha), xp.real(eta)),
        )
        x_t = shapes.x(t)
        if k1 is not None:
            _, directional = transmission_field_objective_derivative(
                phi,
                terms,
                shape=shapes,
                incident_gradient=incident_field_grad(x_t),
                incident_hessian=incident_field_hess(x_t),
                k0=k,
                k1=k1,
                lam=lam,
                n_solve=n,
                n_quad=n_quad,
            )
        else:
            _, directional = field_objective_derivative(
                phi,
                terms,
                shape=shapes,
                incident_gradient=incident_field_grad(x_t),
                k=k,
                alpha=alpha,
                eta=eta,
                n_solve=n,
                n_quad=n_quad,
            )

        parts: list[Array] = []
        if n_modes > 0:
            mode_grad = xp.moveaxis(
                xp.stack([xp.stack([directional(h) for h in pair]) for pair in mode_basis]), -1, 0
            )
            parts.append(xp.reshape(mode_grad, (n_scatterers, n_mode_params)))
        if free_radius:
            parts.append(directional(a0_basis)[:, None])
        if move_centers:
            parts.append(xp.stack([directional(h) for h in center_basis], axis=-1))
        total_grad = xp.concat(parts, axis=-1)
        if move_centers:
            ctr_arr, a0_arr, modes_arr = unpack_state(state)
            _, grad_c, grad_a0, grad_m = _clearance_barrier_and_grad(
                ctr_arr,
                a0_arr,
                modes_arr,
                target,
                min_clearance=min_clearance,
                barrier_weight=barrier_weight,
                barrier_buffer=barrier_buffer,
            )
            bar_parts: list[Array] = []
            if n_modes > 0:
                bar_parts.append(xp.reshape(grad_m, (n_scatterers, n_mode_params)))
            if free_radius:
                bar_parts.append(grad_a0)
            bar_parts.append(grad_c)
            total_grad = total_grad + xp.concat(bar_parts, axis=-1)
        return total_grad

    # The Euclidean derivative remains distinct from the Hilbert Riesz gradient.
    modes = xp.arange(1, n_modes + 1, dtype=dtype, device=device)
    mode_weights = (1 + alpha_reg * modes**2) ** k_reg
    if alpha_reg < 0 or k_reg < 0 or not bool(xp.all(xp.isfinite(mode_weights))):
        raise ValueError("alpha_reg and k_reg must define finite positive Sobolev weights")
    weight_parts: list[Array] = []
    if n_modes > 0:
        weight_parts.append(xp.reshape(xp.stack([mode_weights, mode_weights], axis=-1), (-1,)))
    if free_radius:
        weight_parts.append(xp.ones(1, dtype=dtype, device=device))
    if move_centers:
        weight_parts.append(xp.ones(2, dtype=dtype, device=device))
    weights_flat = (
        xp.concat(weight_parts, axis=0) if weight_parts else xp.ones(0, dtype=dtype, device=device)
    )

    # Per-body outer disk radius for the exact convex diamond projection.
    body_r_max = xp.full(n_scatterers, r_max, dtype=dtype, device=device)
    if evolved and not move_centers:
        target_cap = (
            xp.min(xp.linalg.vector_norm(centers[None, :, :] - target[:, None, :], axis=-1), axis=0)
            - min_clearance
        )
        body_r_max = xp.minimum(body_r_max, target_cap)
        if n_scatterers > 1:
            pair_dist = xp.linalg.vector_norm(centers[:, None, :] - centers[None, :, :], axis=-1)
            eye_inf = xp.where(
                xp.eye(n_scatterers, dtype=xp.bool, device=device), xp.inf, pair_dist
            )
            neighbor_cap = (xp.min(eye_inf, axis=-1) - min_clearance) / 2
            body_r_max = xp.minimum(body_r_max, neighbor_cap)

    def project_state(state: Array, /) -> Array:
        ctr_arr, a0_arr, modes_arr = unpack_state(state)
        if not evolved:
            modes_proj = project_coefficients(modes_arr, weights=mode_weights, bound=1.0 - r_min)
            return xp.reshape(modes_proj, (n_scatterers, n_mode_params))
        if free_radius:
            a0_proj, modes_proj = project_star_coefficients(
                a0_arr[:, 0],
                modes_arr,
                weights=mode_weights,
                r_min=r_min,
                r_max=body_r_max,
            )
            a0_out = a0_proj[:, None]
        else:
            bound = xp.minimum(a0_arr[:, 0] - r_min, body_r_max - a0_arr[:, 0])
            modes_proj = project_coefficients(modes_arr, weights=mode_weights, bound=bound)
            a0_out = a0_arr
        parts = [xp.reshape(modes_proj, (n_scatterers, n_mode_params))]
        if free_radius:
            parts.append(a0_out)
        if move_centers:
            parts.append(ctr_arr)
        return xp.concat(parts, axis=-1)

    init_parts = [xp.zeros((n_scatterers, n_mode_params), dtype=dtype, device=device)]
    if free_radius:
        init_parts.append(xp.full((n_scatterers, 1), initial_radius, dtype=dtype, device=device))
    if move_centers:
        init_parts.append(centers)
    x = xp.concat(init_parts, axis=-1)
    pbar = tqdm(range(n_steps), desc=f"alpha_reg={alpha_reg:g}", unit="step")
    pbar.set_postfix_str("initial solve")
    value = fun(x)
    val_hist = [value]
    best_x, best_value = x, value
    prev_x: Array | None = None
    prev_derivative: Array | None = None
    lbfgs_history: list[tuple[Array, Array, float]] = []
    step = 1.0
    for iteration in pbar:
        pbar.set_postfix_str(f"objective={value:.3e}, gradient")
        derivative = jac(x)
        riesz = derivative / weights_flat[None, :]
        norm = xp.sqrt(xp.sum(weights_flat[None, :] * riesz**2))
        if not bool(xp.isfinite(norm)):
            raise FloatingPointError("Optimization gradient norm is not finite")
        if not bool(norm > 0):
            warnings.warn(
                "Optimization stopped: gradient norm is zero.", RuntimeWarning, stacklevel=2
            )
            break
        if lbfgs and prev_x is not None and prev_derivative is not None:
            dx = x - prev_x
            dg = derivative - prev_derivative
            s_dot_y = float(xp.sum(dx * dg))
            s_norm_w = float(xp.sqrt(xp.sum(weights_flat[None, :] * dx**2)))
            y_norm_winv = float(xp.sqrt(xp.sum(dg**2 / weights_flat[None, :])))
            if s_dot_y > 1e-10 * s_norm_w * y_norm_winv:
                lbfgs_history.append((dx, dg, 1.0 / s_dot_y))
                if len(lbfgs_history) > lbfgs_memory:
                    lbfgs_history.pop(0)
        # Project in the same Hilbert metric as the Riesz direction. This
        # preserves descent even at an active constraint.
        used_lbfgs = False
        fallback_gamma = 1.0 / float(norm)
        if lbfgs and lbfgs_history:
            q = derivative
            alphas: list[float] = []
            for s_k, y_k, rho_k in reversed(lbfgs_history):
                a_k = rho_k * float(xp.sum(s_k * q))
                alphas.append(a_k)
                q = q - a_k * y_k
            s_last, y_last, _ = lbfgs_history[-1]
            y_winv_y = float(xp.sum(y_last**2 / weights_flat[None, :]))
            gamma = float(xp.sum(s_last * y_last)) / y_winv_y if y_winv_y > 0 else fallback_gamma
            gamma = min(max(gamma, 1e-8), 1e4)
            fallback_gamma = gamma
            r = gamma * (q / weights_flat[None, :])
            for (s_k, y_k, rho_k), a_k in zip(lbfgs_history, reversed(alphas), strict=True):
                b_k = rho_k * float(xp.sum(y_k * r))
                r = r + (a_k - b_k) * s_k
            if bool(xp.all(xp.isfinite(r))):
                cand = project_state(x - r)
                if float(xp.sum(derivative * (cand - x))) < 0:
                    direction = r
                    trial_step = 1.0
                    ref_value = value
                    used_lbfgs = True
            if not used_lbfgs:
                direction = fallback_gamma * riesz
                trial_step = 1.0
                ref_value = max(val_hist[-8:])
        elif barzilai_borwein and prev_x is not None and prev_derivative is not None:
            dx = x - prev_x
            dg = derivative - prev_derivative
            s_dot_y = float(xp.sum(dx * dg))
            if s_dot_y > 0:
                if iteration % 2 == 1:
                    alpha_bb = float(xp.sum(weights_flat[None, :] * dx**2)) / s_dot_y
                else:
                    alpha_bb = s_dot_y / float(xp.sum(dg**2 / weights_flat[None, :]))
                alpha_bb = min(max(alpha_bb, 1e-8), 1e4)
            else:
                alpha_bb = 1.0 / float(norm)
            direction = alpha_bb * riesz
            trial_step = 1.0
            ref_value = max(val_hist[-8:])
        else:
            direction = riesz / norm
            trial_step = step
            ref_value = value
        pbar.set_postfix_str(f"objective={value:.3e}, line search")
        try:
            accepted = _two_way_backtracking(
                x,
                fun=fun,
                value=ref_value,
                derivative=derivative,
                direction=direction,
                weights=mode_weights,
                step=trial_step,
                tau=0.5,
                c=1e-4,
                project=project_state,
            )
        except RuntimeError as exc:
            if used_lbfgs:
                lbfgs_history.clear()
                try:
                    accepted = _two_way_backtracking(
                        x,
                        fun=fun,
                        value=max(val_hist[-8:]),
                        derivative=derivative,
                        direction=fallback_gamma * riesz,
                        weights=mode_weights,
                        step=1.0,
                        tau=0.5,
                        c=1e-4,
                        project=project_state,
                    )
                except RuntimeError as fallback_exc:
                    if not evolved:
                        raise
                    warnings.warn(
                        f"Optimization stopped early: {fallback_exc}", RuntimeWarning, stacklevel=2
                    )
                    break
            else:
                warnings.warn(f"Optimization stopped early: {exc}", RuntimeWarning, stacklevel=2)
                break
        if accepted is None:
            break
        prev_x, prev_derivative = x, derivative
        x, value, step = accepted
        val_hist.append(value)
        if value < best_value:
            best_x, best_value = x, value
        pbar.set_postfix_str(f"objective={value:.3e}, step={step:.2g}")

    x = best_x
    centers_opt, a0_opt, modes_opt = unpack_state(x)
    cos_coefs_opt = xp.concat([a0_opt, modes_opt[..., 0]], axis=-1)
    sin_coefs_opt = modes_opt[..., 1]
    shapes_opt = make_shapes(x)

    t_plot = xp.linspace(0, 2 * xp.pi, 10000, dtype=dtype, device=device)
    x_plot = xp.asarray(xp.moveaxis(shapes_opt.x(t_plot), -2, 0), device="cpu")
    centers_cpu = xp.asarray(centers_opt, device="cpu")

    def real_array_to_list(values: Array, /) -> Any:
        return np_compat.asarray(xp.asarray(values, device="cpu")).tolist()

    # Optimization history
    k_value, alpha_value, eta_value = complex(k), complex(alpha), complex(eta)
    history_payload: dict[str, Any] = {
        "val_hist": val_hist,
        "k": {"real": k_value.real, "imag": k_value.imag},
        "n": n,
        "n_quad": n_quad,
        "alpha_reg": alpha_reg,
        "k_reg": k_reg,
        "n_modes": n_modes,
        "n_steps": n_steps,
        "target": real_array_to_list(target),
        "weight_target": weight_target,
        "far_angles": None if far_angles is None else real_array_to_list(far_angles),
        "centers": real_array_to_list(centers_cpu),
        "desired_total_field": {
            "real": float(desired_total_field.real),
            "imag": float(desired_total_field.imag),
        },
        "alpha": {"real": alpha_value.real, "imag": alpha_value.imag},
        "eta": {"real": eta_value.real, "imag": eta_value.imag},
        "move_centers": move_centers,
        "free_radius": free_radius,
        "r_min": float(r_min),
        "final_parameters": {
            "cos_coefs": real_array_to_list(xp.asarray(cos_coefs_opt, device="cpu")),
            "sin_coefs": real_array_to_list(xp.asarray(sin_coefs_opt, device="cpu")),
        },
    }
    if k1 is not None:
        k1_val = complex(k1)
        history_payload["k_interior"] = {"real": k1_val.real, "imag": k1_val.imag}
        history_payload["transmission_lambda"] = float(lam)
    (path / "optimization_history.json").write_bytes(orjson.dumps(history_payload))
    if not save_near_field:
        return

    # Optimized shape
    (path / "optimized_shape.json").write_bytes(
        orjson.dumps({
            "x": real_array_to_list(x_plot[..., 0]),
            "y": real_array_to_list(x_plot[..., 1]),
        })
    )

    # Near-field data
    field_eval: Callable[[Array], Array] | None = None
    if k1 is not None:
        density_opt = scattering_transmission(
            k0=k,
            k1=k1,
            lam=lam,
            shape=shapes_opt,
            incident_field=incident_field,
            incident_gradient=incident_field_grad,
            n=n,
        )

        def _eval_transmission(pts: Array) -> Array:
            return near_field_transmission(density_opt, pts, n=n_quad, shape=shapes_opt, k0=k)

        field_eval = _eval_transmission
    else:
        density_opt = scattering_dirichlet(
            k=k, shape=shapes_opt, incident_field=incident_field, alpha=alpha, eta=eta, n=n
        )
    field_data = plot_near_field_prepare(
        density_opt,
        incident_field,
        xlim=(
            min(float(xp.min(centers_cpu[:, 0])) - 2.5, float(xp.min(target[:, 0])) - 1),
            max(float(xp.max(centers_cpu[:, 0])) + 2.5, float(xp.max(target[:, 0])) + 1),
        ),
        ylim=(
            min(float(xp.min(centers_cpu[:, 1])) - 3, float(xp.min(target[:, 1])) - 1),
            max(float(xp.max(centers_cpu[:, 1])) + 3, float(xp.max(target[:, 1])) + 1),
        ),
        k=k,
        shape=shapes_opt,
        n=n_quad,
        alpha=alpha,
        eta=eta,
        n_plot=200,
        isin_shape_n_quad=500,
        isin_shape_tol=1e-5,
        field_evaluator=field_eval,
    )
    field_json = {
        field: {
            component: {
                **entry,
                "data": real_array_to_list(xp.asarray(entry["data"], device="cpu")),
            }
            for component, entry in components.items()
        }
        for field, components in field_data.items()
    }
    (path / "optimized_near_field.json").write_bytes(orjson.dumps(field_json))


def _parse_complex(value: Any, /) -> complex:
    if isinstance(value, dict):
        return complex(value["real"], value["imag"])
    return complex(value)


def _shape_from_history(history: dict[str, Any], /) -> ParameterShape:
    cos = np_compat.asarray(history["final_parameters"]["cos_coefs"], dtype=np_compat.float64)
    sin = np_compat.asarray(history["final_parameters"]["sin_coefs"], dtype=np_compat.float64)
    if cos.ndim == 1:
        cos, sin = cos[None, :], sin[None, :]
    centers = np_compat.asarray(
        history.get("centers", [[0.0, 0.0]] * cos.shape[0]), dtype=np_compat.float64
    )
    if centers.ndim == 1:
        centers = centers[None, :]
    return ParameterShape(center=centers, cos_coefs=cos, sin_coefs=sin)


def _curves_from_run(directory: Path, history: dict[str, Any], /) -> tuple[list[Any], list[Any]]:
    shape_file = directory / "optimized_shape.json"
    if shape_file.is_file():
        shape_data = json.loads(shape_file.read_text())
        xs, ys = shape_data["x"], shape_data["y"]
        if xs and isinstance(xs[0], (int, float)):
            return [xs], [ys]
        return xs, ys
    shape = _shape_from_history(history)
    t = np_compat.linspace(0.0, 2.0 * math.pi, 256, dtype=np_compat.float64)
    pts = np_compat.asarray(shape.x(t))  # (T, B, 2)
    return [pts[:, i, 0].tolist() for i in range(pts.shape[1])], [
        pts[:, i, 1].tolist() for i in range(pts.shape[1])
    ]


def _chunk_sequence(items: list[Any], size: int, /) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _part_path(path: Path, stem: str, index: int, total: int, /) -> Path:
    if total == 1:
        return path / f"{stem}.svg"
    return path / f"{stem}_part{index + 1}.svg"


def _plot_coefficients_per_scatterer(
    path: Path,
    runs: list[tuple[Path, dict[str, Any], tuple[list[Any], list[Any]], dict[str, Any] | None]],
    *,
    alphas: list[float],
    mode_indices: dict[int, int],
    handles: list[Any],
    n_bodies: int,
    max_cols: int,
    overwrite: bool,
) -> None:
    """Plot per-scatterer Fourier coefficient magnitudes |a_m| and |b_m|."""
    alpha_chunks = _chunk_sequence(alphas, max_cols)
    row_mins = [math.inf] * (2 * n_bodies)
    row_maxs = [0.0] * (2 * n_bodies)
    for _, history, _, _ in runs:
        cos = np_compat.asarray(history["final_parameters"]["cos_coefs"])
        sin = np_compat.asarray(history["final_parameters"]["sin_coefs"])
        if cos.ndim == 1:
            cos, sin = cos[None, :], sin[None, :]
        for body in range(cos.shape[0]):
            for offset, vals in (
                (0, np_compat.abs(cos[body, 1:])),
                (1, np_compat.abs(sin[body])),
            ):
                pos = vals[vals > 0]
                if pos.size:
                    row_mins[2 * body + offset] = min(
                        row_mins[2 * body + offset], float(np_compat.min(pos))
                    )
                    row_maxs[2 * body + offset] = max(
                        row_maxs[2 * body + offset], float(np_compat.max(pos))
                    )
    for chunk_idx, alpha_chunk in enumerate(alpha_chunks):
        destination = _part_path(
            path, "optimized_coefficients_per_scatterer", chunk_idx, len(alpha_chunks)
        )
        if not overwrite and destination.exists():
            continue
        fig, axes = plt.subplots(
            2 * n_bodies,
            len(alpha_chunk),
            figsize=(4.0 * len(alpha_chunk), 2.3 * 2 * n_bodies),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for column, alpha in enumerate(alpha_chunk):
            for _, history, _, _ in runs:
                if history["alpha_reg"] != alpha:
                    continue
                cos = np_compat.asarray(history["final_parameters"]["cos_coefs"])
                sin = np_compat.asarray(history["final_parameters"]["sin_coefs"])
                if cos.ndim == 1:
                    cos, sin = cos[None, :], sin[None, :]
                frequencies = range(1, sin.shape[1] + 1)
                style = cud_line_style(
                    mode_indices[history["n_modes"]],
                    total=len(mode_indices),
                    sparse_first=True,
                    with_marker=True,
                )
                for body in range(cos.shape[0]):
                    cos_mag = np_compat.abs(cos[body, 1:])
                    sin_mag = np_compat.abs(sin[body])
                    axes[2 * body, column].semilogy(
                        frequencies,
                        np_compat.where(cos_mag > 0, cos_mag, np_compat.nan),
                        **style,
                        linewidth=1.5,
                        markersize=4.0,
                    )
                    axes[2 * body + 1, column].semilogy(
                        frequencies,
                        np_compat.where(sin_mag > 0, sin_mag, np_compat.nan),
                        **style,
                        linewidth=1.5,
                        markersize=4.0,
                    )
            axes[0, column].set_title(rf"$\alpha = {alpha:g}$")
            axes[-1, column].set_xlabel("Fourier mode $m$")
            for row in range(2 * n_bodies):
                axes[row, column].grid(True, which="both", alpha=0.25)
        for body in range(n_bodies):
            axes[2 * body, 0].set_ylabel(f"Body {body + 1}: $|a_m|$")
            axes[2 * body + 1, 0].set_ylabel(f"Body {body + 1}: $|b_m|$")
        for row in range(2 * n_bodies):
            if math.isfinite(row_mins[row]) and row_maxs[row] > 0:
                axes[row, 0].set_ylim(row_mins[row] * 0.5, row_maxs[row] * 2.0)
        fig.legend(handles=handles, loc="lower center", ncols=len(handles), handlelength=2.8)
        fig.tight_layout(rect=(0, 0.05, 1, 1.0))
        fig.savefig(destination)
        plt.close(fig)


def _format_alpha_math(alpha: float, /) -> str:
    """Format a regularization parameter for LaTeX math labels."""
    if alpha == 0:
        return "0"
    exp = math.log10(abs(alpha))
    if abs(exp - round(exp)) < 1e-9:
        e = round(exp)
        return "1" if e == 0 else f"10^{{{e}}}"
    inv_sqrt = round(1.0 / math.sqrt(abs(alpha)))
    if inv_sqrt >= 2 and abs(alpha - 1.0 / (inv_sqrt * inv_sqrt)) < 1e-9:
        return rf"1/{inv_sqrt}^2"
    return f"{alpha:g}"


def example_optimization_plot(
    path: Path,
    /,
    *,
    overwrite: bool = False,
    max_cols: int = 2,
    per_scatterer: bool = False,
) -> None:
    """Compare regularization values and mode counts in study-level figures."""
    if max_cols < 1:
        raise ValueError("max_cols must be positive")
    files = sorted([
        *path.glob("alpha_reg_*/n_modes_*/optimization_history.json"),
        *path.glob("alpha_reg_*/optimization_history.json"),
        *path.glob("n_modes_*/optimization_history.json"),
        *(
            [path / "optimization_history.json"]
            if (path / "optimization_history.json").is_file()
            else []
        ),
    ])
    if not files:
        raise ValueError(f"No optimization data in {path}")
    runs: list[tuple[Path, dict[str, Any], tuple[list[Any], list[Any]], dict[str, Any] | None]] = []
    for file in files:
        history = json.loads(file.read_text())
        curves = _curves_from_run(file.parent, history)
        summary_file = file.parent / "summary.json"
        summary = json.loads(summary_file.read_text()) if summary_file.is_file() else None
        runs.append((file.parent, history, curves, summary))

    alphas = sorted({history["alpha_reg"] for _, history, _, _ in runs})
    modes = sorted({history["n_modes"] for _, history, _, _ in runs})
    n_modes_total = len(modes)
    mode_indices = {mode: i for i, mode in enumerate(modes)}
    shape_handles = [
        plt.Line2D(
            [],
            [],
            **cud_line_style(i, total=n_modes_total, sparse_first=True, with_marker=False),
            linewidth=1.6,
            label=f"$N={mode}$",
        )
        for i, mode in enumerate(modes)
    ]
    marker_handles = [
        plt.Line2D(
            [],
            [],
            **cud_line_style(i, total=n_modes_total, sparse_first=True, with_marker=True),
            linewidth=1.6,
            markersize=4.5,
            label=f"$N={mode}$",
        )
        for i, mode in enumerate(modes)
    ]
    n_bodies = max(
        np_compat
        .asarray(history["final_parameters"]["cos_coefs"])
        .reshape(-1, history["n_modes"] + 1)
        .shape[0]
        for _, history, _, _ in runs
    )
    has_all_near_fields = all((d / "optimized_near_field.json").is_file() for d, _, _, _ in runs)
    if has_all_near_fields:
        extent = json.loads((runs[0][0] / "optimized_near_field.json").read_text())["utot"]["re"][
            "extent"
        ]
    else:
        all_x = [v for _, _, (xs, _), _ in runs for curve in xs for v in curve]
        all_y = [v for _, _, (_, ys), _ in runs for curve in ys for v in curve]
        pad = 0.6
        lim = (
            max(max(abs(min(all_x)), abs(max(all_x))), max(abs(min(all_y)), abs(max(all_y)))) + pad
        )
        extent = [-lim, lim, -lim, lim]
    count = len(alphas)
    grid_cols = min(count, max_cols)
    grid_rows = math.ceil(count / grid_cols)
    legend_pad = 0.14 if grid_rows == 1 else (0.07 if grid_rows == 2 else 0.055)
    row_height_shape = 3.3 if grid_rows <= 2 else 2.75
    row_height_line = 2.9 if grid_rows <= 2 else 2.75

    # 1. Optimized shapes
    if n_bodies <= 2:
        destination = path / "optimized_shape.svg"
        if overwrite or not destination.exists():
            fig, axes = plt.subplots(
                grid_rows,
                grid_cols,
                figsize=(4.2 * grid_cols, max(3.6, row_height_shape * grid_rows)),
                sharex=True,
                sharey=True,
                squeeze=False,
            )
            for idx, alpha in enumerate(alphas):
                row, col = divmod(idx, grid_cols)
                ax = axes[row, col]
                for _, history, (xs, ys), _ in runs:
                    if history["alpha_reg"] != alpha:
                        continue
                    style = cud_line_style(
                        mode_indices[history["n_modes"]],
                        total=n_modes_total,
                        sparse_first=True,
                        with_marker=False,
                    )
                    for x, y in zip(xs, ys, strict=True):
                        ax.plot(x, y, **style, linewidth=1.6)
                history = next(h for _, h, _, _ in runs if h["alpha_reg"] == alpha)
                targets = history.get("target")
                if targets is None:
                    targets = (
                        [history["target_point"]] if history.get("target_point") is not None else []
                    )
                if len(targets) > 1:
                    points = np_compat.asarray(targets)
                    ax.plot(points[:, 0], points[:, 1], ".", color="black", markersize=3)
                elif targets:
                    ax.plot(
                        *targets[0],
                        "X",
                        markersize=4 * plt.rcParams["lines.markersize"],
                        markerfacecolor="black",
                        markeredgewidth=2,
                        markeredgecolor="white",
                    )
                ax.set(
                    xlim=extent[:2],
                    ylim=extent[2:],
                    title=rf"$\alpha = {_format_alpha_math(alpha)}$",
                )
                if row == grid_rows - 1:
                    ax.set_xlabel("x-coordinate")
                if col == 0:
                    ax.set_ylabel("y-coordinate")
                ax.set_aspect("equal")
            for ax in axes.flat[count:]:
                ax.set_visible(False)
            fig.legend(
                handles=shape_handles,
                loc="lower center",
                ncols=len(shape_handles),
                handlelength=2.8,
            )
            fig.tight_layout(rect=(0, legend_pad, 1, 1.0), h_pad=1.6)
            fig.savefig(destination)
            plt.close(fig)
    else:
        run_map = {(h["alpha_reg"], h["n_modes"]): (h, c, s) for _, h, c, s in runs}
        theta = np_compat.linspace(0.0, 2.0 * math.pi, 200)
        mode_chunks = _chunk_sequence(modes, max_cols)
        if overwrite and len(mode_chunks) > 1 and (path / "optimized_shape.svg").exists():
            (path / "optimized_shape.svg").unlink()
        for chunk_idx, mode_chunk in enumerate(mode_chunks):
            destination = _part_path(path, "optimized_shape", chunk_idx, len(mode_chunks))
            if not overwrite and destination.exists():
                continue
            fig, axes = plt.subplots(
                len(alphas),
                len(mode_chunk),
                figsize=(3.3 * len(mode_chunk), 2.85 * len(alphas)),
                sharex=True,
                sharey=True,
                squeeze=False,
            )
            for row, alpha in enumerate(alphas):
                for col, mode in enumerate(mode_chunk):
                    ax = axes[row, col]
                    entry = run_map.get((alpha, mode))
                    if entry is None:
                        ax.set_visible(False)
                        continue
                    _, (xs, ys), _ = entry
                    ax.plot(
                        np_compat.cos(theta),
                        np_compat.sin(theta),
                        "--",
                        color="#4d4d4d",
                        linewidth=0.9,
                    )
                    for x, y in zip(xs, ys, strict=True):
                        ax.fill(x, y, facecolor="#cccccc", edgecolor="black", lw=1.1)
                    ax.set(xlim=extent[:2], ylim=extent[2:])
                    ax.set_aspect("equal")
                    if row == 0:
                        ax.set_title(f"$N = {mode}$")
                    if col == 0:
                        ax.set_ylabel(rf"$\alpha = {_format_alpha_math(alpha)}$")
            fig.tight_layout()
            fig.savefig(destination)
            plt.close(fig)

    # 2. Fourier coefficient decay (RMS across scatterers; per-scatterer optional)
    destination = path / "optimized_coefficients.svg"
    if overwrite or not destination.exists():
        fig, axes = plt.subplots(
            grid_rows,
            grid_cols,
            figsize=(4.0 * grid_cols, max(3.6, row_height_line * grid_rows)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for idx, alpha in enumerate(alphas):
            row, col = divmod(idx, grid_cols)
            ax = axes[row, col]
            for _, history, _, _ in runs:
                if history["alpha_reg"] != alpha:
                    continue
                cos = np_compat.asarray(history["final_parameters"]["cos_coefs"])
                sin = np_compat.asarray(history["final_parameters"]["sin_coefs"])
                if cos.ndim == 1:
                    cos, sin = cos[None, :], sin[None, :]
                rms = np_compat.sqrt(np_compat.mean(cos[:, 1:] ** 2 + sin**2, axis=0))
                ax.semilogy(
                    range(1, sin.shape[1] + 1),
                    np_compat.where(rms > 0, rms, np_compat.nan),
                    **cud_line_style(
                        mode_indices[history["n_modes"]],
                        total=n_modes_total,
                        sparse_first=True,
                        with_marker=True,
                    ),
                    linewidth=1.5,
                    markersize=4.2,
                )
            ax.set_title(rf"$\alpha = {_format_alpha_math(alpha)}$")
            if row == grid_rows - 1:
                ax.set_xlabel("Fourier mode $m$")
            if col == 0:
                if n_bodies == 1:
                    ax.set_ylabel(r"$\sqrt{a_m^2 + b_m^2}$")
                else:
                    ax.set_ylabel(
                        rf"$\sqrt{{\frac{{1}}{{{n_bodies}}} \sum_{{a=1}}^{{{n_bodies}}} (a_{{a, m}}^2 + b_{{a, m}}^2)}}$"
                    )
            ax.grid(True, which="both", alpha=0.25)
        for ax in axes.flat[count:]:
            ax.set_visible(False)
        fig.legend(
            handles=marker_handles,
            loc="lower center",
            ncols=len(marker_handles),
            handlelength=2.8,
        )
        fig.tight_layout(rect=(0, legend_pad, 1, 1.0))
        fig.savefig(destination)
        plt.close(fig)

    if per_scatterer:
        _plot_coefficients_per_scatterer(
            path,
            runs,
            alphas=alphas,
            mode_indices=mode_indices,
            handles=marker_handles,
            n_bodies=n_bodies,
            max_cols=max_cols,
            overwrite=overwrite,
        )

    # 3. Optimization history
    destination = path / "optimization_history.svg"
    if overwrite or not destination.exists():
        fig, axes = plt.subplots(
            grid_rows,
            grid_cols,
            figsize=(4.0 * grid_cols, max(3.6, row_height_line * grid_rows)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for idx, alpha in enumerate(alphas):
            row, col = divmod(idx, grid_cols)
            ax = axes[row, col]
            for _, history, _, _ in runs:
                if history["alpha_reg"] == alpha:
                    m_idx = mode_indices[history["n_modes"]]
                    ax.plot(
                        history["val_hist"],
                        **cud_line_style(
                            m_idx, total=n_modes_total, sparse_first=True, with_marker=False
                        ),
                        linewidth=1.7,
                    )
            ax.set_yscale(
                "log"
                if all(min(y) > 0 for line in ax.lines if (y := line.get_ydata()).size)
                else "symlog"
            )
            ax.set_title(rf"$\alpha = {_format_alpha_math(alpha)}$")
            if row == grid_rows - 1:
                ax.set_xlabel("Iteration")
            if col == 0:
                ax.set_ylabel("Objective value $J$")
            ax.grid(True, which="both", alpha=0.25)
        for ax in axes.flat[count:]:
            ax.set_visible(False)
        fig.legend(
            handles=shape_handles,
            loc="lower center",
            ncols=len(shape_handles),
            handlelength=2.8,
        )
        fig.tight_layout(rect=(0, legend_pad, 1, 1.0))
        fig.savefig(destination)
        plt.close(fig)

    # 4. Total field grid (only when optimized_near_field.json exists)
    if has_all_near_fields:
        field_map = {
            (history["alpha_reg"], history["n_modes"]): (
                history,
                curves,
                json.loads((directory / "optimized_near_field.json").read_text())["utot"]["re"],
            )
            for directory, history, curves, _ in runs
        }
        all_fields = [entry[2] for entry in field_map.values()]
        vmax = max(max(abs(field["vmin"]), abs(field["vmax"])) for field in all_fields)
        xlim = (
            min(field["extent"][0] for field in all_fields),
            max(field["extent"][1] for field in all_fields),
        )
        ylim = (
            min(field["extent"][2] for field in all_fields),
            max(field["extent"][3] for field in all_fields),
        )
        cmap = plt.get_cmap("seismic").with_extremes(bad="gray")
        mode_chunks = _chunk_sequence(modes, max_cols)
        if overwrite and len(mode_chunks) > 1 and (path / "optimized_total_field.svg").exists():
            (path / "optimized_total_field.svg").unlink()
        for chunk_idx, mode_chunk in enumerate(mode_chunks):
            destination = _part_path(path, "optimized_total_field", chunk_idx, len(mode_chunks))
            if not overwrite and destination.exists():
                continue
            fig, axes = plt.subplots(
                len(alphas),
                len(mode_chunk),
                figsize=(
                    3.8 * len(mode_chunk) + 0.7,
                    (2.05 if len(alphas) >= 5 else 2.35) * len(alphas),
                ),
                sharex=True,
                sharey=True,
                squeeze=False,
                layout="constrained",
            )
            image = None
            for row, alpha in enumerate(alphas):
                for column, mode in enumerate(mode_chunk):
                    ax = axes[row, column]
                    entry = field_map.get((alpha, mode))
                    if entry is None:
                        ax.set_visible(False)
                        continue
                    history, (xs, ys), field = entry
                    image = ax.imshow(
                        np_compat.asarray(field["data"], dtype=np_compat.float64).T,
                        extent=field["extent"],
                        origin="lower",
                        cmap=cmap,
                        vmin=-vmax,
                        vmax=vmax,
                    )
                    for x, y in zip(xs, ys, strict=True):
                        ax.plot(x, y, color="black", linewidth=0.8)
                    targets = history.get("target")
                    if targets is None:
                        targets = (
                            [history["target_point"]]
                            if history.get("target_point") is not None
                            else []
                        )
                    if targets:
                        points = np_compat.asarray(targets)
                        ax.plot(
                            points[:, 0],
                            points[:, 1],
                            "x",
                            color="yellow",
                            markersize=8 if len(targets) == 1 else 4,
                        )
                    ax.set_title(rf"$\alpha = {_format_alpha_math(alpha)},\; N = {mode}$")
                    if column == 0:
                        ax.set_ylabel("y-coordinate")
                    if row == len(alphas) - 1:
                        ax.set_xlabel("x-coordinate")
            axes[0, 0].set(xlim=xlim, ylim=ylim)
            if image is not None:
                fig.colorbar(image, ax=axes.ravel().tolist(), label="Real part")
            fig.savefig(destination)
            plt.close(fig)

    # 5. Summary single-axis plots (no subplots)
    def _plot_metric_vs_modes(
        values_by_key: dict[tuple[float, int], float],
        *,
        ylabel: str,
        destination: Path,
        ymin_zero: bool = False,
        auto_log: bool = False,
    ) -> None:
        if not overwrite and destination.exists():
            return
        fig, ax = plt.subplots(figsize=(6.2, 4.1))
        n_alphas = len(alphas)
        all_ys = [v for v in values_by_key.values() if math.isfinite(v)]
        use_log = (
            auto_log
            and bool(all_ys)
            and min(all_ys) > 0
            and (max(all_ys) / min(all_ys) > 100 or max(all_ys) < 1e-3)
        )
        for idx, alpha in enumerate(alphas):
            xs_m = [mode for mode in modes if (alpha, mode) in values_by_key]
            ys_m = [values_by_key[(alpha, mode)] for mode in xs_m]
            if not xs_m:
                continue
            ax.plot(
                xs_m,
                ys_m,
                **cud_line_style(idx, total=n_alphas, sparse_first=True, with_marker=True),
                linewidth=1.7,
                markersize=5.5,
                label=rf"$\alpha = {_format_alpha_math(alpha)}$",
            )
        ax.set_xticks(modes, [str(mode) for mode in modes])
        ax.set_xlabel("Maximum Fourier mode $N$")
        ax.set_ylabel(ylabel)
        if use_log:
            ax.set_yscale("log")
        elif ymin_zero:
            ax.set_ylim(bottom=0.0)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(handlelength=2.8)
        fig.tight_layout()
        fig.savefig(destination)
        plt.close(fig)

    if len(modes) > 1 or len(alphas) > 1:
        final_obj = {
            (history["alpha_reg"], history["n_modes"]): float(history["val_hist"][-1])
            for _, history, _, _ in runs
            if history.get("val_hist")
        }
        if final_obj:
            _plot_metric_vs_modes(
                final_obj,
                ylabel="Final objective value $J$",
                destination=path / "final_objective.svg",
                ymin_zero=True,
                auto_log=True,
            )

        if all(summary is not None and "disk_red_pct" in summary for _, _, _, summary in runs):
            _plot_metric_vs_modes(
                {
                    (history["alpha_reg"], history["n_modes"]): float(summary["disk_red_pct"])
                    for _, history, _, summary in runs
                    if summary is not None
                },
                ylabel=r"Field energy reduction in $B_1$ (%)",
                destination=path / "disk_energy_reduction.svg",
            )

        if all(summary is not None and "sigma_cloak_only" in summary for _, _, _, summary in runs):
            _plot_metric_vs_modes(
                {
                    (history["alpha_reg"], history["n_modes"]): float(summary["sigma_cloak_only"])
                    for _, history, _, summary in runs
                    if summary is not None
                },
                ylabel=r"Cloak scattering cross-section $\sigma_{\mathrm{cloak}}$",
                destination=path / "sigma_cloak.svg",
                ymin_zero=True,
            )

        if all(summary is not None and "opt_elapsed_s" in summary for _, _, _, summary in runs):
            _plot_metric_vs_modes(
                {
                    (history["alpha_reg"], history["n_modes"]): float(summary["opt_elapsed_s"])
                    for _, history, _, summary in runs
                    if summary is not None
                },
                ylabel="Computation time (s)",
                destination=path / "elapsed_time.svg",
                ymin_zero=True,
            )

        if all((directory / "blind_eval_fields.npz").is_file() for directory, _, _, _ in runs):
            destination = path / "blind_reduction_boxplot.svg"
            if overwrite or not destination.exists():
                blind_map: dict[tuple[float, int], Any] = {}
                for directory, history, _, _ in runs:
                    with np_compat.load(directory / "blind_eval_fields.npz") as npz:
                        if "reductions_pct" in npz.files:
                            blind_map[(history["alpha_reg"], history["n_modes"])] = np_compat.asarray(
                                npz["reductions_pct"], dtype=np_compat.float64
                            )
                if blind_map:
                    fig, ax = plt.subplots(figsize=(7.2, 4.4))
                    offsets = (
                        np_compat.linspace(-0.27, 0.27, len(modes))
                        if len(modes) > 1
                        else np_compat.asarray([0.0])
                    )
                    width = 0.145 if len(modes) > 1 else 0.35
                    legend_handles: list[Patch] = []
                    for m_idx, mode in enumerate(modes):
                        color = CUD_COLORS[m_idx % len(CUD_COLORS)]
                        hatch = CUD_HATCHES[m_idx % len(CUD_HATCHES)]
                        marker = CUD_MARKERS[m_idx % len(CUD_MARKERS)]
                        face = mcolors.to_rgba(color, 0.30)
                        legend_handles.append(
                            Patch(
                                facecolor=face,
                                edgecolor=color,
                                hatch=hatch,
                                linewidth=1.2,
                                label=f"$N = {mode}$",
                            )
                        )
                        for g_idx, alpha in enumerate(alphas):
                            samples = blind_map.get((alpha, mode))
                            if samples is None:
                                continue
                            bp = ax.boxplot(
                                [samples],
                                positions=[float(g_idx + offsets[m_idx])],
                                widths=width,
                                patch_artist=True,
                                manage_ticks=False,
                                boxprops={
                                    "facecolor": face,
                                    "edgecolor": color,
                                    "linewidth": 1.2,
                                },
                                medianprops={"color": "black", "linewidth": 1.6},
                                whiskerprops={"color": color, "linewidth": 1.1},
                                capprops={"color": color, "linewidth": 1.1},
                                flierprops={
                                    "marker": marker,
                                    "markersize": 3.5,
                                    "markerfacecolor": "none",
                                    "markeredgecolor": color,
                                    "markeredgewidth": 0.9,
                                },
                            )
                            for patch in bp["boxes"]:
                                patch.set_hatch(hatch)
                    for g_idx in range(len(alphas) - 1):
                        ax.axvline(g_idx + 0.5, color="#bbbbbb", linestyle=":", linewidth=0.9)
                    ax.set_xticks(
                        list(range(len(alphas))),
                        [rf"$\alpha = {_format_alpha_math(a)}$" for a in alphas],
                    )
                    ax.set_xlim(-0.5, len(alphas) - 0.5)
                    ax.set_xlabel(r"Regularization parameter $\alpha$")
                    ax.set_ylabel("Scattering cross-section reduction (%)")
                    ax.grid(True, axis="y", alpha=0.3)
                    ax.legend(handles=legend_handles, loc="lower right", handlelength=2.2)
                    fig.tight_layout()
                    fig.savefig(destination)
                    plt.close(fig)


def _fit_star_shape_from_curve(curve: Any, /, *, n_modes: int = 5) -> ParameterShape:
    pts = np_compat.asarray(curve, dtype=np_compat.float64)
    angles = np_compat.atan2(pts[:, 1], pts[:, 0])
    radii = np_compat.hypot(pts[:, 0], pts[:, 1])
    basis = [np_compat.ones_like(angles)]
    for m in range(1, n_modes + 1):
        basis.append(np_compat.cos(m * angles))
        basis.append(np_compat.sin(m * angles))
    design = np_compat.stack(basis, axis=-1)
    coefs = np_compat.linalg.lstsq(design, radii, rcond=None)[0]
    cos_coefs = np_compat.zeros((1, n_modes + 1), dtype=np_compat.float64)
    sin_coefs = np_compat.zeros((1, n_modes), dtype=np_compat.float64)
    cos_coefs[0, 0] = coefs[0]
    for m in range(1, n_modes + 1):
        cos_coefs[0, m] = coefs[2 * m - 1]
        sin_coefs[0, m - 1] = coefs[2 * m]
    return ParameterShape(
        center=np_compat.zeros((1, 2), dtype=np_compat.float64),
        cos_coefs=cos_coefs,
        sin_coefs=sin_coefs,
    )


def _combine_parameter_shapes(first: ParameterShape, second: ParameterShape, /) -> ParameterShape:
    m = max(first.sin_coefs.shape[-1], second.sin_coefs.shape[-1])

    def _pad(arr: Array, target_cols: int) -> Array:
        pad_width = target_cols - arr.shape[-1]
        if pad_width <= 0:
            return arr
        return np_compat.pad(arr, ((0, 0), (0, pad_width)))

    return ParameterShape(
        center=np_compat.concatenate([first.center, second.center], axis=0),
        cos_coefs=np_compat.concatenate(
            [_pad(first.cos_coefs, m + 1), _pad(second.cos_coefs, m + 1)], axis=0
        ),
        sin_coefs=np_compat.concatenate(
            [_pad(first.sin_coefs, m), _pad(second.sin_coefs, m)], axis=0
        ),
    )


def _eval_transmission_grid(
    shape: ParameterShape,
    /,
    *,
    k0: complex,
    k1: complex,
    lam: float,
    n_solve: int,
    extent: tuple[float, float, float, float],
    grid_n: int,
) -> Any:
    direction = np_compat.asarray([1.0, 0.0], dtype=np_compat.float64)
    k0_arr = np_compat.asarray(k0, dtype=np_compat.complex128)
    k1_arr = np_compat.asarray(k1, dtype=np_compat.complex128)
    lam_arr = np_compat.asarray(lam, dtype=np_compat.float64)
    incident = plane_wave(k0_arr, direction)
    incident_grad = plane_wave_grad(k0_arr, direction)
    density = scattering_transmission(
        k0=k0_arr,
        k1=k1_arr,
        lam=lam_arr,
        shape=shape,
        incident_field=incident,
        incident_gradient=incident_grad,
        n=n_solve,
    )
    xs = np_compat.linspace(extent[0], extent[1], grid_n, dtype=np_compat.float64)
    ys = np_compat.linspace(extent[2], extent[3], grid_n, dtype=np_compat.float64)
    gx, gy = np_compat.meshgrid(xs, ys, indexing="ij")
    pts = np_compat.stack([gx.ravel(), gy.ravel()], axis=-1)
    # Classify interior points per body using polar radius of each star-shaped body.
    dx = pts[:, None, 0] - shape.center[None, :, 0]
    dy = pts[:, None, 1] - shape.center[None, :, 1]
    angles = np_compat.atan2(dy, dx)
    r_pts = np_compat.hypot(dx, dy)
    r_bnd = np_compat.broadcast_to(shape.cos_coefs[None, :, 0], angles.shape).copy()
    for m in range(1, shape.sin_coefs.shape[-1] + 1):
        r_bnd = (
            r_bnd
            + shape.cos_coefs[None, :, m] * np_compat.cos(m * angles)
            + shape.sin_coefs[None, :, m - 1] * np_compat.sin(m * angles)
        )
    inside = r_pts < r_bnd
    any_inside = np_compat.any(inside, axis=-1)
    u_tot = np_compat.empty(pts.shape[0], dtype=np_compat.complex128)
    ext_idx = np_compat.nonzero(~any_inside)[0]
    if ext_idx.size:
        ext_pts = pts[ext_idx]
        u_tot[ext_idx] = incident(ext_pts) + near_field_transmission(
            density, ext_pts, n=n_solve, shape=shape, k0=k0_arr
        )
    in_idx = np_compat.nonzero(any_inside)[0]
    if in_idx.size:
        u_in_all = interior_field_transmission(
            density,
            pts[in_idx],
            n=n_solve,
            shape=shape,
            k1=k1_arr,
            lam=lam_arr,
        )
        body_of_pt = np_compat.argmax(inside[in_idx], axis=-1)
        u_tot[in_idx] = u_in_all[np_compat.arange(in_idx.size), body_of_pt]
    return u_tot.reshape(grid_n, grid_n)


def _scattering_cross_section(
    shape: ParameterShape, /, *, k0: complex, k1: complex, lam: float, n_solve: int
) -> float:
    direction = np_compat.asarray([1.0, 0.0], dtype=np_compat.float64)
    k0_arr = np_compat.asarray(k0, dtype=np_compat.complex128)
    k1_arr = np_compat.asarray(k1, dtype=np_compat.complex128)
    lam_arr = np_compat.asarray(lam, dtype=np_compat.float64)
    incident = plane_wave(k0_arr, direction)
    incident_grad = plane_wave_grad(k0_arr, direction)
    density = scattering_transmission(
        k0=k0_arr,
        k1=k1_arr,
        lam=lam_arr,
        shape=shape,
        incident_field=incident,
        incident_gradient=incident_grad,
        n=n_solve,
    )
    n_angles = 2 * n_solve - 1
    angles = np_compat.linspace(
        0.0, 2.0 * math.pi, n_angles, endpoint=False, dtype=np_compat.float64
    )
    u_inf = far_field_transmission(density, angles, n=n_solve, shape=shape, k0=k0_arr)
    return float(np_compat.mean(np_compat.abs(u_inf) ** 2))


def evaluate_cloak(
    path: Path,
    /,
    *,
    n_objects: int = 50,
    n_ref: int = 72,
    seed: int = 0,
    object_index: int = 0,
    grid_n: int = 200,
    extent: float = 5.5,
    overwrite: bool = False,
) -> None:
    """Evaluate optimized transmission cloak(s) on random hidden objects inside the unit disk."""
    run_dirs = (
        [path]
        if (path / "optimization_history.json").is_file()
        else sorted(f.parent for f in path.rglob("optimization_history.json"))
    )
    if not run_dirs:
        raise ValueError(f"No optimization_history.json found under {path}")

    rng = np_compat.random.default_rng(seed)
    hidden_shapes: list[ParameterShape] = []
    t_check = np_compat.linspace(0.0, 2.0 * math.pi, 256, endpoint=False, dtype=np_compat.float64)
    for _ in range(n_objects):
        r0 = float(rng.uniform(0.45, 0.70))
        modes = 5
        decay = 1.0 / (np_compat.arange(1, modes + 1, dtype=np_compat.float64) ** 2)
        a_m = rng.normal(0.0, 0.12, size=modes) * decay
        b_m = rng.normal(0.0, 0.12, size=modes) * decay
        cos_c = np_compat.concatenate([[r0], a_m])[None, :]
        sin_c = b_m[None, :]
        obj = ParameterShape(
            center=np_compat.zeros((1, 2), dtype=np_compat.float64),
            cos_coefs=cos_c,
            sin_coefs=sin_c,
        )
        pts = np_compat.asarray(obj.x(t_check))[:, 0, :]
        r_max_cur = float(np_compat.max(np_compat.hypot(pts[:, 0], pts[:, 1])))
        if r_max_cur > 0.85:
            scale = 0.85 / r_max_cur
            obj = ParameterShape(
                center=obj.center, cos_coefs=obj.cos_coefs * scale, sin_coefs=obj.sin_coefs * scale
            )
        hidden_shapes.append(obj)

    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        npz_path = run_dir / "blind_eval_fields.npz"
        if not overwrite and summary_path.is_file() and npz_path.is_file():
            continue
        history = json.loads((run_dir / "optimization_history.json").read_text())
        if history.get("k_interior") is None:
            continue
        k0 = _parse_complex(history["k"])
        k1 = _parse_complex(history["k_interior"])
        lam = float(history.get("transmission_lambda", 1.0))
        cloak = _shape_from_history(history)

        bare_sigmas = np_compat.empty(n_objects, dtype=np_compat.float64)
        cloaked_sigmas = np_compat.empty(n_objects, dtype=np_compat.float64)
        for idx, obj in enumerate(tqdm(hidden_shapes, desc=f"eval {run_dir.name}")):
            bare_sigmas[idx] = _scattering_cross_section(obj, k0=k0, k1=k1, lam=lam, n_solve=n_ref)
            combined = _combine_parameter_shapes(cloak, obj)
            cloaked_sigmas[idx] = _scattering_cross_section(
                combined, k0=k0, k1=k1, lam=lam, n_solve=n_ref
            )
        reductions_pct = 100.0 * (1.0 - cloaked_sigmas / bare_sigmas)
        sigma_cloak_only = _scattering_cross_section(cloak, k0=k0, k1=k1, lam=lam, n_solve=n_ref)

        rep_obj = hidden_shapes[object_index % n_objects]
        ext = (-extent, extent, -extent, extent)
        u_bare = _eval_transmission_grid(
            rep_obj, k0=k0, k1=k1, lam=lam, n_solve=n_ref, extent=ext, grid_n=grid_n
        )
        u_cloaked = _eval_transmission_grid(
            _combine_parameter_shapes(cloak, rep_obj),
            k0=k0,
            k1=k1,
            lam=lam,
            n_solve=n_ref,
            extent=ext,
            grid_n=grid_n,
        )
        obj_curve = np_compat.asarray(rep_obj.x(t_check))[:, 0, :]
        np_compat.savez_compressed(
            npz_path,
            u_bare=u_bare,
            u_cloaked=u_cloaked,
            extent=np_compat.asarray(ext, dtype=np_compat.float64),
            obj_curve=obj_curve,
            bare_sigmas=bare_sigmas,
            cloaked_sigmas=cloaked_sigmas,
            reductions_pct=reductions_pct,
        )
        summary = {
            "name": run_dir.name,
            "n_bodies": int(cloak.center.shape[0]),
            "k0": float(k0.real),
            "k1": float(k1.real),
            "lam": lam,
            "alpha_reg": float(history["alpha_reg"]),
            "n_modes": int(history["n_modes"]),
            "steps_completed": len(history["val_hist"]) - 1,
            "sigma_cloak_only": sigma_cloak_only,
            "bare_median": float(np_compat.median(bare_sigmas)),
            "cloaked_median": float(np_compat.median(cloaked_sigmas)),
            "blind_red_median_pct": float(np_compat.median(reductions_pct)),
            "blind_red_p10_pct": float(np_compat.percentile(reductions_pct, 10)),
            "blind_red_p90_pct": float(np_compat.percentile(reductions_pct, 90)),
            "blind_red_min_pct": float(np_compat.min(reductions_pct)),
            "blind_red_max_pct": float(np_compat.max(reductions_pct)),
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")


def _save_wavefield(
    field: Any,
    extent: Any,
    *,
    obj_curve: Any,
    cloak_curves: tuple[list[Any], list[Any]] | None,
    mode: str,
    destination: Path,
    title: str | None = None,
    fig_width: float | None = None,
    font_size: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    x0, x1 = xlim if xlim is not None else (float(extent[0]), float(extent[1]))
    y0, y1 = ylim if ylim is not None else (float(extent[2]), float(extent[3]))
    aspect = (x1 - x0) / (y1 - y0) if y1 > y0 else 1.0
    if fig_width is not None:
        figsize = (fig_width, max(1.6, (fig_width - 0.85) / aspect + 0.42))
    else:
        figsize = (5.5, 4.8)
    rc_ctx = (
        plt.rc_context({
            "font.size": font_size,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
        })
        if font_size is not None
        else plt.rc_context({})
    )
    with rc_ctx:
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        if mode == "re":
            data = np_compat.real(field)
            cmap, vmin, vmax, cbar_label = "RdBu_r", -2.0, 2.0, r"$\mathrm{Re}(u_{\mathrm{tot}})$"
        else:
            data = np_compat.abs(field)
            cmap, vmin, vmax, cbar_label = "viridis", 0.0, 2.0, r"$|u_{\mathrm{tot}}|$"
        im = ax.imshow(data.T, extent=extent, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.plot(
            np_compat.append(obj_curve[:, 0], obj_curve[0, 0]),
            np_compat.append(obj_curve[:, 1], obj_curve[0, 1]),
            color="black" if mode == "re" else "white",
            linewidth=1.5,
        )
        if cloak_curves is not None:
            xs, ys = cloak_curves
            for x, y in zip(xs, ys, strict=True):
                ax.plot(x, y, color="black" if mode == "re" else "white", linewidth=1.0)
        theta = np_compat.linspace(0.0, 2.0 * math.pi, 200)
        ax.plot(
            np_compat.cos(theta),
            np_compat.sin(theta),
            "--",
            color="gray" if mode == "re" else "lightgray",
            linewidth=0.9,
            alpha=0.85,
        )
        ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="$x$", ylabel="$y$")
        if title is not None:
            ax.set_title(title)
        ax.set_aspect("equal")
        cbar = fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.9)
        if font_size is not None:
            cbar.ax.tick_params(labelsize=font_size)
            cbar.set_label(cbar_label, size=font_size)
        fig.savefig(
            destination,
            dpi=220 if fig_width is not None else 200,
            bbox_inches="tight" if fig_width is not None else None,
            pad_inches=0.03,
        )
        plt.close(fig)


def plot_eval_cloak(
    paths: tuple[Path, ...],
    /,
    *,
    out: Path | None = None,
    labels: tuple[str, ...] | None = None,
    reevaluate_shared: bool = True,
    fig_width: float | None = None,
    font_size: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Plot standalone wavefields, shapes, convergence, and 50-object blind distributions."""
    if not paths:
        raise ValueError("Provide at least one evaluated cloak directory")
    out_dir = (
        out
        if out is not None
        else (paths[0] / "plots" if len(paths) == 1 else paths[0].parent / "plots")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded: list[dict[str, Any]] = []
    for idx, directory in enumerate(paths):
        history = json.loads((directory / "optimization_history.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        npz = np_compat.load(directory / "blind_eval_fields.npz")
        default_label = rf"$\alpha = {history['alpha_reg']:g},\; N = {history['n_modes']}$"
        label = labels[idx] if labels is not None and idx < len(labels) else default_label
        slug = (
            f"{directory.parent.name}_{directory.name}"
            if directory.parent.name.startswith("alpha_reg_")
            else directory.name
        )
        loaded.append({
            "dir": directory,
            "slug": slug,
            "label": label,
            "history": history,
            "summary": summary,
            "npz": {k: npz[k] for k in npz.files},
            "curves": _curves_from_run(directory, history),
        })

    ref_npz = loaded[0]["npz"]
    ref_obj_curve = ref_npz["obj_curve"]
    ref_extent = ref_npz["extent"]
    ref_u_bare = ref_npz["u_bare"]
    ref_shape = (
        _fit_star_shape_from_curve(ref_obj_curve) if len(loaded) > 1 and reevaluate_shared else None
    )

    # 1. Bare wavefields
    _save_wavefield(
        ref_u_bare,
        ref_extent,
        obj_curve=ref_obj_curve,
        cloak_curves=None,
        mode="re",
        destination=out_dir / "bare_re_u.png",
        fig_width=fig_width,
        font_size=font_size,
        xlim=xlim,
        ylim=ylim,
    )
    _save_wavefield(
        ref_u_bare,
        ref_extent,
        obj_curve=ref_obj_curve,
        cloak_curves=None,
        mode="abs",
        destination=out_dir / "bare_abs_u.png",
        fig_width=fig_width,
        font_size=font_size,
        xlim=xlim,
        ylim=ylim,
    )

    # 2. Cloaked wavefields & standalone shapes
    theta = np_compat.linspace(0.0, 2.0 * math.pi, 200)
    for idx, item in enumerate(loaded):
        u_cloaked = item["npz"]["u_cloaked"]
        extent = item["npz"]["extent"]
        obj_curve = item["npz"]["obj_curve"]
        if (
            idx > 0
            and ref_shape is not None
            and (
                obj_curve.shape != ref_obj_curve.shape
                or float(np_compat.max(np_compat.abs(obj_curve - ref_obj_curve))) > 1e-6
            )
        ):
            history = item["history"]
            k0 = _parse_complex(history["k"])
            k1 = _parse_complex(history["k_interior"])
            lam = float(history.get("transmission_lambda", 1.0))
            combined = _combine_parameter_shapes(_shape_from_history(history), ref_shape)
            u_cloaked = _eval_transmission_grid(
                combined,
                k0=k0,
                k1=k1,
                lam=lam,
                n_solve=int(history.get("n", 48)),
                extent=(
                    float(ref_extent[0]),
                    float(ref_extent[1]),
                    float(ref_extent[2]),
                    float(ref_extent[3]),
                ),
                grid_n=ref_u_bare.shape[0],
            )
            extent = ref_extent
            obj_curve = ref_obj_curve

        _save_wavefield(
            u_cloaked,
            extent,
            obj_curve=obj_curve,
            cloak_curves=item["curves"],
            mode="re",
            destination=out_dir / f"{item['slug']}_re_u.png",
            fig_width=fig_width,
            font_size=font_size,
            xlim=xlim,
            ylim=ylim,
        )
        _save_wavefield(
            u_cloaked,
            extent,
            obj_curve=obj_curve,
            cloak_curves=item["curves"],
            mode="abs",
            destination=out_dir / f"{item['slug']}_abs_u.png",
            fig_width=fig_width,
            font_size=font_size,
            xlim=xlim,
            ylim=ylim,
        )

        # Standalone shape SVG
        fig, ax = plt.subplots(figsize=(5.0, 5.0))
        ax.plot(np_compat.cos(theta), np_compat.sin(theta), "--", color="#4d4d4d", lw=1.0)
        xs, ys = item["curves"]
        for x, y in zip(xs, ys, strict=True):
            ax.fill(x, y, facecolor="#cccccc", edgecolor="black", lw=1.4)
        ax.set(xlim=extent[:2], ylim=extent[2:], xlabel="$x$", ylabel="$y$")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(out_dir / f"{item['slug']}_shape.svg")
        plt.close(fig)

    # 3. Convergence curve SVG
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    n_loaded = len(loaded)
    for idx, item in enumerate(loaded):
        ax.plot(
            item["history"]["val_hist"],
            **cud_line_style(idx, total=n_loaded, sparse_first=False, with_marker=False),
            linewidth=1.8,
            label=item["label"],
        )
    ax.set_yscale("log")
    ax.set(xlabel="Iteration", ylabel="Objective value $J$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(handlelength=2.8)
    fig.tight_layout()
    fig.savefig(out_dir / "convergence.svg")
    plt.close(fig)

    # 4. 50-object blind reduction histogram SVG
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    all_reds = np_compat.concatenate([item["npz"]["reductions_pct"] for item in loaded])
    lo, hi = float(np_compat.min(all_reds)), float(np_compat.max(all_reds))
    n_bins = 15 if len(loaded) == 1 else 30
    bin_edges = np_compat.linspace(lo, hi, n_bins + 1) if hi > lo else n_bins
    for idx, item in enumerate(loaded):
        reds = item["npz"]["reductions_pct"]
        med = float(np_compat.median(reds))
        ax.hist(
            reds,
            bins=bin_edges,
            alpha=0.65,
            color=CUD_COLORS[idx % len(CUD_COLORS)],
            hatch=CUD_HATCHES[idx % len(CUD_HATCHES)],
            edgecolor="black",
            label=f"{item['label']} (median {med:+.1f}%)",
        )
    ax.set(
        xlabel="Scattering cross-section reduction (%)",
        ylabel="Count (50 random objects)",
    )
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "distribution_histogram.svg")
    plt.close(fig)

    # 5. Bare vs. cloaked scattering cross-section scatter SVG
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    all_vals = []
    for idx, item in enumerate(loaded):
        bare = item["npz"]["bare_sigmas"]
        cloaked = item["npz"]["cloaked_sigmas"]
        all_vals.extend([float(np_compat.max(bare)), float(np_compat.max(cloaked))])
        ax.scatter(
            bare,
            cloaked,
            alpha=0.8,
            s=32,
            color=CUD_COLORS[idx % len(CUD_COLORS)],
            marker=CUD_MARKERS[idx % len(CUD_MARKERS)],
            edgecolors="black",
            linewidths=0.4,
            label=item["label"],
        )
    hi = max(all_vals) * 1.05
    ax.plot(
        [0.0, hi],
        [0.0, hi],
        "--",
        color="gray",
        lw=1.0,
        label=r"$\sigma_{\mathrm{cloaked}} = \sigma_{\mathrm{bare}}$",
    )
    ax.set(
        xlim=(0.0, hi),
        ylim=(0.0, hi),
        xlabel=r"Bare cross-section $\sigma_{\mathrm{bare}}$",
        ylabel=r"Cloaked cross-section $\sigma_{\mathrm{cloaked}}$",
    )
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "distribution_scatter.svg")
    plt.close(fig)


_NEAR_FIELD_LABELS: dict[tuple[str, str], str] = {
    ("utot", "re"): r"$\mathrm{Re}(u_{\mathrm{tot}})$",
    ("utot", "im"): r"$\mathrm{Im}(u_{\mathrm{tot}})$",
    ("utot", "abs"): r"$|u_{\mathrm{tot}}|$",
    ("uscat", "re"): r"$\mathrm{Re}(u_{\mathrm{scat}})$",
    ("uscat", "im"): r"$\mathrm{Im}(u_{\mathrm{scat}})$",
    ("uscat", "abs"): r"$|u_{\mathrm{scat}}|$",
    ("uin", "re"): r"$\mathrm{Re}(u_{\mathrm{in}})$",
    ("uin", "im"): r"$\mathrm{Im}(u_{\mathrm{in}})$",
    ("uin", "abs"): r"$|u_{\mathrm{in}}|$",
}


def plot_near_fields(
    paths: tuple[Path, ...],
    /,
    *,
    out: Path | None = None,
    field: Literal["utot", "uscat", "uin"] = "utot",
    component: Literal["re", "im", "abs"] = "re",
    shared_scale: bool = True,
    show_title: bool = False,
    fmt: Literal["png", "svg"] = "png",
    dpi: int = 200,
    fig_width: float | None = None,
    font_size: float | None = None,
) -> list[Path]:
    """Extract and plot standalone near-field wavefields from optimization run directories."""
    if not paths:
        raise ValueError("Provide at least one optimization run directory")
    if out is not None:
        out_dir = out
    elif len(paths) == 1:
        out_dir = paths[0] / "plots"
    else:
        out_dir = Path(os.path.commonpath([p.resolve() for p in paths])) / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded: list[dict[str, Any]] = []
    for directory in paths:
        history = json.loads((directory / "optimization_history.json").read_text())
        near_field_path = directory / "optimized_near_field.json"
        near_field_data = json.loads(near_field_path.read_text())
        if field not in near_field_data or component not in near_field_data[field]:
            raise KeyError(f"Field '{field}.{component}' not found in {near_field_path}")
        entry = near_field_data[field][component]
        slug = (
            f"{directory.parent.name}_{directory.name}"
            if directory.parent.name.startswith("alpha_reg_")
            else directory.name
        )
        loaded.append({
            "slug": slug,
            "history": history,
            "curves": _curves_from_run(directory, history),
            "entry": entry,
        })

    if component == "abs":
        cmap = plt.get_cmap("viridis").with_extremes(bad="gray")
        shared_vmin = 0.0
        shared_vmax = max(float(item["entry"]["vmax"]) for item in loaded)
    else:
        cmap = plt.get_cmap("seismic").with_extremes(bad="gray")
        shared_vmax = max(
            max(abs(float(item["entry"]["vmin"])), abs(float(item["entry"]["vmax"])))
            for item in loaded
        )
        shared_vmin = -shared_vmax

    cbar_label = _NEAR_FIELD_LABELS[field, component]
    saved: list[Path] = []
    for item in loaded:
        entry = item["entry"]
        history = item["history"]
        xs, ys = item["curves"]
        extent = entry["extent"]
        width = float(extent[1]) - float(extent[0])
        height = float(extent[3]) - float(extent[2])
        aspect = width / height if height > 0 else 1.0
        if fig_width is not None:
            actual_width = fig_width
            fig_height = max(1.6, (fig_width - 0.85) / aspect + 0.45)
        else:
            fig_height = 3.4
            actual_width = max(4.6, fig_height * aspect + 0.9)
        if shared_scale:
            vmin, vmax = shared_vmin, shared_vmax
        elif component == "abs":
            vmin, vmax = 0.0, float(entry["vmax"])
        else:
            mag = max(abs(float(entry["vmin"])), abs(float(entry["vmax"])))
            vmin, vmax = -mag, mag

        rc_ctx = (
            plt.rc_context({
                "font.size": font_size,
                "axes.labelsize": font_size,
                "xtick.labelsize": font_size,
                "ytick.labelsize": font_size,
            })
            if font_size is not None
            else plt.rc_context({})
        )
        with rc_ctx:
            fig, ax = plt.subplots(figsize=(actual_width, fig_height), layout="constrained")
            image = ax.imshow(
                np_compat.asarray(entry["data"], dtype=np_compat.float64).T,
                extent=extent,
                origin="lower",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
            for x, y in zip(xs, ys, strict=True):
                ax.plot(x, y, color="black", linewidth=1.0)
            targets = history.get("target")
            if targets is None:
                targets = (
                    [history["target_point"]] if history.get("target_point") is not None else []
                )
            if targets:
                points = np_compat.asarray(targets)
                ax.plot(
                    points[:, 0],
                    points[:, 1],
                    "x",
                    color="yellow",
                    markersize=7 if len(targets) == 1 else 4,
                    markeredgewidth=1.4,
                )
            ax.set(
                xlim=extent[:2],
                ylim=extent[2:],
                xlabel="$x$",
                ylabel="$y$",
            )
            if show_title:
                alpha_tex = _format_alpha_math(history["alpha_reg"])
                ax.set_title(rf"$\alpha = {alpha_tex},\; N = {history['n_modes']}$")
            ax.set_aspect("equal")
            cbar = fig.colorbar(image, ax=ax, label=cbar_label, shrink=0.92, pad=0.03)
            if font_size is not None:
                cbar.ax.tick_params(labelsize=font_size)
                cbar.set_label(cbar_label, size=font_size)
            destination = out_dir / f"{item['slug']}_{field}_{component}.{fmt}"
            fig.savefig(
                destination,
                dpi=dpi,
                bbox_inches="tight" if fig_width is not None else None,
                pad_inches=0.03,
            )
            plt.close(fig)
        saved.append(destination)
    return saved
