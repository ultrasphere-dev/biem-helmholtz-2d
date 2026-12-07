from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import array_api_compat.numpy as np_compat
import orjson
from array_api.latest import Array
from array_api_compat import array_namespace
from array_api_shape_check import check_shapes
from ie_circle import NystromInterpolant, trapezoidal_quadrature
from matplotlib import pyplot as plt
from tqdm import tqdm

from biem_helmholtz_2d._acoustic import plot_near_field_prepare, scattering_dirichlet
from biem_helmholtz_2d._incident import plane_wave, plane_wave_grad, plane_wave_hessian
from biem_helmholtz_2d._objective import (
    field_objective,
    field_objective_derivative,
)
from biem_helmholtz_2d._pairs import off_diagonal_indices
from biem_helmholtz_2d._transmission import (
    near_field_transmission,
    scattering_transmission,
    transmission_field_objective,
    transmission_field_objective_derivative,
)
from biem_helmholtz_2d.optimization._shape import ParameterShape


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
    r_min: float = 0.25,
    r_max: float = 2.0,
    min_clearance: float = 0.1,
    barrier_weight: float = 1e-3,
    barrier_buffer: float = 0.2,
    barzilai_borwein: bool = False,
    lbfgs: bool = False,
    lbfgs_memory: int = 10,
    k_interior: complex | None = None,
    transmission_lambda: float = 1.0,
) -> None:
    r"""
    Example optimization using regularized projected gradient descent.

    Minimizes the mean squared total-field error at ``target``, optionally
    adding the mean far-field intensity, subject to
    $\sum \sqrt{a_n^2 + b_n^2} \le 1$, where
    $u_{\mathrm{total}} = u_{\mathrm{scat}} + u_{\mathrm{inc}}$.
    The constant Fourier coefficient is fixed to $1$ on each body. The
    coefficients of each body are projected independently. Centers are fixed
    and separated by more than $4$. At equality the constraint can admit a
    zero radius, so it does not by itself guarantee a regular boundary.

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
            modes_proj = project_coefficients(modes_arr, weights=mode_weights, bound=1.0)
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
            elif not evolved:
                raise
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


def example_optimization_plot(path: Path, /) -> None:
    """Compare regularization values and mode counts in study-level figures."""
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
    results = [
        (
            json.loads(file.read_text()),
            json.loads((file.parent / "optimized_shape.json").read_text()),
        )
        for file in files
    ]
    alphas = sorted({history["alpha_reg"] for history, _ in results})
    modes = sorted({history["n_modes"] for history, _ in results})
    colors = {mode: f"C{i % 10}" for i, mode in enumerate(modes)}
    handles = [plt.Line2D([], [], color=colors[mode], label=f"{mode} modes") for mode in modes]
    extent = json.loads((files[0].parent / "optimized_near_field.json").read_text())["utot"]["re"][
        "extent"
    ]
    count = len(alphas)

    fig, axes = plt.subplots(
        1, count, figsize=(4 * count, 4.5), sharex=True, sharey=True, squeeze=False
    )
    for column, alpha in enumerate(alphas):
        ax = axes[0, column]
        for history, shape in results:
            if history["alpha_reg"] != alpha:
                continue
            xs, ys = shape["x"], shape["y"]
            if xs and isinstance(xs[0], (int, float)):
                xs, ys = [xs], [ys]
            for x, y in zip(xs, ys, strict=True):
                ax.plot(x, y, color=colors[history["n_modes"]])
        history = next(history for history, _ in results if history["alpha_reg"] == alpha)
        targets = history.get("target")
        if targets is None:
            targets = [history["target_point"]] if history.get("target_point") is not None else []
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
            xlabel="x-coordinate",
            title=f"Sobolev parameter alpha={alpha:g}",
        )
        ax.set_aspect("equal")
    axes[0, 0].set_ylabel("y-coordinate")
    fig.suptitle("Optimized scatterer boundaries")
    fig.legend(handles=handles, loc="lower center", ncols=len(handles))
    fig.tight_layout(rect=(0, 0.18, 1, 0.95))
    destination = path / "optimized_shape.svg"
    if not destination.exists():
        fig.savefig(destination)
    plt.close(fig)

    n_bodies = max(
        np_compat
        .asarray(history["final_parameters"]["cos_coefs"])
        .reshape(-1, history["n_modes"] + 1)
        .shape[0]
        for history, _ in results
    )
    fig, axes = plt.subplots(
        2 * n_bodies,
        count,
        figsize=(4 * count, 2.5 * 2 * n_bodies),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for column, alpha in enumerate(alphas):
        for history, _ in results:
            if history["alpha_reg"] != alpha:
                continue
            cos = np_compat.asarray(history["final_parameters"]["cos_coefs"])
            sin = np_compat.asarray(history["final_parameters"]["sin_coefs"])
            if cos.ndim == 1:
                cos, sin = cos[None, :], sin[None, :]
            frequencies = range(1, sin.shape[1] + 1)
            for body in range(cos.shape[0]):
                cos_magnitude = np_compat.abs(cos[body, 1:])
                sin_magnitude = np_compat.abs(sin[body])
                axes[2 * body, column].semilogy(
                    frequencies,
                    np_compat.where(cos_magnitude > 0, cos_magnitude, np_compat.nan),
                    "o-",
                    color=colors[history["n_modes"]],
                )
                axes[2 * body + 1, column].semilogy(
                    frequencies,
                    np_compat.where(sin_magnitude > 0, sin_magnitude, np_compat.nan),
                    "o-",
                    color=colors[history["n_modes"]],
                )
        axes[0, column].set_title(f"Sobolev parameter alpha={alpha:g}")
        axes[-1, column].set_xlabel("Fourier mode number")
    for body in range(n_bodies):
        axes[2 * body, 0].set_ylabel(f"Body {body + 1}: |cosine coefficient|")
        axes[2 * body + 1, 0].set_ylabel(f"Body {body + 1}: |sine coefficient|")
    fig.suptitle("Magnitude of optimized Fourier coefficients")
    fig.legend(handles=handles, loc="lower center", ncols=len(handles))
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    destination = path / "optimized_coefficients.svg"
    if not destination.exists():
        fig.savefig(destination)
    plt.close(fig)

    fig, axes = plt.subplots(
        1, count, figsize=(4 * count, 3.5), sharex=True, sharey=True, squeeze=False
    )
    for column, alpha in enumerate(alphas):
        ax = axes[0, column]
        for history, _ in results:
            if history["alpha_reg"] == alpha:
                ax.plot(history["val_hist"], color=colors[history["n_modes"]])
        ax.set_yscale(
            "log"
            if all(min(y) > 0 for line in ax.lines if (y := line.get_ydata()).size)
            else "symlog"
        )
        ax.set(xlabel="Iteration", title=f"Sobolev parameter alpha={alpha:g}")
    axes[0, 0].set_ylabel("Objective value")
    fig.suptitle("Optimization history")
    fig.legend(handles=handles, loc="lower center", ncols=len(handles))
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    destination = path / "optimization_history.svg"
    if not destination.exists():
        fig.savefig(destination)
    plt.close(fig)

    destination = path / "optimized_total_field.svg"
    if not destination.exists():
        fields = sorted(
            (
                (
                    history,
                    shape,
                    json.loads((file.parent / "optimized_near_field.json").read_text())["utot"][
                        "re"
                    ],
                )
                for file, (history, shape) in zip(files, results, strict=True)
            ),
            key=lambda item: (item[0]["alpha_reg"], item[0]["n_modes"]),
        )
        columns = len(modes)
        rows = (len(fields) + columns - 1) // columns
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(3.4 * columns, 2.5 * rows),
            sharex=True,
            sharey=True,
            squeeze=False,
            layout="constrained",
        )
        vmax = max(max(abs(field["vmin"]), abs(field["vmax"])) for _, _, field in fields)
        cmap = plt.get_cmap("seismic").with_extremes(bad="gray")
        for index, (history, shape, field) in enumerate(fields):
            row, column = divmod(index, columns)
            ax = axes[row, column]
            image = ax.imshow(
                np_compat.asarray(field["data"], dtype=np_compat.float64).T,
                extent=field["extent"],
                origin="lower",
                cmap=cmap,
                vmin=-vmax,
                vmax=vmax,
            )
            xs, ys = shape["x"], shape["y"]
            if xs and isinstance(xs[0], (int, float)):
                xs, ys = [xs], [ys]
            for x, y in zip(xs, ys, strict=True):
                ax.plot(x, y, color="black", linewidth=0.8)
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
                    markersize=8 if len(targets) == 1 else 4,
                )
            ax.set_title(f"alpha={history['alpha_reg']:g}, {history['n_modes']} modes")
            if column == 0:
                ax.set_ylabel("y-coordinate")
            if index + columns >= len(fields):
                ax.set_xlabel("x-coordinate")
        for ax in axes.flat[len(fields) :]:
            ax.set_visible(False)
        axes[0, 0].set(
            xlim=(
                min(field["extent"][0] for _, _, field in fields),
                max(field["extent"][1] for _, _, field in fields),
            ),
            ylim=(
                min(field["extent"][2] for _, _, field in fields),
                max(field["extent"][3] for _, _, field in fields),
            ),
        )
        fig.suptitle("Real part of the optimized total field")
        fig.colorbar(image, ax=axes.ravel().tolist(), label="Real part")
        fig.savefig(destination)
        plt.close(fig)
