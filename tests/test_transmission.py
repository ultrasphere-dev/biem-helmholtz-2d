from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import array_api_compat.numpy as xp
from ie_circle import trapezoidal_quadrature
from scipy.special import h1vp, hankel1, jv, jvp

from biem_helmholtz_2d import (
    far_field_transmission,
    near_field_transmission,
    scattering_transmission,
    transmission_field_objective,
    transmission_field_objective_derivative,
)
from biem_helmholtz_2d._incident import plane_wave, plane_wave_grad, plane_wave_hessian
from biem_helmholtz_2d.optimization._example import (
    _clearance_barrier_and_grad,
    example_optimization,
    project_coefficients,
    project_star_coefficients,
)
from biem_helmholtz_2d.optimization._shape import ParameterShape


def test_circle_mie_series() -> None:
    """Near- and far-field transmission solutions match the exact Mie series on a circle."""
    radius, k0, k1, lam = 1.3, 2.1, 3.4, 0.7
    shape = ParameterShape(
        cos_coefs=xp.asarray([[radius]]),
        sin_coefs=xp.zeros((1, 0)),
        center=xp.asarray([[0.0, 0.0]]),
    )
    k0_a, k1_a, lam_a = xp.asarray(k0), xp.asarray(k1), xp.asarray(lam)
    direction = xp.asarray([1.0, 0.0])
    density = scattering_transmission(
        k0=k0_a,
        k1=k1_a,
        lam=lam_a,
        shape=shape,
        incident_field=plane_wave(k0_a, direction),
        incident_gradient=plane_wave_grad(k0_a, direction),
        n=24,
    )

    points = xp.asarray([[2.5, 0.7], [-1.8, 2.2], [0.0, -3.1]])
    u_num = near_field_transmission(density, points, n=24, shape=shape, k0=k0_a)
    r_pts = xp.hypot(points[:, 0], points[:, 1])
    th_pts = xp.atan2(points[:, 1], points[:, 0])
    u_mie = xp.zeros(points.shape[0], dtype=xp.complex128)
    for m in range(-25, 26):
        num = k0 * jvp(m, k0 * radius) * jv(m, k1 * radius) - lam * k1 * jv(m, k0 * radius) * jvp(
            m, k1 * radius
        )
        den = k0 * h1vp(m, k0 * radius) * jv(m, k1 * radius) - lam * k1 * hankel1(
            m, k0 * radius
        ) * jvp(m, k1 * radius)
        u_mie = u_mie + (1j**m) * (-num / den) * hankel1(m, k0 * r_pts) * xp.exp(1j * m * th_pts)
    assert float(xp.max(xp.abs(u_num - u_mie))) < 1e-12

    angles = xp.linspace(0, 2 * math.pi, 17, endpoint=False)
    dirs = xp.stack([xp.cos(angles), xp.sin(angles)], axis=-1)
    f_num = far_field_transmission(density, dirs, n=24, shape=shape, k0=k0_a)
    f_mie = xp.zeros(angles.shape[0], dtype=xp.complex128)
    pref = math.sqrt(2 / (math.pi * k0)) * xp.exp(xp.asarray(-1j * math.pi / 4))
    for m in range(-25, 26):
        num = k0 * jvp(m, k0 * radius) * jv(m, k1 * radius) - lam * k1 * jv(m, k0 * radius) * jvp(
            m, k1 * radius
        )
        den = k0 * h1vp(m, k0 * radius) * jv(m, k1 * radius) - lam * k1 * hankel1(
            m, k0 * radius
        ) * jvp(m, k1 * radius)
        f_mie = f_mie + pref * (-num / den) * xp.exp(1j * m * angles)
    assert float(xp.max(xp.abs(f_num - f_mie))) < 1e-12


def test_transmission_shape_derivative_finite_difference() -> None:
    """Multi-body transmission shape derivative matches central finite differences."""
    k0, k1, lam = xp.asarray(2.1), xp.asarray(3.4), xp.asarray(0.7)
    direction = xp.asarray([1.0, 0.0])
    u_in, g_in, h_in = (
        plane_wave(k0, direction),
        plane_wave_grad(k0, direction),
        plane_wave_hessian(k0, direction),
    )
    cos0 = xp.asarray([[1.0, 0.12, -0.05], [0.9, -0.08, 0.07]])
    sin0 = xp.asarray([[0.06, -0.04], [-0.05, 0.03]])
    ctr0 = xp.asarray([[-2.1, 0.3], [2.2, -0.4]])
    dcos = xp.asarray([[0.2, -0.3, 0.1], [-0.15, 0.25, -0.2]])
    dsin = xp.asarray([[-0.2, 0.15], [0.1, -0.25]])
    dctr = xp.asarray([[0.3, -0.2], [-0.25, 0.35]])
    target = xp.asarray([[0.0, 0.5], [0.2, -0.3]])
    far_angles = xp.asarray([-0.6, 0.4, 2.1])

    def evaluate(eps: float):  # type: ignore[no-untyped-def]
        shape = ParameterShape(
            cos_coefs=cos0 + eps * dcos, sin_coefs=sin0 + eps * dsin, center=ctr0 + eps * dctr
        )
        density = scattering_transmission(
            k0=k0, k1=k1, lam=lam, shape=shape, incident_field=u_in, incident_gradient=g_in, n=24
        )
        value, terms = transmission_field_objective(
            density,
            target=target,
            weight_target=1.3,
            far_angles=far_angles,
            shape=shape,
            incident_field=u_in,
            k0=k0,
            n_quad=24,
        )
        return shape, density, float(value), terms

    s0, sol0, _, terms0 = evaluate(0.0)
    t_q, _ = trapezoidal_quadrature(24, xp=xp, device="cpu", dtype=xp.float64)
    _, deriv = transmission_field_objective_derivative(
        sol0,
        terms0,
        shape=s0,
        incident_gradient=g_in(s0.x(t_q)),
        incident_hessian=h_in(s0.x(t_q)),
        k0=k0,
        k1=k1,
        lam=lam,
        n_solve=24,
        n_quad=24,
    )
    analytic = float(deriv(ParameterShape(cos_coefs=dcos, sin_coefs=dsin, center=dctr)))
    eps = 1e-6
    fd = (evaluate(eps)[2] - evaluate(-eps)[2]) / (2 * eps)
    assert abs(analytic - fd) / abs(fd) < 1e-7


def test_moving_star_transmission_optimization(tmp_path: Path) -> None:
    """Evolved star-shaped optimization decreases the transmission objective."""
    example_optimization(
        path=tmp_path,
        centers=xp.asarray([[-2.0, 0.0], [2.0, 0.0]]),
        target=xp.asarray([[0.0, 0.2]]),
        weight_target=1.0,
        far_angles=xp.asarray([-0.4, 0.0, 0.4]),
        k=1.5,
        alpha=1.0,
        eta=1.5,
        n=16,
        n_steps=3,
        n_modes=3,
        alpha_reg=0.1,
        move_centers=True,
        free_radius=True,
        k_interior=2.5,
        transmission_lambda=0.8,
    )
    history = json.loads((tmp_path / "optimization_history.json").read_text())
    assert history["val_hist"][-1] < history["val_hist"][0]
    assert history["move_centers"] is True
    assert history["free_radius"] is True
    assert math.isclose(history["transmission_lambda"], 0.8)
    assert (tmp_path / "optimized_shape.json").is_file()
    assert (tmp_path / "optimized_near_field.json").is_file()


def test_project_coefficients_bound() -> None:
    """Weighted projection respects per-body radial bounds."""
    coeffs = xp.asarray([[[2.0, 0.0], [0.0, 1.0]], [[0.3, 0.0], [0.0, 0.1]]])
    projected = project_coefficients(coeffs, bound=xp.asarray([0.5, 0.8]))
    sums = xp.sum(xp.linalg.vector_norm(projected, axis=-1), axis=-1)
    assert abs(float(sums[0]) - 0.5) < 1e-12
    assert abs(float(sums[1]) - 0.4) < 1e-12


def test_star_projection_and_clearance_barrier(xp: Any) -> None:
    """Convex diamond projection satisfies the VI and log barrier matches finite differences."""
    a0 = xp.asarray([0.1, 1.3], dtype=xp.float64)
    modes = xp.asarray([[[0.4, 0.1], [-0.2, 0.2]], [[0.3, -0.1], [0.2, 0.2]]], dtype=xp.float64)
    weights = xp.asarray([1.1, 2.5], dtype=xp.float64)
    r_max = xp.asarray([1.2, 1.2], dtype=xp.float64)
    a0_p, modes_p = project_star_coefficients(a0, modes, weights=weights, r_min=0.2, r_max=r_max)
    s_p = xp.sum(xp.linalg.vector_norm(modes_p, axis=-1), axis=-1)
    assert bool(xp.all(a0_p - s_p >= 0.2 - 1e-12))
    assert bool(xp.all(a0_p + s_p <= 1.2 + 1e-12))

    # Finite-difference check of _clearance_barrier_and_grad with active pair & target buffers
    centers = xp.asarray([[-0.85, 0.0], [0.85, 0.05]], dtype=xp.float64)
    a0_b = xp.asarray([[0.55], [0.52]], dtype=xp.float64)
    modes_b = xp.asarray(
        [[[0.08, -0.05], [0.03, 0.02]], [[-0.06, 0.04], [0.02, -0.03]]], dtype=xp.float64
    )
    target = xp.asarray([[0.0, 0.0], [0.0, 0.25]], dtype=xp.float64)
    val, gc, ga0, gm = _clearance_barrier_and_grad(
        centers, a0_b, modes_b, target, min_clearance=0.05, barrier_weight=0.02, barrier_buffer=0.5
    )
    assert val > 0
    dc = xp.asarray([[0.3, -0.2], [-0.1, 0.4]], dtype=xp.float64)
    da0 = xp.asarray([[0.2], [-0.15]], dtype=xp.float64)
    dm = xp.asarray([[[-0.1, 0.2], [0.15, -0.1]], [[0.2, -0.15], [-0.1, 0.25]]], dtype=xp.float64)
    eps = 1e-6
    v_plus = _clearance_barrier_and_grad(
        centers + eps * dc,
        a0_b + eps * da0,
        modes_b + eps * dm,
        target,
        min_clearance=0.05,
        barrier_weight=0.02,
        barrier_buffer=0.5,
    )[0]
    v_minus = _clearance_barrier_and_grad(
        centers - eps * dc,
        a0_b - eps * da0,
        modes_b - eps * dm,
        target,
        min_clearance=0.05,
        barrier_weight=0.02,
        barrier_buffer=0.5,
    )[0]
    fd = (v_plus - v_minus) / (2 * eps)
    ana = float(xp.sum(gc * dc) + xp.sum(ga0 * da0) + xp.sum(gm * dm))
    assert abs(ana - fd) / abs(fd) < 1e-7
