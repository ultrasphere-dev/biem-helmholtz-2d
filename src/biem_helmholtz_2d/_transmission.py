from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Real

from array_api.latest import Array
from array_api_compat import array_namespace
from array_api_shape_check import check_shapes
from ie_circle import (
    NystromInterpolant,
    QuadratureType,
    Shape,
    log_cot_power_quadrature,
    nystrom,
    trapezoidal_quadrature,
)
from ie_circle._bie import Kernels

from ._objective import FieldTerm
from ._pairs import off_diagonal_indices, off_diagonal_matrix
from ._potential import dlp_kernel_split, dlpa_kernel_split, slp_kernel_split, tdiff_kernel_split
from ._potential_far import kernel as far_kernel
from ._potential_far_derivative import kernel as far_derivative_kernel
from ._potential_inner import dlp_kernel, dlpa_kernel, slp_kernel, tlp_kernel
from ._potential_inner import kernel as near_kernel
from ._potential_inner_derivative import (
    dlp_shape_derivative_kernel,
    dlpa_shape_derivative_kernel,
    slp_shape_derivative_kernel,
    tlp_shape_derivative_kernel,
)
from ._potential_inner_derivative import kernel as near_derivative_kernel
from ._potential_shape_derivative import (
    dlp_shape_derivative_split,
    dlpa_shape_derivative_split,
    slp_shape_derivative_split,
    tdiff_shape_derivative_split,
)


def _transmission_kernels(*, shape: Shape, k0: Array, k1: Array, lam: Array) -> Kernels:
    xp = array_namespace(k0, k1, lam)
    k0, k1, lam = xp.broadcast_arrays(k0, k1, lam)
    batch_ndim = k0.ndim

    def block_kernel(t: Array, tau: Array, /, *, logarithmic: bool) -> Array:
        check_shapes("...,...", t, tau, names="t,tau")
        t_b = t[(...,) + (None,) * batch_ndim]
        tau_b = tau[(...,) + (None,) * batch_ndim]
        x_t, x_tau = shape.x(t_b), shape.x(tau_b)
        dx_t, dx_tau = shape.dx(t_b), shape.dx(tau_b)
        ddx_t, ddx_tau = shape.ddx(t_b), shape.ddx(tau_b)
        count = x_t.shape[-2]
        t_d, tau_d = t_b[..., None], tau_b[..., None]
        k0_b, k1_b, lam_b = k0[..., None], k1[..., None], lam[..., None]
        part = 0 if logarithmic else 1

        s0 = slp_kernel_split(t=t_d, tau=tau_d, k=k0_b, x_t=x_t, x_tau=x_tau, dx_tau=dx_tau)[part]
        s1 = slp_kernel_split(t=t_d, tau=tau_d, k=k1_b, x_t=x_t, x_tau=x_tau, dx_tau=dx_tau)[part]
        d0 = dlp_kernel_split(
            t=t_d, tau=tau_d, k=k0_b, x_t=x_t, x_tau=x_tau, dx_tau=dx_tau, ddx_tau=ddx_tau
        )[part]
        d1 = dlp_kernel_split(
            t=t_d, tau=tau_d, k=k1_b, x_t=x_t, x_tau=x_tau, dx_tau=dx_tau, ddx_tau=ddx_tau
        )[part]
        dp0 = dlpa_kernel_split(
            t=t_d, tau=tau_d, k=k0_b, x_t=x_t, x_tau=x_tau, dx_t=dx_t, dx_tau=dx_tau, ddx_t=ddx_t
        )[part]
        dp1 = dlpa_kernel_split(
            t=t_d, tau=tau_d, k=k1_b, x_t=x_t, x_tau=x_tau, dx_t=dx_t, dx_tau=dx_tau, ddx_t=ddx_t
        )[part]
        td = tdiff_kernel_split(
            t=t_d,
            tau=tau_d,
            k0=k0_b,
            k1=k1_b,
            x_t=x_t,
            x_tau=x_tau,
            dx_t=dx_t,
            dx_tau=dx_tau,
            ddx_t=ddx_t,
            ddx_tau=ddx_tau,
        )[part]

        eye = xp.eye(count, dtype=d0.dtype, device=k0.device)
        b00 = (d0 - d1 / lam_b)[..., :, None] * eye
        b01 = (s0 - s1 / lam_b)[..., :, None] * eye
        b10 = td[..., :, None] * eye
        b11 = (dp0 - dp1)[..., :, None] * eye

        if not logarithmic and count > 1:
            rows, cols = off_diagonal_indices(count, xp=xp, device=k0.device)
            p_x = xp.take(x_t, rows, axis=-2)
            p_dx = xp.take(dx_t, rows, axis=-2)
            s_x = xp.take(x_tau, cols, axis=-2)
            s_dx = xp.take(dx_tau, cols, axis=-2)
            b00 = b00 + off_diagonal_matrix(
                dlp_kernel(p_x, shape_x=s_x, shape_dx=s_dx, k=k0_b), count
            )
            b01 = b01 + off_diagonal_matrix(
                slp_kernel(p_x, shape_x=s_x, shape_dx=s_dx, k=k0_b), count
            )
            b10 = b10 + off_diagonal_matrix(
                tlp_kernel(p_x, point_dx=p_dx, shape_x=s_x, shape_dx=s_dx, k=k0_b), count
            )
            b11 = b11 + off_diagonal_matrix(
                dlpa_kernel(p_x, point_dx=p_dx, shape_x=s_x, shape_dx=s_dx, k=k0_b), count
            )

        top = xp.concat([b00, b01], axis=-1)
        bottom = xp.concat([b10, b11], axis=-1)
        return xp.concat([top, bottom], axis=-2)

    return {
        (QuadratureType.NO_SINGULARITY, 0): lambda t, tau: block_kernel(t, tau, logarithmic=False),
        (QuadratureType.LOG_COT_POWER, 0): lambda t, tau: block_kernel(t, tau, logarithmic=True),
    }


def _transmission_diagonal(t: Array, *, lam: Array, count: int) -> Array:
    xp = array_namespace(t, lam)
    ones = xp.ones(count, dtype=t.dtype, device=t.device)
    first = xp.broadcast_to((1 + 1 / lam) / 2, (*t.shape, *lam.shape))[..., None] * ones
    second = xp.broadcast_to(-xp.ones_like(lam), (*t.shape, *lam.shape))[..., None] * ones
    return xp.concat([first, second], axis=-1)


def scattering_transmission(
    *,
    k0: Array,
    k1: Array,
    lam: Array,
    shape: Shape,
    incident_field: Callable[[Array], Array],
    incident_gradient: Callable[[Array], Array],
    n: int,
) -> NystromInterpolant:
    r"""
    Solve the indirect Kress--Roach transmission BIE for disjoint penetrable bodies.

    Returns the coupled density $(\phi, \psi)$ of shape ``(..., *batch, 2 * C)``,
    where ``density[..., :C]`` is $\phi$ and ``density[..., C:]`` is $\psi$.
    """
    xp = array_namespace(k0, k1, lam)
    dtype = xp.result_type(xp.real(k0), xp.real(k1), xp.real(lam))
    device = k0.device
    k0, k1, lam = xp.broadcast_arrays(k0, k1, lam)
    batch_shape = k0.shape
    count = shape.x(xp.asarray(0, dtype=dtype, device=device)).shape[-2]
    if count == 0:
        raise ValueError("At least one boundary is required")

    def a(t: Array) -> Array:
        return _transmission_diagonal(t, lam=lam, count=count)

    def rhs(t: Array) -> Array:
        parameter = t[(...,) + (None,) * len(batch_shape)]
        x_val = shape.x(parameter)
        dx_val = shape.dx(parameter)
        points = xp.moveaxis(x_val, -2, 0)
        u_in = incident_field(points)
        grad_u_in = incident_gradient(points)
        n_star = xp.stack([dx_val[..., 1], -dx_val[..., 0]], axis=-1)
        n_unit = n_star / xp.linalg.vector_norm(dx_val, axis=-1, keepdims=True)
        dn_u_in = xp.sum(n_unit * xp.moveaxis(grad_u_in, 0, -2), axis=-1)
        top = xp.broadcast_to(-xp.moveaxis(u_in, 0, -1), (*t.shape, *batch_shape, count))
        bottom = xp.broadcast_to(-dn_u_in, (*t.shape, *batch_shape, count))
        return xp.concat([top, bottom], axis=-1)

    return nystrom(
        a,
        _transmission_kernels(shape=shape, k0=k0, k1=k1, lam=lam),
        rhs,
        n=n,
        xp=xp,
        device=device,
        dtype=dtype,
    )


def _eval_transmission_field(
    density: Callable[[Array], Array],
    points: Array,
    /,
    *,
    n: int,
    shape: Shape,
    k0: Array,
    kernel_fn: Callable[..., Array],
) -> Array:
    check_shapes("...D,D", points, (2,), names="points,coordinate_dimension")
    if points.shape[-1] != 2:
        raise ValueError("points must contain two coordinates")
    xp = array_namespace(points, k0)
    count = shape.x(xp.asarray(0, dtype=points.dtype, device=points.device)).shape[-2]
    t, w = trapezoidal_quadrature(
        n, xp=xp, device=points.device, dtype=xp.result_type(points, xp.real(k0))
    )
    values = density(t)
    if values.shape[0] != t.shape[0] or values.shape[-1] != 2 * count:
        raise ValueError("density must have shape (Q, ...batch, 2 * C)")
    density_batch_ndim = values.ndim - 2
    k0, _ = xp.broadcast_arrays(k0, values[0, ..., 0])
    batch_shape = k0.shape
    batch_ndim = len(batch_shape)
    values = values[(slice(None),) + (None,) * (batch_ndim - density_batch_ndim) + (...,)]
    values = xp.moveaxis(xp.broadcast_to(values, (t.shape[0], *batch_shape, 2 * count)), 0, -2)
    phi, psi = values[..., :count], values[..., count:]
    point_ndim = points.ndim - 1
    pts = points[(...,) + (None,) * (batch_ndim + 1) + (slice(None),)]
    t_b = t[(None,) * (point_ndim + batch_ndim) + (slice(None),)]
    expand = (None,) * point_ndim + (..., None)
    k0_b = k0[expand]
    one = xp.ones_like(k0_b)
    zero = xp.zeros_like(k0_b)
    x_t, dx_t = shape.x(t_b), shape.dx(t_b)
    k_dl = kernel_fn(
        pts[..., None, :],
        shape_x=x_t,
        shape_dx=dx_t,
        k=k0_b[..., None],
        alpha=one[..., None],
        eta=zero[..., None],
    )
    k_sl = kernel_fn(
        pts[..., None, :],
        shape_x=x_t,
        shape_dx=dx_t,
        k=k0_b[..., None],
        alpha=zero[..., None],
        eta=(1j * one)[..., None],
    )
    return xp.sum((k_dl * phi + k_sl * psi) * w[..., None], axis=(-2, -1))


def near_field_transmission(
    density: Callable[[Array], Array],
    x: Array,
    /,
    *,
    n: int,
    shape: Shape,
    k0: Array,
) -> Array:
    r"""Evaluate exterior scattered field $u_0 = \mathrm{DL}_{k_0}\phi + \mathrm{SL}_{k_0}\psi$."""
    return _eval_transmission_field(density, x, n=n, shape=shape, k0=k0, kernel_fn=near_kernel)


def interior_field_transmission(
    density: Callable[[Array], Array],
    x: Array,
    /,
    *,
    n: int,
    shape: Shape,
    k1: Array,
    lam: Array,
) -> Array:
    r"""
    Evaluate per-body interior total field $u_{1,a}$ inside each penetrable body.

    Returns an array of shape ``(..., *batch, C)``; entry ``[..., a]`` is valid
    for points inside body ``a``.
    """
    check_shapes("...D,D", x, (2,), names="x,coordinate_dimension")
    if x.shape[-1] != 2:
        raise ValueError("x must contain two coordinates")
    xp = array_namespace(x, k1, lam)
    count = shape.x(xp.asarray(0, dtype=x.dtype, device=x.device)).shape[-2]
    t, w = trapezoidal_quadrature(
        n, xp=xp, device=x.device, dtype=xp.result_type(x, xp.real(k1), xp.real(lam))
    )
    values = density(t)
    if values.shape[0] != t.shape[0] or values.shape[-1] != 2 * count:
        raise ValueError("density must have shape (Q, ...batch, 2 * C)")
    density_batch_ndim = values.ndim - 2
    k1, lam, _ = xp.broadcast_arrays(k1, lam, values[0, ..., 0])
    batch_shape = k1.shape
    batch_ndim = len(batch_shape)
    values = values[(slice(None),) + (None,) * (batch_ndim - density_batch_ndim) + (...,)]
    values = xp.moveaxis(xp.broadcast_to(values, (t.shape[0], *batch_shape, 2 * count)), 0, -2)
    phi, psi = values[..., :count], values[..., count:]
    point_ndim = x.ndim - 1
    pts = x[(...,) + (None,) * (batch_ndim + 1) + (slice(None),)]
    t_b = t[(None,) * (point_ndim + batch_ndim) + (slice(None),)]
    expand = (None,) * point_ndim + (..., None)
    k1_b = k1[expand]
    lam_b = lam[(None,) * point_ndim + (..., None)]
    x_t, dx_t = shape.x(t_b), shape.dx(t_b)
    k_dl = dlp_kernel(pts[..., None, :], shape_x=x_t, shape_dx=dx_t, k=k1_b[..., None])
    k_sl = slp_kernel(pts[..., None, :], shape_x=x_t, shape_dx=dx_t, k=k1_b[..., None])
    return xp.sum((k_dl * phi + k_sl * psi) * w[..., None], axis=-2) / lam_b


def far_field_transmission(
    density: Callable[[Array], Array],
    direction: Array,
    /,
    *,
    n: int,
    shape: Shape,
    k0: Array,
) -> Array:
    r"""Evaluate exterior far-field pattern $u_0^\infty$ of the transmission solution."""
    return _eval_transmission_field(
        density, direction, n=n, shape=shape, k0=k0, kernel_fn=far_kernel
    )


def solve_adjoint_transmission(
    *,
    k0: Array,
    k1: Array,
    lam: Array,
    shape: Shape,
    n: int,
    grad_density_j: Array,
) -> NystromInterpolant:
    r"""Solve the adjoint transmission system $A^*\chi = -\operatorname{grad}_{(\phi,\psi)} J$."""
    xp = array_namespace(k0, k1, lam, grad_density_j)
    dtype = xp.result_type(xp.real(k0), xp.real(k1), xp.real(lam))
    count = shape.x(xp.asarray(0, dtype=dtype, device=k0.device)).shape[-2]
    if grad_density_j.shape[0] != 2 * n - 1 or grad_density_j.shape[-1] != 2 * count:
        raise ValueError("grad_density_j must have shape (2*n-1, ...batch, 2*C)")
    k0, k1, lam, _ = xp.broadcast_arrays(k0, k1, lam, grad_density_j[0, ..., 0])
    batch_shape = k0.shape
    missing = k0.ndim - (grad_density_j.ndim - 2)
    grad_density_j = grad_density_j[(slice(None),) + (None,) * missing + (...,)]
    forward = _transmission_kernels(shape=shape, k0=k0, k1=k1, lam=lam)

    def k_log(t: Array, tau: Array) -> Array:
        return xp.conj(xp.matrix_transpose(forward[QuadratureType.LOG_COT_POWER, 0](tau, t)))

    def k_cont(t: Array, tau: Array) -> Array:
        return xp.conj(xp.matrix_transpose(forward[QuadratureType.NO_SINGULARITY, 0](tau, t)))

    def a(t: Array) -> Array:
        return xp.conj(_transmission_diagonal(t, lam=lam, count=count))

    def rhs(t: Array) -> Array:
        return -xp.broadcast_to(grad_density_j, (*t.shape, *batch_shape, 2 * count))

    return nystrom(
        a,
        {(QuadratureType.NO_SINGULARITY, 0): k_cont, (QuadratureType.LOG_COT_POWER, 0): k_log},
        rhs,
        n=n,
        xp=xp,
        device=k0.device,
        dtype=dtype,
    )


def objective_derivative_transmission(
    *,
    k0: Array,
    k1: Array,
    lam: Array,
    shape: Shape,
    n: int,
    density: NystromInterpolant,
    adjoint: NystromInterpolant,
    dr_j: Array,
    dr_g: Array,
    h_shape: Shape,
    eps: float = 0,
) -> Array:
    r"""Shape derivative $D_x J(x)[h]$ for the indirect transmission system."""
    xp = array_namespace(k0, k1, lam, dr_j, dr_g)
    dtype = xp.result_type(xp.real(k0), xp.real(k1), xp.real(lam))
    t, w = trapezoidal_quadrature(n, xp=xp, device=k0.device, dtype=dtype)
    n_nodes = 2 * n - 1
    count = shape.x(t[:1]).shape[-2]
    if count == 0 or h_shape.x(t[:1]).shape[-2] != count:
        raise ValueError("shape and h_shape must have the same nonzero length")
    sol_t, adj_t = density(t), adjoint(t)
    k0, k1, lam, _, _, _, dr_j = xp.broadcast_arrays(
        k0, k1, lam, sol_t[0, ..., 0], adj_t[0, ..., 0], dr_g[0, ..., 0], dr_j
    )
    batch_shape = k0.shape
    batch_ndim = len(batch_shape)

    def _bcast(arr: Array) -> Array:
        missing = batch_ndim - (arr.ndim - 2)
        return xp.broadcast_to(
            arr[(slice(None),) + (None,) * missing + (...,)], (n_nodes, *batch_shape, 2 * count)
        )

    sol_t, adj_t, dr_g = _bcast(sol_t), _bcast(adj_t), _bcast(dr_g)
    phi_t, psi_t = sol_t[..., :count], sol_t[..., count:]

    _, log_w = log_cot_power_quadrature(n, 0, xp=xp, device=k0.device, dtype=t.dtype)
    indices = (
        xp.arange(n_nodes, device=k0.device, dtype=xp.int64)[None, :]
        - xp.arange(n_nodes, device=k0.device, dtype=xp.int64)[:, None]
    ) % n_nodes
    log_w = log_w[indices][(...,) + (None,) * (batch_ndim + 1)]

    t_row = t[(slice(None), None) + (None,) * batch_ndim]
    tau = t[(None, slice(None)) + (None,) * batch_ndim]
    x_t, x_tau = shape.x(t_row), shape.x(tau)
    dx_t, dx_tau = shape.dx(t_row), shape.dx(tau)
    ddx_t, ddx_tau = shape.ddx(t_row), shape.ddx(tau)
    h_t, h_tau = h_shape.x(t_row), h_shape.x(tau)
    dh_t, dh_tau = h_shape.dx(t_row), h_shape.dx(tau)
    ddh_t, ddh_tau = h_shape.ddx(t_row), h_shape.ddx(tau)
    t_d, tau_d = t_row[..., None], tau[..., None]
    k0_b, k1_b, lam_b = k0[..., None], k1[..., None], lam[..., None]

    def _quad(split: tuple[Array, Array]) -> Array:
        return split[0] * log_w + split[1] * w[0]

    ds0 = _quad(
        slp_shape_derivative_split(
            t=t_d,
            tau=tau_d,
            k=k0_b,
            x_t=x_t,
            x_tau=x_tau,
            dx_tau=dx_tau,
            h_t=h_t,
            h_tau=h_tau,
            dh_tau=dh_tau,
            eps=eps,
        )
    )
    ds1 = _quad(
        slp_shape_derivative_split(
            t=t_d,
            tau=tau_d,
            k=k1_b,
            x_t=x_t,
            x_tau=x_tau,
            dx_tau=dx_tau,
            h_t=h_t,
            h_tau=h_tau,
            dh_tau=dh_tau,
            eps=eps,
        )
    )
    dd0 = _quad(
        dlp_shape_derivative_split(
            t=t_d,
            tau=tau_d,
            k=k0_b,
            x_t=x_t,
            x_tau=x_tau,
            dx_tau=dx_tau,
            ddx_tau=ddx_tau,
            h_t=h_t,
            h_tau=h_tau,
            dh_tau=dh_tau,
            ddh_tau=ddh_tau,
            eps=eps,
        )
    )
    dd1 = _quad(
        dlp_shape_derivative_split(
            t=t_d,
            tau=tau_d,
            k=k1_b,
            x_t=x_t,
            x_tau=x_tau,
            dx_tau=dx_tau,
            ddx_tau=ddx_tau,
            h_t=h_t,
            h_tau=h_tau,
            dh_tau=dh_tau,
            ddh_tau=ddh_tau,
            eps=eps,
        )
    )
    ddp0 = _quad(
        dlpa_shape_derivative_split(
            t=t_d,
            tau=tau_d,
            k=k0_b,
            x_t=x_t,
            x_tau=x_tau,
            dx_t=dx_t,
            dx_tau=dx_tau,
            ddx_t=ddx_t,
            h_t=h_t,
            h_tau=h_tau,
            dh_t=dh_t,
            dh_tau=dh_tau,
            ddh_t=ddh_t,
            eps=eps,
        )
    )
    ddp1 = _quad(
        dlpa_shape_derivative_split(
            t=t_d,
            tau=tau_d,
            k=k1_b,
            x_t=x_t,
            x_tau=x_tau,
            dx_t=dx_t,
            dx_tau=dx_tau,
            ddx_t=ddx_t,
            h_t=h_t,
            h_tau=h_tau,
            dh_t=dh_t,
            dh_tau=dh_tau,
            ddh_t=ddh_t,
            eps=eps,
        )
    )
    dtd = _quad(
        tdiff_shape_derivative_split(
            t=t_d,
            tau=tau_d,
            k0=k0_b,
            k1=k1_b,
            x_t=x_t,
            x_tau=x_tau,
            dx_t=dx_t,
            dx_tau=dx_tau,
            ddx_t=ddx_t,
            ddx_tau=ddx_tau,
            h_t=h_t,
            h_tau=h_tau,
            dh_t=dh_t,
            dh_tau=dh_tau,
            ddh_t=ddh_t,
            ddh_tau=ddh_tau,
            eps=eps,
        )
    )

    res0 = xp.sum(
        (dd0 - dd1 / lam_b) * phi_t[None, ...] + (ds0 - ds1 / lam_b) * psi_t[None, ...], axis=1
    )
    res1 = xp.sum(dtd * phi_t[None, ...] + (ddp0 - ddp1) * psi_t[None, ...], axis=1)

    if count > 1:
        rows, cols = off_diagonal_indices(count, xp=xp, device=k0.device)
        p_x, p_dx = xp.take(x_t, rows, axis=-2), xp.take(dx_t, rows, axis=-2)
        p_h, p_dh = xp.take(h_t, rows, axis=-2), xp.take(dh_t, rows, axis=-2)
        s_x, s_dx = xp.take(x_tau, cols, axis=-2), xp.take(dx_tau, cols, axis=-2)
        s_h, s_dh = xp.take(h_tau, cols, axis=-2), xp.take(dh_tau, cols, axis=-2)
        rel_h = s_h - p_h
        c00 = off_diagonal_matrix(
            dlp_shape_derivative_kernel(p_x, shape_x=s_x, shape_dx=s_dx, h=rel_h, dh=s_dh, k=k0_b)
            * w[0],
            count,
        )
        c01 = off_diagonal_matrix(
            slp_shape_derivative_kernel(p_x, shape_x=s_x, shape_dx=s_dx, h=rel_h, dh=s_dh, k=k0_b)
            * w[0],
            count,
        )
        c10 = off_diagonal_matrix(
            tlp_shape_derivative_kernel(
                p_x,
                point_dx=p_dx,
                point_h=p_h,
                point_dh=p_dh,
                shape_x=s_x,
                shape_dx=s_dx,
                h=s_h,
                dh=s_dh,
                k=k0_b,
            )
            * w[0],
            count,
        )
        c11 = off_diagonal_matrix(
            dlpa_shape_derivative_kernel(
                p_x,
                point_dx=p_dx,
                point_h=p_h,
                point_dh=p_dh,
                shape_x=s_x,
                shape_dx=s_dx,
                h=s_h,
                dh=s_dh,
                k=k0_b,
            )
            * w[0],
            count,
        )
        res0 = res0 + xp.sum(
            c00 * phi_t[None, ..., None, :] + c01 * psi_t[None, ..., None, :], axis=(1, -1)
        )
        res1 = res1 + xp.sum(
            c10 * phi_t[None, ..., None, :] + c11 * psi_t[None, ..., None, :], axis=(1, -1)
        )

    residual = xp.concat([res0, res1], axis=-1) - dr_g
    return dr_j + xp.real(xp.sum(adj_t * xp.conj(residual), axis=(0, -1)) * w[0])


def transmission_field_objective(
    density: NystromInterpolant,
    /,
    *,
    target: Array | None = None,
    weight_target: float = 1.0,
    far_angles: Array | Sequence[float] | None = None,
    shape: Shape,
    incident_field: Callable[[Array], Array] | None = None,
    k0: Array,
    n_quad: int,
    desired_total_field: complex = 0j,
) -> tuple[Array, list[FieldTerm]]:
    """Evaluate a sum of near- and far-field objectives for a transmission density."""
    angles = None if isinstance(far_angles, Sequence) else far_angles
    xp = array_namespace(target, k0, angles)
    if isinstance(far_angles, Sequence):
        if any(not isinstance(angle, Real) for angle in far_angles):
            raise ValueError("far_angles must contain real angles")
        angles = xp.asarray(far_angles, dtype=xp.real(k0).dtype, device=k0.device)
    value = None
    terms: list[FieldTerm] = []
    if target is not None:
        if not math.isfinite(weight_target):
            raise ValueError("weight_target must be finite")
        if incident_field is None:
            raise ValueError("incident_field is required with target points")
        scattered = near_field_transmission(density, target, shape=shape, k0=k0, n=n_quad)
        points = target[(slice(None),) + (None,) * (scattered.ndim - 1) + (slice(None),)]
        residual = scattered + incident_field(points) - desired_total_field
        value = weight_target * xp.sum(xp.abs(residual) ** 2, axis=0) / target.shape[0]
        terms.append((
            target,
            (2 * weight_target / target.shape[0]) * residual,
            near_kernel,
            near_derivative_kernel,
        ))
    if angles is not None:
        if xp.isdtype(angles.dtype, "integral"):
            angles = xp.astype(angles, xp.real(k0).dtype)
        directions = xp.stack([xp.cos(angles), xp.sin(angles)], axis=-1)
        field = far_field_transmission(density, directions, shape=shape, k0=k0, n=n_quad)
        far_value = xp.mean(xp.abs(field) ** 2, axis=0)
        value = far_value if value is None else value + far_value
        terms.append((directions, (2 / angles.shape[0]) * field, far_kernel, far_derivative_kernel))
    if value is None:
        raise ValueError("at least one of target or far_angles is required")
    return value, terms


def _transmission_field_adjoint(
    t: Array,
    observations: Array,
    field_gradient: Array,
    /,
    *,
    shape: Shape,
    k0: Array,
    kernel: Callable[..., Array],
    h_shape: Shape | None,
) -> Array:
    xp = array_namespace(t, observations, field_gradient, k0)
    shape_values = shape.x(t[0])
    h_values = shape_values if h_shape is None else h_shape.x(t[0])
    k0, _, _, _ = xp.broadcast_arrays(
        k0,
        field_gradient[0],
        xp.zeros(shape_values.shape[:-2], device=t.device, dtype=t.dtype),
        xp.zeros(h_values.shape[:-2], device=t.device, dtype=t.dtype),
    )
    parameter = t[(...,) + (None,) * k0.ndim]
    points = observations[(None,) * (k0.ndim + 1) + (slice(None), None, slice(None))]
    geometry: dict[str, Array] = {
        "shape_x": shape.x(parameter)[..., None, :, :],
        "shape_dx": shape.dx(parameter)[..., None, :, :],
    }
    if h_shape is not None:
        geometry.update({
            "h": h_shape.x(parameter)[..., None, :, :],
            "dh": h_shape.dx(parameter)[..., None, :, :],
        })
    one = xp.ones_like(k0)
    zero = xp.zeros_like(k0)
    v_dl = kernel(
        points,
        **geometry,
        k=k0[..., None, None],
        alpha=one[..., None, None],
        eta=zero[..., None, None],
    )
    v_sl = kernel(
        points,
        **geometry,
        k=k0[..., None, None],
        alpha=zero[..., None, None],
        eta=(1j * one)[..., None, None],
    )
    gradient = xp.moveaxis(field_gradient, 0, -1)
    g_phi = xp.sum(gradient[..., None] * xp.conj(v_dl), axis=-2)
    g_psi = xp.sum(gradient[..., None] * xp.conj(v_sl), axis=-2)
    return xp.concat([g_phi, g_psi], axis=-1)


def transmission_field_objective_derivative(
    density: NystromInterpolant,
    terms: Sequence[FieldTerm],
    /,
    *,
    shape: Shape,
    incident_gradient: Array,
    incident_hessian: Array,
    k0: Array,
    k1: Array,
    lam: Array,
    n_solve: int,
    n_quad: int,
) -> tuple[NystromInterpolant, Callable[[Shape], Array]]:
    """Solve one adjoint for a transmission field objective and return its shape derivative."""
    if not terms:
        raise ValueError("at least one field term is required")
    xp = array_namespace(
        incident_gradient, incident_hessian, k0, k1, lam, *(v for term in terms for v in term[:2])
    )
    dtype = xp.result_type(xp.real(k0), xp.real(k1), xp.real(lam))
    t_solve, _ = trapezoidal_quadrature(n_solve, xp=xp, device=k0.device, dtype=dtype)
    t_field, w = trapezoidal_quadrature(
        n_quad, xp=xp, device=k0.device, dtype=xp.result_type(dtype, *(term[0] for term in terms))
    )
    sol_field = density(t_field)
    batch, _, _, _, _ = xp.broadcast_arrays(
        k0, k1, lam, incident_gradient[0, ..., 0, 0], sol_field[0, ..., 0]
    )
    components = []
    for observations, field_gradient, kernel, derivative_kernel in terms:
        missing = max(0, batch.ndim - (field_gradient.ndim - 1))
        fg = field_gradient[(slice(None),) + (None,) * missing + (...,)]
        fg, _ = xp.broadcast_arrays(fg, batch[None, ...])
        components.append((observations, fg, kernel, derivative_kernel))
    grad_density_j = sum(
        _transmission_field_adjoint(
            t_solve, observations, gradient, shape=shape, k0=k0, kernel=kernel, h_shape=None
        )
        for observations, gradient, kernel, _ in components
    )
    adjoint = solve_adjoint_transmission(
        shape=shape, k0=k0, k1=k1, lam=lam, n=n_solve, grad_density_j=grad_density_j
    )

    dx_t = shape.dx(t_field[(...,) + (None,) * batch.ndim])
    jac2 = xp.sum(dx_t**2, axis=-1, keepdims=True)
    jac = xp.sqrt(jac2)
    n_star = xp.stack([dx_t[..., 1], -dx_t[..., 0]], axis=-1)
    n_unit = n_star / jac

    def derivative(h_shape: Shape, /) -> Array:
        direct = sum(
            _transmission_field_adjoint(
                t_field,
                observations,
                gradient,
                shape=shape,
                k0=k0,
                kernel=derivative_kernel,
                h_shape=h_shape,
            )
            for observations, gradient, _, derivative_kernel in components
        )
        sol = sol_field[(slice(None),) + (None,) * (direct.ndim - sol_field.ndim) + (...,)]
        dr_j = xp.real(xp.sum(direct * xp.conj(sol), axis=(0, -1)) * w[0])
        param = t_field[(...,) + (None,) * (direct.ndim - 2)]
        h_t = h_shape.x(param)
        dh_t = h_shape.dx(param)
        extra = h_t.ndim - incident_gradient.ndim
        grad = incident_gradient[(slice(None),) + (None,) * extra + (...,)]
        hess = incident_hessian[(slice(None),) + (None,) * extra + (...,)]
        dx_b = dx_t[(slice(None),) + (None,) * (h_t.ndim - dx_t.ndim) + (...,)]
        jac_b = jac[(slice(None),) + (None,) * (h_t.ndim - jac.ndim) + (...,)]
        jac2_b = jac2[(slice(None),) + (None,) * (h_t.ndim - jac2.ndim) + (...,)]
        n_b = n_unit[(slice(None),) + (None,) * (h_t.ndim - n_unit.ndim) + (...,)]
        nh_star = xp.stack([dh_t[..., 1], -dh_t[..., 0]], axis=-1)
        dn_h = nh_star / jac_b - (xp.sum(dx_b * dh_t, axis=-1, keepdims=True) / jac2_b) * n_b
        hess_h = xp.sum(hess * h_t[..., None, :], axis=-1)
        dr_g0 = -xp.sum(grad * h_t, axis=-1)
        dr_g1 = -xp.sum(dn_h * grad + n_b * hess_h, axis=-1)
        dr_g = xp.concat([dr_g0, dr_g1], axis=-1)
        return objective_derivative_transmission(
            k0=k0,
            k1=k1,
            lam=lam,
            shape=shape,
            n=n_quad,
            density=density,
            adjoint=adjoint,
            dr_j=dr_j,
            dr_g=dr_g,
            h_shape=h_shape,
        )

    return adjoint, derivative
