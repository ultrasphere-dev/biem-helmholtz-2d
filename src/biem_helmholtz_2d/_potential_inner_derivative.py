from __future__ import annotations

from typing import Literal

from array_api._2024_12 import Array
from array_api_compat import array_namespace

from ._potential_inner import dlp_kernel, tlp_kernel
from ._scipy_wrapper import scipy_hankel1


def slp_shape_derivative_kernel(
    point: Array,
    /,
    *,
    shape_x: Array,
    shape_dx: Array,
    h: Array,
    dh: Array,
    k: Array,
) -> Array:
    r"""
    Shape derivative of the single-layer potential kernel at an exterior point.

    For the kernel
    $\widetilde{\mathcal S}(x_0, \tau)
    = \frac{\mathrm i}{4} H_0^{(1)}(k r)\,|x'(\tau)|$
    with $r = |x_0 - x(\tau)|$, the shape derivative in direction $h$ is

    $$
    D_r[\widetilde{\mathcal S}][h]
    = \frac{\mathrm i}{4} \left[
        k\,H_1^{(1)}(k r)\,\frac{(x_0 - x(\tau)) \cdot h(\tau)}{r}\,|x'(\tau)|
        + H_0^{(1)}(k r)\,\frac{x'(\tau) \cdot h'(\tau)}{|x'(\tau)|}
    \right]
    $$

    Parameters
    ----------
    point : Array
        Exterior evaluation point $x_0$ of shape (..., 2).
    shape_x, shape_dx : Array
        Boundary positions and derivatives of shape (..., 2).
    h, dh : Array
        Perturbations and derivatives of shape (..., 2).
    k : Array
        Wave number of shape (...,).

    Returns
    -------
    Array
        Shape derivative kernel value of shape (...,).

    """
    xp = array_namespace(point, k, shape_x, shape_dx, h, dh)
    diff = point - shape_x
    r = xp.linalg.vector_norm(diff, axis=-1)
    h_tau, dh_tau, dx_tau = h, dh, shape_dx
    jac = xp.linalg.vector_norm(dx_tau, axis=-1)

    diff_dot_h = xp.sum(diff * h_tau, axis=-1)
    dx_dot_dh = xp.sum(dx_tau * dh_tau, axis=-1)

    h0 = scipy_hankel1(0, k * r)
    h1 = scipy_hankel1(1, k * r)

    return (1j / 4) * (k * h1 * diff_dot_h / r * jac + h0 * dx_dot_dh / jac)


def dlp_shape_derivative_kernel(
    point: Array,
    /,
    *,
    shape_x: Array,
    shape_dx: Array,
    h: Array,
    dh: Array,
    k: Array,
) -> Array:
    r"""
    Shape derivative of the double-layer potential kernel at an exterior point.

    For the kernel
    $\widetilde{\mathcal D}(x_0, \tau)
    = \frac{\mathrm i k}{4}\,\frac{H_1^{(1)}(k r)}{r}\,n^*(\tau) \cdot (x_0 - x(\tau))$
    with $r = |x_0 - x(\tau)|$ and $n^*(\tau) = (x'_2(\tau), -x'_1(\tau))$,
    the shape derivative in direction $h$ is

    $$
    D_r[\widetilde{\mathcal D}][h]
    = \frac{\mathrm i k}{4} \left[
        -\left(\frac{k\,H_0^{(1)}(k r)}{r}
        - \frac{2\,H_1^{(1)}(k r)}{r^2}\right)
        \frac{(x_0 - x(\tau)) \cdot h(\tau)}{r}\,n^*(\tau)
        \cdot (x_0 - x(\tau))
    \right.
    $$
    $$
    \left.
        + \frac{H_1^{(1)}(k r)}{r}\,\bigl(n^{*\prime}[h](\tau)
        \cdot (x_0 - x(\tau)) - n^*(\tau) \cdot h(\tau)\bigr)
    \right]
    $$

    where $n^{*\prime}[h](\tau) = (h'_2(\tau), -h'_1(\tau))$.

    Parameters
    ----------
    point : Array
        Exterior evaluation point $x_0$ of shape (..., 2).
    shape_x, shape_dx : Array
        Boundary positions and derivatives of shape (..., 2).
    h, dh : Array
        Perturbations and derivatives of shape (..., 2).
    k : Array
        Wave number of shape (...,).

    Returns
    -------
    Array
        Shape derivative kernel value of shape (...,).

    """
    xp = array_namespace(point, k, shape_x, shape_dx, h, dh)
    diff = point - shape_x
    r = xp.linalg.vector_norm(diff, axis=-1)
    h_tau, dh_tau, dx_tau = h, dh, shape_dx

    diff_dot_h = xp.sum(diff * h_tau, axis=-1)

    n_star = xp.stack([dx_tau[..., 1], -dx_tau[..., 0]], axis=-1)
    n_star_dot_diff = xp.sum(n_star * diff, axis=-1)
    n_star_dot_h = xp.sum(n_star * h_tau, axis=-1)

    n_star_prime = xp.stack([dh_tau[..., 1], -dh_tau[..., 0]], axis=-1)
    n_star_prime_dot_diff = xp.sum(n_star_prime * diff, axis=-1)

    h0 = scipy_hankel1(0, k * r)
    h1 = scipy_hankel1(1, k * r)

    # f1 = H_1(kr)/r, f1' = k H_0(kr)/r - 2 H_1(kr)/r^2
    f1 = h1 / r
    f1_prime = k * h0 / r - 2 * h1 / r**2

    return (1j * k / 4) * (
        -f1_prime * diff_dot_h / r * n_star_dot_diff + f1 * (n_star_prime_dot_diff - n_star_dot_h)
    )


def kernel(
    point: Array,
    /,
    *,
    shape_x: Array,
    shape_dx: Array,
    h: Array,
    dh: Array,
    k: Array,
    alpha: Array,
    eta: Array,
) -> Array:
    r"""Shape derivative of the near-field kernel in direction $h$."""
    return alpha * dlp_shape_derivative_kernel(
        point, shape_x=shape_x, shape_dx=shape_dx, h=h, dh=dh, k=k
    ) - 1j * eta * slp_shape_derivative_kernel(
        point, shape_x=shape_x, shape_dx=shape_dx, h=h, dh=dh, k=k
    )


def dlpa_shape_derivative_kernel(
    point: Array,
    /,
    *,
    point_dx: Array,
    point_h: Array,
    point_dh: Array,
    shape_x: Array,
    shape_dx: Array,
    h: Array,
    dh: Array,
    k: Array,
) -> Array:
    r"""Shape derivative of the off-diagonal normal derivative of the single-layer kernel."""
    xp = array_namespace(point, point_dx, point_h, point_dh, shape_x, shape_dx, h, dh, k)
    jac_x2 = xp.sum(point_dx**2, axis=-1)
    jac_y2 = xp.sum(shape_dx**2, axis=-1)
    ratio = xp.sqrt(jac_y2 / jac_x2)
    factor = xp.sum(shape_dx * dh, axis=-1) / jac_y2 - xp.sum(point_dx * point_dh, axis=-1) / jac_x2
    d_val = dlp_kernel(shape_x, shape_x=point, shape_dx=point_dx, k=k)
    d_der = dlp_shape_derivative_kernel(
        shape_x, shape_x=point, shape_dx=point_dx, h=point_h - h, dh=point_dh, k=k
    )
    return ratio * (d_der + factor * d_val)


def tlp_shape_derivative_kernel(
    point: Array,
    /,
    *,
    point_dx: Array,
    point_h: Array,
    point_dh: Array,
    shape_x: Array,
    shape_dx: Array,
    h: Array,
    dh: Array,
    k: Array,
) -> Array:
    r"""Shape derivative of the off-diagonal normal derivative of the double-layer kernel."""
    xp = array_namespace(point, point_dx, point_h, point_dh, shape_x, shape_dx, h, dh, k)
    diff = point - shape_x
    diff_h = point_h - h
    r = xp.linalg.vector_norm(diff, axis=-1)
    dr = xp.sum(diff * diff_h, axis=-1) / r
    jac_x2 = xp.sum(point_dx**2, axis=-1)
    jac_x = xp.sqrt(jac_x2)
    n_x = xp.stack([point_dx[..., 1], -point_dx[..., 0]], axis=-1)
    n_y = xp.stack([shape_dx[..., 1], -shape_dx[..., 0]], axis=-1)
    nh_x = xp.stack([point_dh[..., 1], -point_dh[..., 0]], axis=-1)
    nh_y = xp.stack([dh[..., 1], -dh[..., 0]], axis=-1)

    n_dot = xp.sum(n_x * n_y, axis=-1)
    n_dot_h = xp.sum(nh_x * n_y + n_x * nh_y, axis=-1)
    nx_diff = xp.sum(n_x * diff, axis=-1)
    ny_diff = xp.sum(n_y * diff, axis=-1)
    nx_diff_h = xp.sum(nh_x * diff + n_x * diff_h, axis=-1)
    ny_diff_h = xp.sum(nh_y * diff + n_y * diff_h, axis=-1)

    h1 = scipy_hankel1(1, k * r)
    h2 = scipy_hankel1(2, k * r)
    g1 = k * h1 / r
    g1_dr = -(k**2) * h2 / r
    g2 = k**2 * h2 / r**2
    g2_dr = k**3 * h1 / r**2 - 4 * k**2 * h2 / r**3

    base = tlp_kernel(point, point_dx=point_dx, shape_x=shape_x, shape_dx=shape_dx, k=k)
    jac_factor = -xp.sum(point_dx * point_dh, axis=-1) / jac_x2
    inner = (g1_dr * dr * n_dot + g1 * n_dot_h) - (
        g2_dr * dr * nx_diff * ny_diff + g2 * (nx_diff_h * ny_diff + nx_diff * ny_diff_h)
    )
    return jac_factor * base + (1j / (4 * jac_x)) * inner


def potential_shape_derivative(
    x: Array,
    func: Array,
    /,
    *,
    kind: Literal["single", "double"],
    shape_x: Array,
    shape_dx: Array,
    h: Array,
    dh: Array,
    k: Array,
) -> Array:
    r"""
    Shape derivative of a single- or double-layer potential at exterior points.

    Integrates the shape derivative of the selected kernel against $\phi$.

    Parameters
    ----------
    x : Array
        Exterior evaluation point $x_0$ of shape (*B, 2).
    func : Array
        Density values at equally spaced nodes over one $2\pi$ period of shape (..., Q).
    kind : {"single", "double"}
        Layer potential to differentiate.
    shape_x, shape_dx : Array
        Boundary positions and derivatives of shape (..., Q, 2).
    h, dh : Array
        Perturbations and derivatives of shape (..., Q, 2).
    k : Array
        Wave number of shape (...,).

    Returns
    -------
    Array
        Shape derivative of the layer potential of shape (...,).

    """
    xp = array_namespace(x, func, shape_x, shape_dx, h, dh, k)
    kernel = {"single": slp_shape_derivative_kernel, "double": dlp_shape_derivative_kernel}[kind]
    values = (
        kernel(x[..., None, :], shape_x=shape_x, shape_dx=shape_dx, h=h, dh=dh, k=k[..., None])
        * func
    )
    return xp.sum(values, axis=-1) * (2 * xp.pi / values.shape[-1])
