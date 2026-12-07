from __future__ import annotations

from array_api.latest import Array
from array_api_compat import array_namespace

from ._hankel import _EULER_MASCHERONI, hankel_h1_h2
from ._is_close import is_close


def A1(
    *,
    t: Array,
    tau: Array,
    x_t: Array,
    x_tau: Array,
    dx_tau: Array,
    ddx_tau: Array,
    eps: float = 0,
) -> Array:
    r"""
    Kernel factor $A_1(t, \tau)$ for the double-layer potential.

    $$
    A_1(t, \tau) := \frac{n^*(\tau) \cdot (x(t) - x(\tau))}{|x(t) - x(\tau)|^2}
    $$

    Parameters
    ----------
    t : Array
        Target nodes $t$ of shape (...,).
    tau : Array
        Source nodes $\tau$ of shape (...,).
    x_t, x_tau : Array
        Boundary positions $x(t)$ and $x(\tau)$ of shape (..., 2).
    dx_tau, ddx_tau : Array
        Boundary derivatives $x'(\tau)$ and $x''(\tau)$ of shape (..., 2).
    eps : float
        If ``abs(tau - t) <= eps``, replace $A_1(t, \tau)$ by the diagonal limit value.

    Returns
    -------
    Array
        Values of $A_1(t, \tau)$ of shape (...,).

    """
    if eps < 0:
        raise ValueError("eps must be non-negative")
    xp = array_namespace(t, tau, x_t, x_tau, dx_tau, ddx_tau)
    diff = x_t - x_tau
    normal = xp.stack([dx_tau[..., 1], -dx_tau[..., 0]], axis=-1)
    result = xp.sum(normal * diff, axis=-1) / xp.sum(diff**2, axis=-1)
    limit = (ddx_tau[..., 0] * dx_tau[..., 1] - ddx_tau[..., 1] * dx_tau[..., 0]) / (
        2 * xp.sum(dx_tau**2, axis=-1)
    )
    return xp.where(is_close(t, tau, eps), limit, result)


def slp_kernel_split(
    *,
    t: Array,
    tau: Array,
    k: Array,
    x_t: Array,
    x_tau: Array,
    dx_tau: Array,
    eps: float = 0,
) -> tuple[Array, Array]:
    r"""
    Split single-layer kernel into log-singular and analytic parts.

    Parameters
    ----------
    t : Array
        Target nodes $t$ of shape (...,).
    tau : Array
        Source nodes $\tau$ of shape (...,).
    k : Array
        Wave number $k$ of shape (...,).
    x_t, x_tau : Array
        Boundary positions $x(t)$ and $x(\tau)$ of shape (..., 2).
    dx_tau : Array
        Boundary derivative $x'(\tau)$ of shape (..., 2).
    eps : float
        If ``abs(t - tau) <= eps``, replace the singular value of $S(t, \tau)$.

    Returns
    -------
    Array
        Log-singular coefficient of $S(t, \tau)$ of shape (...,).
    Array
        Analytic remainder of $S(t, \tau)$ of shape (...,).

    """
    xp = array_namespace(t, tau, k, x_t, x_tau, dx_tau)
    jac = xp.linalg.vector_norm(dx_tau, axis=-1)
    argument = k * xp.linalg.vector_norm(x_t - x_tau, axis=-1)
    h1, h2 = hankel_h1_h2(tau, order=0, f=argument, fprime0=k * jac, eps=eps, t_singularity=t)
    return (1j / 4) * h1 * jac, (1j / 4) * h2 * jac


def dlp_kernel_split(
    *,
    t: Array,
    tau: Array,
    k: Array,
    x_t: Array,
    x_tau: Array,
    dx_tau: Array,
    ddx_tau: Array,
    eps: float = 0,
) -> tuple[Array, Array]:
    r"""
    Split double-layer kernel into log-singular and analytic parts.

    Parameters
    ----------
    t : Array
        Target nodes $t$ of shape (...,).
    tau : Array
        Source nodes $\tau$ of shape (...,).
    k : Array
        Wave number $k$ of shape (...,).
    x_t, x_tau : Array
        Boundary positions $x(t)$ and $x(\tau)$ of shape (..., 2).
    dx_tau, ddx_tau : Array
        Boundary derivatives $x'(\tau)$ and $x''(\tau)$ of shape (..., 2).
    eps : float
        If ``abs(t - tau) <= eps``, replace the singular value of $D(t, \tau)$.

    Returns
    -------
    Array
        Log-singular coefficient of $D(t, \tau)$ of shape (...,).
    Array
        Analytic remainder of $D(t, \tau)$ of shape (...,).

    """
    xp = array_namespace(t, tau, k, x_t, x_tau, dx_tau, ddx_tau)
    argument = k * xp.linalg.vector_norm(x_t - x_tau, axis=-1)
    h1, h2 = hankel_h1_h2(tau, order=1, f=argument, fprime0=None, eps=eps, t_singularity=t)
    a1 = A1(t=t, tau=tau, x_t=x_t, x_tau=x_tau, dx_tau=dx_tau, ddx_tau=ddx_tau, eps=eps)
    return (1j / 4) * h1 * a1, (1j / 4) * h2 * a1


def dlpa_kernel_split(
    *,
    t: Array,
    tau: Array,
    k: Array,
    x_t: Array,
    x_tau: Array,
    dx_t: Array,
    dx_tau: Array,
    ddx_t: Array,
    eps: float = 0,
) -> tuple[Array, Array]:
    r"""Split the adjoint double-layer kernel $D'_k(t, \tau)$."""
    xp = array_namespace(t, tau, k, x_t, x_tau, dx_t, dx_tau, ddx_t)
    d1, d2 = dlp_kernel_split(
        t=tau, tau=t, k=k, x_t=x_tau, x_tau=x_t, dx_tau=dx_t, ddx_tau=ddx_t, eps=eps
    )
    ratio = xp.linalg.vector_norm(dx_tau, axis=-1) / xp.linalg.vector_norm(dx_t, axis=-1)
    return ratio * d1, ratio * d2


def _f1_split(
    *,
    t: Array,
    tau: Array,
    k: Array,
    x_t: Array,
    x_tau: Array,
    dx_tau: Array,
    eps: float = 0,
) -> tuple[Array, Array]:
    r"""Split $F_1(z) := (\mathcal{H}_1^{(1)}(z) + 2i/\pi) / z^2$ at $z = k|x(t) - x(\tau)|$."""
    xp = array_namespace(t, tau, k, x_t, x_tau, dx_tau)
    jac = xp.linalg.vector_norm(dx_tau, axis=-1)
    argument = k * xp.linalg.vector_norm(x_t - x_tau, axis=-1)
    h1, h2 = hankel_h1_h2(tau, order=1, f=argument, fprime0=None, eps=eps, t_singularity=t)
    near = is_close(t, tau, eps)
    z2 = xp.where(near, 1, argument**2)
    fprime0 = k * jac
    phase_arg = fprime0 if xp.isdtype(fprime0.dtype, "complex floating") else xp.abs(fprime0)
    f1_log = xp.where(near, 1j / (2 * xp.pi), h1 / z2)
    f1_cont_lim = 0.5 + (1j / xp.pi) * (xp.log(phase_arg / 2) + _EULER_MASCHERONI - 0.5)
    f1_cont = xp.where(near, f1_cont_lim, (h2 + 2j / xp.pi) / z2)
    return f1_log, f1_cont


def tdiff_kernel_split(
    *,
    t: Array,
    tau: Array,
    k0: Array,
    k1: Array,
    x_t: Array,
    x_tau: Array,
    dx_t: Array,
    dx_tau: Array,
    ddx_t: Array,
    ddx_tau: Array,
    eps: float = 0,
) -> tuple[Array, Array]:
    r"""Split the weakly singular hypersingular difference $T_{k_0}(t, \tau) - T_{k_1}(t, \tau)$."""
    xp = array_namespace(t, tau, k0, k1, x_t, x_tau, dx_t, dx_tau, ddx_t, ddx_tau)
    jac_t = xp.linalg.vector_norm(dx_t, axis=-1)
    r = xp.linalg.vector_norm(x_t - x_tau, axis=-1)
    n_t = xp.stack([dx_t[..., 1], -dx_t[..., 0]], axis=-1)
    n_tau = xp.stack([dx_tau[..., 1], -dx_tau[..., 0]], axis=-1)
    n_dot = xp.sum(n_t * n_tau, axis=-1)
    a1_t_tau = A1(t=t, tau=tau, x_t=x_t, x_tau=x_tau, dx_tau=dx_tau, ddx_tau=ddx_tau, eps=eps)
    a1_tau_t = A1(t=tau, tau=t, x_t=x_tau, x_tau=x_t, dx_tau=dx_t, ddx_tau=ddx_t, eps=eps)
    a1_prod = a1_tau_t * a1_t_tau
    f1_0 = _f1_split(t=t, tau=tau, k=k0, x_t=x_t, x_tau=x_tau, dx_tau=dx_tau, eps=eps)
    f1_1 = _f1_split(t=t, tau=tau, k=k1, x_t=x_t, x_tau=x_tau, dx_tau=dx_tau, eps=eps)
    h2_0 = hankel_h1_h2(tau, order=2, f=k0 * r, fprime0=None, eps=eps, t_singularity=t)
    h2_1 = hankel_h1_h2(tau, order=2, f=k1 * r, fprime0=None, eps=eps, t_singularity=t)
    scale = 1j / (4 * jac_t)
    return (
        scale * ((k0**2 * f1_0[0] - k1**2 * f1_1[0]) * n_dot + (h2_0[0] - h2_1[0]) * a1_prod),
        scale * ((k0**2 * f1_0[1] - k1**2 * f1_1[1]) * n_dot + (h2_0[1] - h2_1[1]) * a1_prod),
    )
