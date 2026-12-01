from array_api.latest import Array
from array_api_compat import array_namespace
from array_api_shape_check import check_shapes
from attrs import frozen
from ie_circle import Shape


class RadiusShape(Shape):
    def r(self, t: Array, /) -> Array:
        raise NotImplementedError

    def dr(self, t: Array, /) -> Array:
        raise NotImplementedError

    def ddr(self, t: Array, /) -> Array:
        raise NotImplementedError

    def x(self, t: Array, /) -> Array:
        xp = array_namespace(t)
        r = self.r(t)
        return xp.stack([r * xp.cos(t)[..., None], r * xp.sin(t)[..., None]], axis=-1)

    def dx(self, t: Array, /) -> Array:
        xp = array_namespace(t)
        r, dr = self.r(t), self.dr(t)
        c, s = xp.cos(t)[..., None], xp.sin(t)[..., None]
        return xp.stack([dr * c - r * s, dr * s + r * c], axis=-1)

    def ddx(self, t: Array, /) -> Array:
        xp = array_namespace(t)
        r, dr, ddr = self.r(t), self.dr(t), self.ddr(t)
        c, s = xp.cos(t)[..., None], xp.sin(t)[..., None]
        return xp.stack([ddr * c - 2 * dr * s - r * c, ddr * s + 2 * dr * c - r * s], axis=-1)


@frozen
class ParameterShape(RadiusShape):
    sin_coefs: Array
    cos_coefs: Array
    center: Array

    def __attrs_post_init__(self) -> None:
        array_namespace(self.cos_coefs, self.sin_coefs, self.center)
        if min(self.cos_coefs.ndim, self.sin_coefs.ndim, self.center.ndim) < 2:
            raise ValueError("coefficients and centers must have a boundary dimension")
        check_shapes("...CM,...CN,...CD,D", self.cos_coefs, self.sin_coefs, self.center, (2,))
        if (
            self.center.shape[-1] != 2
            or self.cos_coefs.shape[-2] != self.center.shape[-2]
            or self.sin_coefs.shape[-2] != self.center.shape[-2]
        ):
            raise ValueError("coefficients and centers must have one row per boundary")
        if self.cos_coefs.shape[-1] != self.sin_coefs.shape[-1] + 1:
            raise ValueError("cosine coefficients must include the constant term")

    def x(self, t: Array, /) -> Array:
        return super().x(t) + self.center

    def r(self, t: Array, /) -> Array:
        xp = array_namespace(t, self.cos_coefs, self.sin_coefs)
        m_cos = xp.arange(self.cos_coefs.shape[-1], dtype=t.dtype, device=t.device)
        m_sin = xp.arange(1, self.sin_coefs.shape[-1] + 1, dtype=t.dtype, device=t.device)
        return xp.sum(self.cos_coefs * xp.cos(t[..., None, None] * m_cos), axis=-1) + xp.sum(
            self.sin_coefs * xp.sin(t[..., None, None] * m_sin), axis=-1
        )

    def dr(self, t: Array, /) -> Array:
        xp = array_namespace(t, self.cos_coefs, self.sin_coefs)
        m_cos = xp.arange(self.cos_coefs.shape[-1], dtype=t.dtype, device=t.device)
        m_sin = xp.arange(1, self.sin_coefs.shape[-1] + 1, dtype=t.dtype, device=t.device)
        return xp.sum(
            -self.cos_coefs * m_cos * xp.sin(t[..., None, None] * m_cos), axis=-1
        ) + xp.sum(self.sin_coefs * m_sin * xp.cos(t[..., None, None] * m_sin), axis=-1)

    def ddr(self, t: Array, /) -> Array:
        xp = array_namespace(t, self.cos_coefs, self.sin_coefs)
        m_cos = xp.arange(self.cos_coefs.shape[-1], dtype=t.dtype, device=t.device)
        m_sin = xp.arange(1, self.sin_coefs.shape[-1] + 1, dtype=t.dtype, device=t.device)
        return xp.sum(
            -self.cos_coefs * m_cos**2 * xp.cos(t[..., None, None] * m_cos), axis=-1
        ) + xp.sum(-self.sin_coefs * m_sin**2 * xp.sin(t[..., None, None] * m_sin), axis=-1)


@frozen
class FourierShape(Shape):
    """
    Closed boundary with Cartesian Fourier coefficients ``(..., body, mode, 2, 2)``.

    The last two axes are ``(cos, sin)`` and ``(x, y)``. Leading batch axes
    broadcast against the parameter array ``t``.
    """

    coefficients: Array

    def __attrs_post_init__(self) -> None:
        shape = self.coefficients.shape
        if len(shape) < 4 or min(shape[-4:-2]) < 1 or shape[-2:] != (2, 2):
            raise ValueError("coefficients must have shape (..., body, mode, 2, 2)")

    def _evaluate(self, t: Array, order: int, /) -> Array:
        xp = array_namespace(t, self.coefficients)
        modes = xp.arange(self.coefficients.shape[-3], dtype=t.dtype, device=t.device)
        phase = t[..., None, None] * modes + order * (xp.pi / 2)
        basis = xp.stack([xp.cos(phase), xp.sin(phase)], axis=-1) * modes[:, None] ** order
        return xp.sum(self.coefficients * basis[..., None], axis=(-3, -2))

    def x(self, t: Array, /) -> Array:
        return self._evaluate(t, 0)

    def dx(self, t: Array, /) -> Array:
        return self._evaluate(t, 1)

    def ddx(self, t: Array, /) -> Array:
        return self._evaluate(t, 2)


def normalized_area(coefficients: Array, /) -> tuple[Array, Array]:
    r"""
    Return the normalized signed area $A / \pi$ and its coefficient derivative.

    By Green's theorem, $A / \pi = \sum_{m=1}^{M} m \det[a_m, b_m]$ for
    Cartesian Fourier coefficients ``(..., mode, 2, 2)``, so a unit circle has
    normalized area 1.
    """
    xp = array_namespace(coefficients)
    a, b = coefficients[..., 0, :], coefficients[..., 1, :]
    modes = xp.arange(a.shape[-2], dtype=a.dtype, device=a.device)
    area = xp.sum((a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]) * modes, axis=-1)
    derivative = xp.stack(
        [
            xp.stack([b[..., 1], -b[..., 0]], axis=-1),
            xp.stack([-a[..., 1], a[..., 0]], axis=-1),
        ],
        axis=-2,
    )
    return area, derivative * modes[:, None, None]
