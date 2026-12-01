"""Pure local shape parametrizations and linear maps to Cartesian Fourier coefficients."""

from enum import StrEnum
from operator import index
from typing import Any

from array_api.latest import Array, ArrayNamespace
from array_api_compat import array_namespace
from attrs import frozen


class ShapeFamily(StrEnum):
    r"""
    Supported Fourier boundary parameterizations.

    - ``STAR_SHAPED``: $x(t) = c + r(t)(\cos t, \sin t)$ with radius
      $r(t) = a_0 + \sum_{m=1}^{M} (a_m \cos mt + b_m \sin mt)$.
    - ``CENTERLINE_THICKNESS``: $x(t) = c + (L \cos t, f(t) + g(t)\sin t)$
      with centerline $f(t) = \sum_{m=1}^{M} f_m \cos mt$, half-thickness
      $g(t) = g_0 + \sum_{m=1}^{M} g_m \cos mt$, and $L = 1$ held fixed.
    - ``CARTESIAN_FOURIER``: $x(t) = c + \sum_{m=1}^{M} (a_m \cos mt + b_m \sin mt)$
      with $a_m, b_m \in \mathbb{R}^2$.

    """

    STAR_SHAPED = "star-shaped"
    CENTERLINE_THICKNESS = "centerline-thickness"
    CARTESIAN_FOURIER = "cartesian-fourier"


def parameter_layout(family: ShapeFamily, /) -> tuple[int, int]:
    """Return ``(n_base, stride)`` for the local parameter vector of ``family``."""
    if family == ShapeFamily.CARTESIAN_FOURIER:
        return 2, 4
    if family == ShapeFamily.STAR_SHAPED:
        return 3, 2
    return 4, 2


@frozen(kw_only=True)
class ShapeParametrization:
    """
    Linear map from local design coordinates to Cartesian Fourier coefficients.

    Attributes
    ----------
    family : ShapeFamily
        Boundary parameterization family.
    n_modes : int
        Number of harmonic modes $M$ in the local parameterization.
    unit_circle_parameters : Array
        Unit-circle local coordinates of shape ``(n_parameters,)``.
    coefficient_map : Array
        Linear map of shape ``(n_parameters, n_cartesian_modes, 2, 2)``.
    harmonic_indices : Array
        Integer harmonic index of each parameter with shape ``(n_parameters,)``.
    free_parameter_indices : Array
        Integer indices of optimizable parameters.
    area_is_linear_in_free_parameters : bool
        Whether signed area is already linear in the free parameters (so
        tangent projection preserves area without radial rescaling).
    needs_self_intersection_chord_check : bool
        Whether self-intersection must be checked via the divided chord bound.

    """

    family: ShapeFamily
    n_modes: int
    unit_circle_parameters: Array
    coefficient_map: Array
    harmonic_indices: Array
    free_parameter_indices: Array
    area_is_linear_in_free_parameters: bool
    needs_self_intersection_chord_check: bool

    @property
    def n_parameters(self) -> int:
        """Total number of local parameters per body."""
        return self.unit_circle_parameters.shape[0]

    @property
    def n_free_parameters(self) -> int:
        """Number of optimizable local parameters per body."""
        return self.free_parameter_indices.shape[0]

    def fourier_coefficients(self, parameters: Array, centers: Array, /) -> Array:
        """Map local ``parameters`` ``(body, n_parameters)`` and ``centers`` to Fourier blocks."""
        xp = array_namespace(parameters, centers, self.coefficient_map)
        directions = xp.reshape(self.coefficient_map, (self.n_parameters, -1))
        n_cartesian_modes = self.coefficient_map.shape[1]
        origin = xp.asarray(
            [1] + [0] * (n_cartesian_modes - 1), dtype=parameters.dtype, device=parameters.device
        )
        offset = (
            centers[:, None, None, :]
            * origin[:, None, None]
            * xp.asarray([[1], [0]], dtype=parameters.dtype, device=parameters.device)
        )
        return xp.reshape(parameters @ directions, offset.shape) + offset

    def local_parameter_gradient(self, fourier_gradient: Array, /) -> Array:
        """Pull a Cartesian Fourier gradient ``(..., mode, 2, 2)`` back to local parameters."""
        xp = array_namespace(fourier_gradient, self.coefficient_map)
        directions = xp.reshape(self.coefficient_map, (self.n_parameters, -1))
        flat = xp.reshape(fourier_gradient, (*fourier_gradient.shape[:-3], -1))
        return flat @ xp.matrix_transpose(directions)

    def extract_free_parameters(self, parameters: Array, /) -> Array:
        """Select optimizable parameter columns along the last axis of ``parameters``."""
        xp = array_namespace(parameters, self.free_parameter_indices)
        return xp.take(parameters, self.free_parameter_indices, axis=-1)

    def embed_free_step(self, free_step: Array, /) -> Array:
        """Embed a free-parameter step ``(body, n_free)`` into ``(body, n_parameters)``."""
        xp = array_namespace(free_step, self.free_parameter_indices)
        if self.n_free_parameters == self.n_parameters:
            return free_step
        mask = (
            xp.arange(self.n_parameters, device=free_step.device)[:, None]
            == self.free_parameter_indices
        )
        return free_step @ xp.astype(xp.matrix_transpose(mask), free_step.dtype)


def shape_parametrization(
    family: ShapeFamily | str, n_modes: int, /, *, xp: ArrayNamespace, dtype: Any, device: Any
) -> ShapeParametrization:
    r"""
    Construct the linear parametrization for ``family`` with ``n_modes`` harmonics.

    The first two local parameters are translations $(c_x, c_y)$. Following
    those:

    - ``STAR_SHAPED`` stores radius coefficients $a_0, a_1, b_1, \dots, a_M, b_M$.
    - ``CENTERLINE_THICKNESS`` stores $L, g_0, f_1, g_1, \dots, f_M, g_M$ with
      $L = 1$ held fixed.
    - ``CARTESIAN_FOURIER`` stores $(a_{m,x}, a_{m,y}, b_{m,x}, b_{m,y})$ per
      harmonic $m = 1, \dots, M$.

    Parameters
    ----------
    family : ShapeFamily or str
        Boundary parameterization family.
    n_modes : int
        Number of harmonic modes $M$. Must be nonnegative, and at least 1 for
        ``CARTESIAN_FOURIER``.
    xp : ArrayNamespace
        Array API namespace used to allocate the outputs.
    dtype : Any
        Real floating-point dtype for parameters and coefficient map.
    device : Any
        Target device for all returned arrays.

    Returns
    -------
    ShapeParametrization
        Frozen specification of the local coordinates, Cartesian map, and
        family properties.

    """
    family = ShapeFamily(family)
    n_modes = index(n_modes)
    cartesian = family == ShapeFamily.CARTESIAN_FOURIER
    star_shaped = family == ShapeFamily.STAR_SHAPED
    centerline = family == ShapeFamily.CENTERLINE_THICKNESS
    if n_modes < int(cartesian):
        raise ValueError("n_modes must be nonnegative, and at least 1 for Cartesian Fourier")

    n_base, stride = parameter_layout(family)
    size = n_base + stride * n_modes
    initial = xp.zeros(size, dtype=dtype, device=device)
    mapping = xp.zeros((size, n_modes + (1 if cartesian else 2), 2, 2), dtype=dtype, device=device)
    frequencies = xp.zeros(size, dtype=xp.int64, device=device)
    mapping[0, 0, 0, 0] = mapping[1, 0, 0, 1] = 1

    if cartesian:
        initial[2] = initial[5] = 1
        block = xp.reshape(xp.eye(4, dtype=dtype, device=device), (4, 2, 2))
    elif star_shaped:
        initial[2] = mapping[2, 1, 0, 0] = mapping[2, 1, 1, 1] = 1
    else:
        initial[2:4] = 1
        mapping[2, 1, 0, 0] = mapping[3, 1, 1, 1] = 1
        frequencies[2] = 1

    for mode in range(1, n_modes + 1):
        parameter = n_base + stride * (mode - 1)
        frequencies[parameter : parameter + stride] = mode
        if cartesian:
            mapping[parameter : parameter + stride, mode, :, :] = block
            continue
        if star_shaped:
            # Product-to-sum identities for r(t) * (cos t, sin t):
            # cos(mt) cos(t) = (cos((m-1)t) + cos((m+1)t)) / 2
            # sin(mt) cos(t) = (sin((m+1)t) + sin((m-1)t)) / 2
            # sin(mt) sin(t) = (cos((m-1)t) - cos((m+1)t)) / 2
            mapping[parameter, mode - 1, 0, 0] = mapping[parameter, mode + 1, 0, 0] = 0.5
            mapping[parameter + 1, mode + 1, 1, 0] = 0.5
            mapping[parameter + 1, mode - 1, 0, 1] = 0.5
            mapping[parameter + 1, mode + 1, 0, 1] = -0.5
            if mode > 1:
                mapping[parameter + 1, mode - 1, 1, 0] = 0.5
            thickness_parameter = parameter
        else:
            mapping[parameter, mode, 0, 1] = 1
            thickness_parameter = parameter + 1
        # cos(mt) sin(t) = (sin((m+1)t) - sin((m-1)t)) / 2
        mapping[thickness_parameter, mode + 1, 1, 1] = 0.5
        if mode > 1:
            mapping[thickness_parameter, mode - 1, 1, 1] = -0.5

    free_indices = xp.asarray(
        [i for i in range(size) if not (centerline and i == 2)], device=device
    )
    return ShapeParametrization(
        family=family,
        n_modes=n_modes,
        unit_circle_parameters=initial,
        coefficient_map=mapping,
        harmonic_indices=frequencies,
        free_parameter_indices=free_indices,
        area_is_linear_in_free_parameters=centerline,
        needs_self_intersection_chord_check=cartesian,
    )
