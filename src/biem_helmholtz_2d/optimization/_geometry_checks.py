"""Continuous geometric constraints and branch-and-bound certificates."""

from collections.abc import Iterator
from itertools import combinations
from math import ceil, isfinite, pi, sqrt
from operator import index
from typing import Literal

from array_api.latest import Array
from array_api_compat import array_namespace
from array_api_shape_check import check_shapes
from attrs import frozen

from ._parametrization import ShapeFamily, parameter_layout
from ._shape import FourierShape

FeatureKind = Literal["chord_norm", "design_disk", "target_clearance", "body_clearance"]


@frozen(kw_only=True)
class SubdivisionCertificateOptions:
    """
    Budgets and roundoff guards for continuous branch-and-bound certificates.

    Attributes
    ----------
    max_subdivision_boxes : int
        Maximum total interval/box evaluations per constraint check (at least 2).
    max_subdivision_depth : int
        Maximum bisection depth for 2D Lipschitz box checks (nonnegative).
    roundoff_guard_factor : float
        Nonnegative ULP safety multiplier for floating-point roundoff guards.

    """

    max_subdivision_boxes: int
    max_subdivision_depth: int
    roundoff_guard_factor: float

    def __attrs_post_init__(self) -> None:
        if index(self.max_subdivision_boxes) < 2:
            raise ValueError("max_subdivision_boxes must be at least 2")
        if index(self.max_subdivision_depth) < 0:
            raise ValueError("max_subdivision_depth must be nonnegative")
        if not isfinite(self.roundoff_guard_factor) or self.roundoff_guard_factor < 0:
            raise ValueError("roundoff_guard_factor must be finite and nonnegative")


@frozen(kw_only=True)
class LinearizedConstraint:
    """
    Linear inequality constraint ``margin + gradient . delta >= 0`` at a point.

    Attributes
    ----------
    margin : float
        Signed constraint value at the linearization point.
    gradient : Array
        Gradient of the signed constraint with respect to the coordinates.

    """

    margin: float
    gradient: Array


@frozen(kw_only=True)
class ScalarProfileViolation:
    """
    Witnessed violation (or unresolved box) of a 1D scalar profile bound.

    Attributes
    ----------
    body_index : int
        Index of the body whose scalar profile failed certification.
    margin : float
        Signed constraint value at the witness angle on the evaluated parameters.
    local_parameter_gradient : Array
        Gradient of the signed constraint with respect to ``parameters[body_index]``.

    """

    body_index: int
    margin: float
    local_parameter_gradient: Array

    def linearize_at(
        self, reference_parameters: Array, /, *, trial_parameters: Array
    ) -> LinearizedConstraint:
        """Evaluate this affine constraint and its full gradient at ``reference_parameters``."""
        xp = array_namespace(self.local_parameter_gradient, reference_parameters, trial_parameters)
        if reference_parameters.shape != trial_parameters.shape or trial_parameters.ndim != 2:
            raise ValueError(
                "reference_parameters and trial_parameters must share shape (body, parameter)"
            )
        if trial_parameters.shape[1] != self.local_parameter_gradient.shape[0]:
            raise ValueError("parameter dimension does not match violation gradient")
        if not 0 <= self.body_index < trial_parameters.shape[0]:
            raise ValueError("body_index out of range")
        mask = (
            xp.arange(trial_parameters.shape[0], device=trial_parameters.device) == self.body_index
        )
        zeros = xp.zeros(
            trial_parameters.shape,
            dtype=self.local_parameter_gradient.dtype,
            device=trial_parameters.device,
        )
        full_gradient = xp.where(mask[:, None], self.local_parameter_gradient[None, :], zeros)
        reference_margin = self.margin - float(
            xp.sum(full_gradient * (trial_parameters - reference_parameters))
        )
        return LinearizedConstraint(margin=reference_margin, gradient=full_gradient)


@frozen(kw_only=True)
class _TrigonometricWitness:
    margin: float
    cos_values: Array
    sin_values: Array


@frozen(kw_only=True)
class _GeometricFeature:
    kind: FeatureKind
    body_indices: tuple[int, ...]
    fixed_point: Array | None
    bound: float
    is_lower_bound: bool
    is_divided_chord: bool


@frozen(kw_only=True)
class BoundaryConstraintViolation:
    """
    Witnessed violation (or unresolved box) of a 2D boundary constraint.

    Attributes
    ----------
    kind : FeatureKind
        Constraint category (``chord_norm``, ``design_disk``, ``target_clearance``,
        or ``body_clearance``).
    body_indices : tuple[int, ...]
        Indices of the one or two bodies involved in the feature.
    fixed_point : Array or None
        External center or target point of shape ``(2,)`` when applicable.
    bound : float
        Constraint threshold on the feature norm.
    is_lower_bound : bool
        Whether the constraint requires ``norm >= bound`` (otherwise ``<= bound``).
    is_divided_chord : bool
        Whether the feature is the divided chord vector ``(x(u+v) - x(u-v)) / (2 sin v)``.
    witness_basis_weights : Array
        Evaluated trigonometric weights of shape ``(n_curves, n_modes, 2)`` at the
        worst sampled box center.
    candidate_margin : float
        Signed constraint value on the checked coefficients (nonpositive for a
        proven violation, positive for an unresolved box).

    """

    kind: FeatureKind
    body_indices: tuple[int, ...]
    fixed_point: Array | None
    bound: float
    is_lower_bound: bool
    is_divided_chord: bool
    witness_basis_weights: Array
    candidate_margin: float

    def linearize(self, coefficients: Array, /) -> LinearizedConstraint:
        """Evaluate this witness feature and its Fourier gradient at ``coefficients``."""
        xp = array_namespace(coefficients, self.witness_basis_weights, self.fixed_point)
        dev = coefficients.device
        if (
            coefficients.ndim != 4
            or coefficients.shape[2:] != (2, 2)
            or coefficients.shape[0] <= max(self.body_indices)
            or coefficients.shape[1] != self.witness_basis_weights.shape[1]
        ):
            raise ValueError("coefficients shape does not match violation witness")
        if coefficients.device != self.witness_basis_weights.device or (
            self.fixed_point is not None and self.fixed_point.device != dev
        ):
            raise ValueError("coefficients and violation arrays must share a device")
        if coefficients.dtype != xp.float64 or not bool(xp.all(xp.isfinite(coefficients))):
            raise ValueError("coefficients must contain finite float64 values")

        n_bodies = coefficients.shape[0]
        body_indices_array = xp.asarray(self.body_indices, dtype=xp.int64, device=dev)
        curves = xp.take(coefficients, body_indices_array, axis=0)
        offset = _feature_offset(
            curves, fixed_point=self.fixed_point, is_divided_chord=self.is_divided_chord
        )
        vector = offset + _contract_fourier_displacement(self.witness_basis_weights, curves)
        length = _euclidean_norm(vector)
        if not bool(xp.isfinite(length)):
            raise ValueError("geometry witness evaluation overflowed")
        # At zero distance the norm has no gradient; use a unit subgradient.
        unit = (
            vector / length
            if float(length) > 0
            else xp.asarray([1, 0], dtype=xp.float64, device=dev)
        )
        sign = 1 if self.is_lower_bound else -1
        blocks = sign * self.witness_basis_weights[..., None] * unit
        all_bodies = xp.arange(n_bodies, device=dev)
        mask = all_bodies[:, None] == body_indices_array
        gradient = xp.sum(
            xp.where(mask[..., None, None, None], blocks[None, ...], xp.zeros_like(blocks)),
            axis=1,
        )
        return LinearizedConstraint(margin=float(sign * (length - self.bound)), gradient=gradient)


def _euclidean_norm(vectors: Array, /) -> Array:
    """Compute the Euclidean norm along the last axis without intermediate overflow."""
    xp = array_namespace(vectors)
    scale = xp.max(xp.abs(vectors), axis=-1)
    divisor = xp.where(scale == 0, xp.ones_like(scale), scale)
    return scale * xp.sqrt(xp.sum((vectors / divisor[..., None]) ** 2, axis=-1))


def _minimum_trigonometric_margin(
    cos_coefficients: Array,
    sin_coefficients: Array,
    harmonic_indices: Array,
    /,
    *,
    constant_offset: float,
    roundoff_guard: float,
    max_subdivision_boxes: int,
) -> _TrigonometricWitness | None:
    r"""
    Certify a positive scalar Fourier series or return a near-minimum witness.

    Evaluates $f(t) = \text{offset} + \sum_{m=1}^{M} (a_m \cos mt + b_m \sin mt)$
    on $[0, 2\pi]$ using adaptive bisection from two half-period intervals
    centered at $0$ and $\pi$. On each interval of half-width $h$, Taylor's
    theorem bounds $f$ below using $f(t_c)$, $f'(t_c)$, the negative part of
    $f''(t_c)$, and $\|f'''\|_\infty \le \sum_m m^3 \sqrt{a_m^2 + b_m^2}$.
    """
    xp = array_namespace(cos_coefficients, sin_coefficients, harmonic_indices)
    cos_slope = harmonic_indices * sin_coefficients
    sin_slope = -harmonic_indices * cos_coefficients
    cos_curvature = harmonic_indices * sin_slope
    sin_curvature = -harmonic_indices * cos_slope
    third_bound = float(xp.sum(harmonic_indices * xp.hypot(cos_curvature, sin_curvature)))
    if not isfinite(third_bound):
        raise FloatingPointError("scalar Fourier derivative bound overflowed")

    centers = xp.asarray([0, pi], dtype=harmonic_indices.dtype, device=harmonic_indices.device)
    half_width = pi / 2
    witness: _TrigonometricWitness | None = None
    remaining = max_subdivision_boxes
    while remaining >= centers.shape[0]:
        remaining -= centers.shape[0]
        phase = centers[:, None] * harmonic_indices
        cos, sin = xp.cos(phase), xp.sin(phase)
        margins = constant_offset + (cos @ cos_coefficients + sin @ sin_coefficients)
        slope = cos @ cos_slope + sin @ sin_slope
        curvature = cos @ cos_curvature + sin @ sin_curvature
        # Drop the upward quadratic term and bound the cubic Taylor remainder.
        lower_bounds = margins - half_width * (
            xp.abs(slope)
            + half_width
            * (
                xp.maximum(-curvature, xp.zeros_like(curvature)) / 2
                + half_width * (third_bound / 6)
            )
        )
        if not bool(xp.all(xp.isfinite(lower_bounds))):
            raise FloatingPointError("scalar Fourier bound overflowed")
        best_index = int(xp.argmin(margins))
        margin = float(margins[best_index])
        if margin <= roundoff_guard and (witness is None or margin < witness.margin):
            witness = _TrigonometricWitness(
                margin=margin,
                cos_values=cos[best_index, :],
                sin_values=sin[best_index, :],
            )

        keep = (
            lower_bounds <= roundoff_guard
            if witness is None
            else lower_bounds < witness.margin - roundoff_guard
        )
        if not bool(xp.any(keep)):
            return witness
        half_width *= 0.5
        active = centers[keep]
        centers = xp.concat((active - half_width, active + half_width))
    raise FloatingPointError("could not resolve scalar Fourier bound within the numerical margin")


def find_scalar_profile_violations(
    family: ShapeFamily | str,
    parameters: Array,
    /,
    *,
    lower_bound: float,
    upper_bound: float | None,
    options: SubdivisionCertificateOptions,
) -> list[ScalarProfileViolation]:
    r"""
    Find all scalar profile bound violations across bodies.

    For ``STAR_SHAPED``, checks $r(t) \in [\text{lower\_bound}, \text{upper\_bound}]$
    for all $t \in [0, 2\pi]$. For ``CENTERLINE_THICKNESS``, checks the half-thickness
    $g(t) \ge \text{lower\_bound}$ and ignores ``upper_bound``. ``CARTESIAN_FOURIER``
    has no scalar bounds and returns an empty list.

    Parameters
    ----------
    family : ShapeFamily or str
        Boundary parameterization family.
    parameters : Array
        Local coordinates of shape ``(body, parameter)`` or ``(parameter,)``.
    lower_bound : float
        Finite nonnegative lower bound on the scalar profile.
    upper_bound : float or None
        Finite upper bound ``>= lower_bound`` for ``STAR_SHAPED``; ignored otherwise.
    options : SubdivisionCertificateOptions
        Box budget and roundoff guard multiplier.

    Returns
    -------
    list[ScalarProfileViolation]
        All scalar profile violations detected across bodies.

    """
    family = ShapeFamily(family)
    xp = array_namespace(parameters)
    cartesian = family == ShapeFamily.CARTESIAN_FOURIER
    star_shaped = family == ShapeFamily.STAR_SHAPED
    start, stride = parameter_layout(family)
    if parameters.ndim == 1:
        parameters = parameters[None, :]
    check_shapes("BP", parameters, names="parameters")
    n_parameters = parameters.shape[1]
    if n_parameters < (start + stride if cartesian else start) or (n_parameters - start) % stride:
        raise ValueError("invalid local coordinate shape")
    if not xp.isdtype(parameters.dtype, "real floating") or not bool(
        xp.all(xp.isfinite(parameters))
    ):
        raise ValueError("local coordinates must contain finite real floating-point values")
    if cartesian:
        return []
    if not isfinite(lower_bound) or lower_bound < 0:
        raise ValueError("lower_bound must be finite and nonnegative")
    bounds = [(1, lower_bound)]
    if star_shaped:
        if upper_bound is None or not isfinite(upper_bound) or upper_bound < lower_bound:
            raise ValueError("star-shaped needs a finite upper_bound no smaller than lower_bound")
        bounds.append((-1, upper_bound))

    n_modes = (n_parameters - start) // stride
    harmonic_indices = xp.arange(1, n_modes + 1, dtype=parameters.dtype, device=parameters.device)
    relative_margin = (
        options.roundoff_guard_factor * xp.finfo(parameters.dtype).eps * (n_modes + 1) ** 2
    )
    violations: list[ScalarProfileViolation] = []
    for body in range(parameters.shape[0]):
        row = parameters[body, :]
        constant = float(row[start - 1])
        if not n_modes:
            cos_coeffs = sin_coeffs = harmonic_indices
        elif star_shaped:
            cos_coeffs, sin_coeffs = row[3::2], row[4::2]
        else:
            cos_coeffs, sin_coeffs = row[5::2], xp.zeros_like(harmonic_indices)
        scale = abs(constant) + float(xp.sum(xp.hypot(cos_coeffs, sin_coeffs)))
        for sign, limit in bounds:
            offset = sign * (constant - limit)
            guard = relative_margin * max(scale, abs(limit))
            if not isfinite(guard) or not isfinite(offset):
                raise FloatingPointError("scalar Fourier bounds overflowed")
            witness = _minimum_trigonometric_margin(
                sign * cos_coeffs,
                sign * sin_coeffs,
                harmonic_indices,
                constant_offset=offset,
                roundoff_guard=guard,
                max_subdivision_boxes=options.max_subdivision_boxes,
            )
            if witness is None:
                continue
            gradient = xp.zeros_like(row)
            gradient[start - 1] = sign
            if n_modes:
                if star_shaped:
                    gradient[3::2] = sign * witness.cos_values
                    gradient[4::2] = sign * witness.sin_values
                else:
                    gradient[5::2] = sign * witness.cos_values
            violations.append(
                ScalarProfileViolation(
                    body_index=body,
                    margin=witness.margin,
                    local_parameter_gradient=gradient,
                )
            )
    return violations


def _curve_basis_weights(sample_points: Array, harmonic_indices: Array, /) -> Array:
    """Evaluate Fourier basis weights for single-curve or curve-difference point queries."""
    xp = array_namespace(sample_points, harmonic_indices)
    phase = sample_points[..., None] * harmonic_indices
    weights = xp.stack((xp.cos(phase), xp.sin(phase)), axis=-1)
    if sample_points.shape[1] == 2:
        return xp.concat((weights[:, :1, ...], -weights[:, 1:, ...]), axis=1)
    return weights


def _divided_chord_basis_weights(sample_points: Array, harmonic_indices: Array, /) -> Array:
    r"""
    Evaluate Fourier basis weights for divided chord vectors.

    For midpoint $u = (t_1 + t_2) / 2$ and half-separation $v = (t_1 - t_2) / 2$,
    the divided chord vector is

    .. math::
        \frac{x(u + v) - x(u - v)}{2 \sin v}
        = \sum_{m=1}^{M} \frac{\sin(mv)}{\sin v}(-a_m \sin mu + b_m \cos mu),

    where $\sin(mv)/\sin v = U_{m-1}(\cos v)$ is computed via the Chebyshev
    recurrence so the diagonal $v = 0$ (tangent vector $x'(u)$) is exact.
    """
    xp = array_namespace(sample_points, harmonic_indices)
    phase_u = sample_points[:, :1, None] * harmonic_indices
    cos_v = xp.cos(sample_points[:, 1])
    previous, current = xp.zeros_like(cos_v), xp.ones_like(cos_v)
    ratios = [previous]
    for _ in range(1, harmonic_indices.shape[0]):
        ratios.append(current)
        previous, current = current, 2 * cos_v * current - previous
    return xp.stack(ratios, axis=-1)[:, None, :, None] * xp.stack(
        (-xp.sin(phase_u), xp.cos(phase_u)), axis=-1
    )


def _feature_offset(
    curves: Array, /, *, fixed_point: Array | None, is_divided_chord: bool
) -> Array:
    """Return the mode-zero constant offset vector for a geometric feature."""
    xp = array_namespace(curves, fixed_point)
    center = curves[0, 0, 0, :]
    if is_divided_chord:
        return xp.zeros_like(center)
    other = curves[1, 0, 0, :] if fixed_point is None else fixed_point
    return center - other


def _contract_fourier_displacement(basis_weights: Array, curves: Array, /) -> Array:
    """Contract basis weights with nonzero Fourier modes of ``curves``."""
    xp = array_namespace(basis_weights, curves)
    return xp.reshape(basis_weights[..., :, 1:, :], (*basis_weights.shape[:-3], -1)) @ xp.reshape(
        curves[:, 1:, :, :], (-1, 2)
    )


def _enumerate_geometric_features(
    centers: Array,
    target_points: Array,
    /,
    *,
    design_radius: float,
    clearance: float,
    minimum_chord_ratio: float | None,
) -> Iterator[_GeometricFeature]:
    """Yield geometric constraints in deterministic checking order."""
    n_bodies = centers.shape[0]
    for a in range(n_bodies):
        if minimum_chord_ratio is not None:
            yield _GeometricFeature(
                kind="chord_norm",
                body_indices=(a,),
                fixed_point=None,
                bound=minimum_chord_ratio,
                is_lower_bound=True,
                is_divided_chord=True,
            )
        yield _GeometricFeature(
            kind="design_disk",
            body_indices=(a,),
            fixed_point=centers[a, :],
            bound=design_radius,
            is_lower_bound=False,
            is_divided_chord=False,
        )
        for p in range(target_points.shape[0]):
            yield _GeometricFeature(
                kind="target_clearance",
                body_indices=(a,),
                fixed_point=target_points[p, :],
                bound=clearance,
                is_lower_bound=True,
                is_divided_chord=False,
            )
    for a, b in combinations(range(n_bodies), 2):
        yield _GeometricFeature(
            kind="body_clearance",
            body_indices=(a, b),
            fixed_point=None,
            bound=clearance,
            is_lower_bound=True,
            is_divided_chord=False,
        )


def _search_feature_minimum(
    curves: Array,
    mode_norms: Array,
    harmonic_indices: Array,
    feature: _GeometricFeature,
    /,
    *,
    options: SubdivisionCertificateOptions,
) -> BoundaryConstraintViolation | None:
    """Certify a single geometric feature via adaptive Lipschitz box subdivision."""
    xp = array_namespace(curves, mode_norms, harmonic_indices, feature.fixed_point)
    dev = curves.device
    offset = _feature_offset(
        curves, fixed_point=feature.fixed_point, is_divided_chord=feature.is_divided_chord
    )
    if feature.is_divided_chord:
        # Symmetry (u, v) -> (u + pi, pi - v) reduces chords to [0, 2*pi] x [0, pi/2].
        # The Chebyshev ratio U_{m-1}(cos v) and its v-derivative are bounded by
        # m and floor(m**2 / 2), respectively.
        lipschitz = xp.concat((
            mode_norms @ harmonic_indices**2,
            mode_norms @ xp.floor(harmonic_indices**2 / 2),
        ))
        half = xp.asarray([pi, pi / 4], dtype=xp.float64, device=dev)
        scale = (mode_norms @ harmonic_indices)[0]
    else:
        lipschitz = mode_norms @ harmonic_indices
        half = xp.full((curves.shape[0],), pi, dtype=xp.float64, device=dev)
        scale = xp.sum(mode_norms) + _euclidean_norm(offset)

    sign = 1 if feature.is_lower_bound else -1
    points = half[None, :]
    axes = xp.arange(half.shape[0], device=dev)
    # Allow for float64 evaluation error, including error in the chord recurrence.
    guard = (
        options.roundoff_guard_factor
        * xp.finfo(xp.float64).eps
        * harmonic_indices.shape[0] ** 3
        * (scale + feature.bound)
    )
    remaining = options.max_subdivision_boxes
    for depth in range(options.max_subdivision_depth + 1):
        weights = (
            _divided_chord_basis_weights(points, harmonic_indices)
            if feature.is_divided_chord
            else _curve_basis_weights(points, harmonic_indices)
        )
        vectors = offset + _contract_fourier_displacement(weights, curves)
        margins = sign * (_euclidean_norm(vectors) - feature.bound)
        error = lipschitz * half
        total_error = xp.sum(error)
        if not (bool(xp.all(xp.isfinite(margins))) and bool(xp.isfinite(guard + total_error))):
            raise ValueError("geometry bounds overflowed")
        worst_index = int(xp.argmin(margins))
        if float(margins[worst_index]) <= 0:
            break
        keep = xp.nonzero(margins <= total_error + guard)[0]
        count = keep.shape[0]
        if not count:
            return None
        remaining -= points.shape[0]
        if (
            2 * count > remaining
            or depth == options.max_subdivision_depth
            or not bool(xp.any(error != 0))
        ):
            break
        # Every box at this depth has the same half-widths; bisect the widest error axis.
        split_axis = axes == xp.argmax(error)
        half = xp.where(split_axis, half * 0.5, half)
        points = xp.take(points, keep, axis=0)
        shift = xp.where(split_axis, half, xp.zeros_like(half))
        points = xp.concat((points - shift, points + shift))

    return BoundaryConstraintViolation(
        kind=feature.kind,
        body_indices=feature.body_indices,
        fixed_point=feature.fixed_point,
        bound=feature.bound,
        is_lower_bound=feature.is_lower_bound,
        is_divided_chord=feature.is_divided_chord,
        witness_basis_weights=weights[worst_index, ...],
        candidate_margin=float(margins[worst_index]),
    )


def find_boundary_constraint_violation(
    coefficients: Array,
    /,
    *,
    centers: Array,
    design_radius: float,
    target_points: Array,
    clearance: float,
    minimum_chord_ratio: float | None,
    options: SubdivisionCertificateOptions,
) -> BoundaryConstraintViolation | None:
    """
    Find the first violated or unresolved continuous 2D boundary constraint.

    Checks up to four constraint families in order:

    1. Divided chord norm ``>= minimum_chord_ratio`` for each body (skipped when
       ``minimum_chord_ratio`` is ``None``).
    2. Containment of each body inside its design disk of radius
       ``design_radius`` centered at ``centers[a]``.
    3. Distance ``>= clearance`` from each body to every point in ``target_points``.
    4. Pairwise distance ``>= clearance`` between every pair of distinct bodies.

    Parameters
    ----------
    coefficients : Array
        Cartesian Fourier coefficients of shape ``(body, mode, 2, 2)`` in
        float64, with the center in the mode-zero cosine slot.
    centers : Array
        Design disk centers of shape ``(body, 2)`` in float64.
    design_radius : float
        Positive design disk radius.
    target_points : Array
        Exterior target points of shape ``(point, 2)`` in float64.
    clearance : float
        Nonnegative minimum clearance between bodies and to target points.
    minimum_chord_ratio : float or None
        Positive lower bound on the divided chord norm, or ``None`` to skip
        the chord check for independently certified boundaries.
    options : SubdivisionCertificateOptions
        Box budget, bisection depth, and roundoff guard multiplier.

    Returns
    -------
    BoundaryConstraintViolation or None
        ``None`` if all constraints pass with the float64 safety allowance;
        otherwise the first violated or unresolved constraint witness.

    """
    if (
        coefficients.ndim != 4
        or min(coefficients.shape[:2]) < 1
        or coefficients.shape[2:] != (2, 2)
        or centers.shape != (coefficients.shape[0], 2)
        or target_points.ndim != 2
        or target_points.shape[1] != 2
    ):
        raise ValueError("invalid geometry array shapes")

    xp = array_namespace(coefficients, centers, target_points)
    dev = coefficients.device
    for values in (coefficients, centers, target_points):
        if values.device != dev:
            raise ValueError("geometry arrays must share a device")
        if values.dtype != xp.float64 or not bool(xp.all(xp.isfinite(values))):
            raise ValueError("geometry arrays must contain finite float64 values")
    if (
        not isfinite(design_radius)
        or design_radius <= 0
        or not isfinite(clearance)
        or clearance < 0
        or (
            minimum_chord_ratio is not None
            and (not isfinite(minimum_chord_ratio) or minimum_chord_ratio <= 0)
        )
    ):
        raise ValueError("invalid design_radius, clearance or minimum_chord_ratio")

    n_bodies, n_modes = coefficients.shape[:2]
    harmonic_indices = xp.arange(n_modes, dtype=xp.float64, device=dev)
    # The Frobenius norm bounds the spectral norm of each 2x2 Fourier block.
    mode_norms = xp.concat(
        (
            xp.zeros((n_bodies, 1), dtype=xp.float64, device=dev),
            _euclidean_norm(xp.reshape(coefficients[:, 1:, :, :], (n_bodies, n_modes - 1, 4))),
        ),
        axis=1,
    )

    for feature in _enumerate_geometric_features(
        centers,
        target_points,
        design_radius=design_radius,
        clearance=clearance,
        minimum_chord_ratio=minimum_chord_ratio,
    ):
        indices = xp.asarray(feature.body_indices, dtype=xp.int64, device=dev)
        violation = _search_feature_minimum(
            xp.take(coefficients, indices, axis=0),
            xp.take(mode_norms, indices, axis=0),
            harmonic_indices,
            feature,
            options=options,
        )
        if violation is not None:
            return violation
    return None


def bodies_unnested_and_targets_outside(
    coefficients: Array, target_points: Array, /, *, clearance: float
) -> bool:
    r"""
    Verify that bodies are non-nested and all target points lie strictly outside.

    Samples each curve at $N$ uniform nodes where the chord interpolation error
    $\frac{\pi^2}{2 N^2} \max_t \|x''(t)\| \le \text{clearance} / 2$, ensuring
    the inscribed polygon has the same winding number as the smooth curve for
    any point at distance at least ``clearance``.
    """
    if not isfinite(clearance) or clearance <= 0:
        raise ValueError("clearance must be finite and positive")
    xp = array_namespace(coefficients, target_points)
    if (
        coefficients.ndim != 4
        or min(coefficients.shape[:2]) < 1
        or coefficients.shape[2:] != (2, 2)
    ):
        raise ValueError("coefficients must have shape (body, mode, 2, 2)")
    if target_points.ndim != 2 or target_points.shape[1] != 2:
        raise ValueError("target_points must have shape (point, 2)")

    dtype, dev = coefficients.dtype, coefficients.device
    modes = xp.arange(coefficients.shape[1], dtype=dtype, device=dev)
    curvature = xp.sum(xp.sqrt(xp.sum(coefficients**2, axis=(-2, -1))) * modes**2, axis=1)
    n_polygon = max(3, ceil(pi * sqrt(float(xp.max(curvature)) / clearance)))
    t = xp.arange(n_polygon, dtype=dtype, device=dev) * (2 * pi / n_polygon)
    samples = FourierShape(coefficients).x(t)
    for i in range(coefficients.shape[0]):
        points = xp.concat([samples[0, :i], samples[0, i + 1 :], target_points], axis=0)
        u = samples[:, i, None, :] - points
        v = xp.concat([u[1:], u[:1]], axis=0)
        winding = xp.sum(
            xp.atan2(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0], xp.sum(u * v, axis=-1)),
            axis=0,
        )
        if bool(xp.any(xp.abs(winding) > pi)):
            return False
    return True
