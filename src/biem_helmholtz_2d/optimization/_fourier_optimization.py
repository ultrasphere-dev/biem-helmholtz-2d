"""Area-preserving Sobolev-weighted optimization for Fourier boundaries."""

from collections.abc import Callable
from math import inf, isfinite
from operator import index
from typing import Any

from array_api.latest import Array
from array_api_compat import array_namespace
from array_api_shape_check import check_shapes
from attrs import frozen
from ie_circle import NystromInterpolant, Shape, trapezoidal_quadrature
from scipy.optimize import LinearConstraint, minimize

from .._acoustic import scattering_dirichlet
from .._objective import FieldTerm, field_objective_derivative
from ._geometry_checks import (
    LinearizedConstraint,
    SubdivisionCertificateOptions,
    bodies_unnested_and_targets_outside,
    find_boundary_constraint_violation,
    find_scalar_profile_violations,
)
from ._parametrization import ShapeFamily, ShapeParametrization, shape_parametrization
from ._shape import FourierShape, normalized_area


@frozen(kw_only=True)
class FourierGeometryConstraints:
    """
    Geometric feasibility bounds for :func:`optimize_fourier_shapes`.

    Attributes
    ----------
    design_disk_radius : float
        Positive maximum distance of each body from its initial center.
    minimum_clearance : float
        Positive minimum clearance between bodies and to target points.
    minimum_chord_ratio : float
        Positive lower bound on the divided chord norm (used when the family
        requires an explicit self-intersection check).
    scalar_profile_lower_bound : float
        Nonnegative lower bound on the scalar profile (radius or half-thickness).
    scalar_profile_upper_bound : float or None
        Upper bound on the scalar radius for ``STAR_SHAPED``; ignored otherwise.

    """

    design_disk_radius: float
    minimum_clearance: float
    minimum_chord_ratio: float
    scalar_profile_lower_bound: float
    scalar_profile_upper_bound: float | None

    def __attrs_post_init__(self) -> None:
        if not isfinite(self.design_disk_radius) or self.design_disk_radius <= 0:
            raise ValueError("design_disk_radius must be finite and positive")
        if not isfinite(self.minimum_clearance) or self.minimum_clearance <= 0:
            raise ValueError("minimum_clearance must be finite and positive")
        if not isfinite(self.minimum_chord_ratio) or self.minimum_chord_ratio <= 0:
            raise ValueError("minimum_chord_ratio must be finite and positive")
        if not isfinite(self.scalar_profile_lower_bound) or self.scalar_profile_lower_bound < 0:
            raise ValueError("scalar_profile_lower_bound must be finite and nonnegative")
        if self.scalar_profile_upper_bound is not None and (
            not isfinite(self.scalar_profile_upper_bound)
            or self.scalar_profile_upper_bound < self.scalar_profile_lower_bound
        ):
            raise ValueError(
                "scalar_profile_upper_bound must be finite and at least scalar_profile_lower_bound"
            )


@frozen(kw_only=True)
class FourierOptimizationOptions:
    """
    Numerical tolerances and iteration budgets for :func:`optimize_fourier_shapes`.

    Attributes
    ----------
    subdivision_certificate : SubdivisionCertificateOptions
        Budgets and roundoff guards for scalar and boundary certificates.
    max_line_search_backtracks : int
        Maximum line-search backtracking steps per outer iteration.
    max_constraint_projection_iterations : int
        Maximum linear constraint projection iterations per backtracking step.
    gradient_norm_tolerance : float
        Stopping tolerance on the Sobolev-whitened objective gradient norm.
    parameter_step_tolerance : float
        Minimum accepted parameter step norm.
    projection_solver_tolerance : float
        SciPy SLSQP optimality tolerance for projecting onto linearized constraints.
    linearized_constraint_margin : float
        Nonnegative safety margin added to linearized constraint inequalities.
    armijo_decrease_factor : float
        Armijo sufficient-decrease constant in ``(0, 1)``.
    shape_derivative_batch_size : int
        Number of shape variations batched per adjoint derivative evaluation.

    """

    subdivision_certificate: SubdivisionCertificateOptions
    max_line_search_backtracks: int
    max_constraint_projection_iterations: int
    gradient_norm_tolerance: float
    parameter_step_tolerance: float
    projection_solver_tolerance: float
    linearized_constraint_margin: float
    armijo_decrease_factor: float
    shape_derivative_batch_size: int

    def __attrs_post_init__(self) -> None:
        if (
            index(self.max_line_search_backtracks) < 1
            or index(self.max_constraint_projection_iterations) < 1
        ):
            raise ValueError(
                "max_line_search_backtracks and max_constraint_projection_iterations "
                "must be positive"
            )
        if not isfinite(self.gradient_norm_tolerance) or self.gradient_norm_tolerance < 0:
            raise ValueError("gradient_norm_tolerance must be finite and nonnegative")
        if not isfinite(self.parameter_step_tolerance) or self.parameter_step_tolerance < 0:
            raise ValueError("parameter_step_tolerance must be finite and nonnegative")
        if not isfinite(self.projection_solver_tolerance) or self.projection_solver_tolerance <= 0:
            raise ValueError("projection_solver_tolerance must be finite and positive")
        if not isfinite(self.linearized_constraint_margin) or self.linearized_constraint_margin < 0:
            raise ValueError("linearized_constraint_margin must be finite and nonnegative")
        if not isfinite(self.armijo_decrease_factor) or not 0 < self.armijo_decrease_factor < 1:
            raise ValueError("armijo_decrease_factor must lie in (0, 1)")
        if index(self.shape_derivative_batch_size) < 1:
            raise ValueError("shape_derivative_batch_size must be positive")


def _sobolev_inverse_square_root_weights(
    parametrization: ShapeParametrization,
    /,
    *,
    n_movable: int,
    alpha_reg: float,
    k_reg: int,
    dtype: Any,
) -> Array:
    """Return ``1 / sqrt(w)`` for each free parameter across all movable bodies."""
    xp = array_namespace(parametrization.harmonic_indices, parametrization.free_parameter_indices)
    modes = xp.astype(parametrization.harmonic_indices, dtype)
    # Mode 0 has L2(0, 2*pi) weight 2 relative to cos/sin harmonics (2*pi vs pi).
    weights = xp.where(modes == 0, xp.full_like(modes, 2), (1 + alpha_reg * modes**2) ** k_reg)
    free_weights = parametrization.extract_free_parameters(weights)
    return xp.reshape(
        xp.broadcast_to(1 / xp.sqrt(free_weights), (n_movable, parametrization.n_free_parameters)),
        (-1,),
    )


def _shape_derivative_variation_batches(
    parametrization: ShapeParametrization,
    /,
    *,
    n_bodies: int,
    n_fixed: int,
    batch_size: int,
    dtype: Any,
) -> list[FourierShape]:
    """Partition unit coordinate perturbations for movable bodies into batched shapes."""
    xp = array_namespace(parametrization.coefficient_map, parametrization.free_parameter_indices)
    dev = parametrization.coefficient_map.device
    free_mapping = xp.take(
        parametrization.coefficient_map, parametrization.free_parameter_indices, axis=0
    )
    n_movable = n_bodies - n_fixed
    body_mask = xp.eye(n_bodies, dtype=dtype, device=dev)[n_fixed:]
    basis = xp.reshape(
        body_mask[:, None, :, None, None, None] * free_mapping[None, :, None, ...],
        (
            n_movable * parametrization.n_free_parameters,
            n_bodies,
            *parametrization.coefficient_map.shape[1:],
        ),
    )
    return [FourierShape(basis[i : i + batch_size]) for i in range(0, basis.shape[0], batch_size)]


def _orthonormal_area_equality_rows(
    coefficients: Array,
    parametrization: ShapeParametrization,
    inverse_scale: Array,
    /,
    *,
    n_fixed: int,
) -> Array:
    """Build unit-norm linearized area-preservation rows in whitened coordinates."""
    xp = array_namespace(coefficients, inverse_scale)
    _, area_derivative = normalized_area(coefficients)
    n_movable = coefficients.shape[0] - n_fixed
    equality = parametrization.extract_free_parameters(
        parametrization.local_parameter_gradient(area_derivative[n_fixed:])
    )
    eye = xp.eye(n_movable, dtype=coefficients.dtype, device=coefficients.device)
    area_rows = xp.reshape(eye[..., None] * equality[:, None], (n_movable, -1)) * inverse_scale
    return area_rows / xp.linalg.vector_norm(area_rows, axis=1, keepdims=True)


def _quadratic_projection_objective(step: Array, target: Array, /) -> tuple[float, Array]:
    """Quadratic Euclidean projection objective and gradient for SciPy SLSQP."""
    xp = array_namespace(step)
    difference = step - xp.asarray(target)
    return 0.5 * float(difference @ difference), difference


def _project_step_onto_linear_constraints(
    desired_step: Array,
    initial_step: Array,
    area_equality_rows: Array,
    inequality_rows: list[Array],
    inequality_lower_bounds: list[float],
    /,
    *,
    tolerance: float,
) -> Array | None:
    """Project ``desired_step`` onto area equality and active inequality constraints."""
    xp = array_namespace(desired_step, initial_step, area_equality_rows)
    # SciPy SLSQP needs host arrays; the geometry stays on the input device.
    z, x0, eq, inequalities = (
        xp.asarray(value, device="cpu")
        for value in (desired_step, initial_step, area_equality_rows, xp.stack(inequality_rows))
    )
    result = minimize(
        _quadratic_projection_objective,
        x0,
        args=(z,),
        jac=True,
        method="SLSQP",
        constraints=[
            LinearConstraint(eq, 0, 0),
            LinearConstraint(inequalities, inequality_lower_bounds, inf),
        ],
        options={"ftol": tolerance},
    )
    if not result.success:
        return None
    return xp.asarray(result.x, dtype=desired_step.dtype, device=desired_step.device)


def _collect_linearized_constraint_violations(
    trial_parameters: Array,
    trial_coefficients: Array,
    /,
    *,
    reference_parameters: Array,
    reference_coefficients: Array,
    centers: Array,
    target_points: Array,
    parametrization: ShapeParametrization,
    constraints: FourierGeometryConstraints,
    certificate_options: SubdivisionCertificateOptions,
) -> list[LinearizedConstraint]:
    """Check trial bounds and return constraints linearized at the reference point."""
    scalar_violations = find_scalar_profile_violations(
        parametrization.family,
        trial_parameters,
        lower_bound=constraints.scalar_profile_lower_bound,
        upper_bound=constraints.scalar_profile_upper_bound,
        options=certificate_options,
    )
    if scalar_violations:
        return [
            violation.linearize_at(reference_parameters, trial_parameters=trial_parameters)
            for violation in scalar_violations
        ]
    chord_bound = (
        constraints.minimum_chord_ratio
        if parametrization.needs_self_intersection_chord_check
        else None
    )
    boundary_violation = find_boundary_constraint_violation(
        trial_coefficients,
        centers=centers,
        design_radius=constraints.design_disk_radius,
        target_points=target_points,
        clearance=constraints.minimum_clearance,
        minimum_chord_ratio=chord_bound,
        options=certificate_options,
    )
    if boundary_violation is None:
        return []
    linearized = boundary_violation.linearize(reference_coefficients)
    return [
        LinearizedConstraint(
            margin=linearized.margin,
            gradient=parametrization.local_parameter_gradient(linearized.gradient),
        )
    ]


def _rescale_movable_bodies_to_unit_area(
    parameters: Array, normalized_areas: Array, /, *, n_fixed: int
) -> Array:
    """Rescale non-translation parameters of movable bodies to restore unit area."""
    xp = array_namespace(parameters, normalized_areas)
    movable = parameters[n_fixed:]
    rescaled = xp.concat(
        [movable[:, :2], movable[:, 2:] / xp.sqrt(normalized_areas[n_fixed:, None])],
        axis=1,
    )
    return xp.concat([parameters[:n_fixed], rescaled], axis=0)


def optimize_fourier_shapes(
    centers: Array,
    /,
    *,
    family: ShapeFamily,
    objective: Callable[[NystromInterpolant, Shape], tuple[Array, list[FieldTerm]]],
    incident_field: Callable[[Array], Array],
    incident_gradient: Callable[[Array], Array],
    k: Array,
    alpha: Array,
    eta: Array,
    n_solve: int,
    n_quad: int,
    n_modes: int,
    n_steps: int,
    alpha_reg: float,
    k_reg: int,
    target_points: Array | None,
    constraints: FourierGeometryConstraints,
    options: FourierOptimizationOptions,
    n_fixed: int = 0,
) -> tuple[Array, list[float], int]:
    r"""
    Optimize Fourier boundaries with area preservation and Sobolev regularization.

    Each outer step evaluates the adjoint shape gradient, whitens parameters by
    the Sobolev metric weights $w_m = (1 + \alpha_{\text{reg}} m^2)^{k_{\text{reg}}}$
    (with $w_0 = 2$ from the $L^2(0, 2\pi)$ inner product), projects onto the
    linearized area-preservation constraints, and backtracks with iterative
    linear constraint projection until the trial geometry passes all continuous
    scalar, distance, chord, and exteriority checks and satisfies the Armijo
    sufficient-decrease condition.

    Parameters
    ----------
    centers : Array
        Initial unit-circle centers of shape ``(body, 2)`` in float64.
    family : ShapeFamily
        Local shape parameterization family.
    objective : Callable[[NystromInterpolant, Shape], tuple[Array, list[FieldTerm]]]
        Objective function returning ``(scalar_loss, adjoint_terms)``.
    incident_field : Callable[[Array], Array]
        Incident wave $u_{\text{in}}(x)$ mapping ``(..., 2) -> (...)``.
    incident_gradient : Callable[[Array], Array]
        Gradient $\nabla u_{\text{in}}(x)$ mapping ``(..., 2) -> (..., 2)``.
    k, alpha, eta : Array
        Helmholtz wavenumber and combined-field layer parameters.
    n_solve, n_quad : int
        Boundary Nystrom solve order and adjoint quadrature order.
    n_modes : int
        Number of harmonic modes in the local design parameterization.
    n_steps : int
        Maximum number of outer optimization iterations.
    alpha_reg : float
        Nonnegative Sobolev regularization weight $\alpha_{\text{reg}}$.
    k_reg : int
        Nonnegative Sobolev derivative order $k_{\text{reg}}$.
    target_points : Array or None
        Optional exterior target points of shape ``(point, 2)`` in float64.
    constraints : FourierGeometryConstraints
        Geometric bounds (design disk, clearance, chord, and scalar limits).
    options : FourierOptimizationOptions
        Numerical tolerances and iteration budgets for the optimizer and
        branch-and-bound geometry certificates.
    n_fixed : int
        Number of leading bodies held fixed (defaults to 0).

    Returns
    -------
    coefficients : Array
        Optimized Cartesian Fourier coefficients of shape ``(body, mode, 2, 2)``.
    history : list[float]
        Objective loss after the initial evaluation and each accepted step.
    solves : int
        Total number of forward scattering solves performed.

    """
    xp = array_namespace(centers, k, alpha, eta, target_points)
    dev, dtype = centers.device, centers.dtype
    if dtype != xp.float64 or (target_points is not None and target_points.dtype != dtype):
        raise ValueError("centers and target_points must use float64 geometry")
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("centers must have shape (body, 2)")
    if target_points is not None and (target_points.ndim != 2 or target_points.shape[1] != 2):
        raise ValueError("target_points must have shape (point, 2)")
    n_bodies = len(centers)
    if not 0 <= n_fixed < n_bodies:
        raise ValueError("leave at least one movable boundary")
    if min(n_solve, n_quad) <= n_modes + 1 or n_steps < 0 or alpha_reg < 0 or k_reg < 0:
        raise ValueError("resolve all Fourier modes and use a valid Sobolev metric")

    parametrization = shape_parametrization(family, n_modes, xp=xp, dtype=dtype, device=dev)
    exterior_targets = (
        xp.empty((0, 2), dtype=dtype, device=dev) if target_points is None else target_points
    )
    nodes, _ = trapezoidal_quadrature(n_quad, xp=xp, device=dev, dtype=dtype)
    n_movable = n_bodies - n_fixed
    parameters = xp.broadcast_to(
        parametrization.unit_circle_parameters, (n_bodies, parametrization.n_parameters)
    )
    inv_scale = _sobolev_inverse_square_root_weights(
        parametrization, n_movable=n_movable, alpha_reg=alpha_reg, k_reg=k_reg, dtype=dtype
    )
    variations = _shape_derivative_variation_batches(
        parametrization,
        n_bodies=n_bodies,
        n_fixed=n_fixed,
        batch_size=options.shape_derivative_batch_size,
        dtype=dtype,
    )

    solves = 0

    def evaluate(
        coeffs: Array, /
    ) -> tuple[FourierShape, NystromInterpolant, float, list[FieldTerm]]:
        nonlocal solves
        shape = FourierShape(coeffs)
        solves += 1
        density = scattering_dirichlet(
            k=k, shape=shape, incident_field=incident_field, alpha=alpha, eta=eta, n=n_solve
        )
        loss, terms = objective(density, shape)
        check_shapes("", loss, names="loss")
        return shape, density, float(loss), terms

    coeffs = parametrization.fourier_coefficients(parameters, centers)
    initial_violations = _collect_linearized_constraint_violations(
        parameters,
        coeffs,
        reference_parameters=parameters,
        reference_coefficients=coeffs,
        centers=centers,
        target_points=exterior_targets,
        parametrization=parametrization,
        constraints=constraints,
        certificate_options=options.subdivision_certificate,
    )
    if initial_violations or not bodies_unnested_and_targets_outside(
        coeffs, exterior_targets, clearance=constraints.minimum_clearance
    ):
        raise ValueError("initial circles do not satisfy the design constraints")
    shape, density, loss, terms = evaluate(coeffs)
    if not isfinite(loss):
        raise FloatingPointError("nonfinite initial loss")
    history = [loss]
    step = 1.0
    for _ in range(n_steps):
        _, derivative = field_objective_derivative(
            density,
            terms,
            shape=shape,
            incident_gradient=incident_gradient(shape.x(nodes)),
            k=k,
            alpha=alpha,
            eta=eta,
            n_solve=n_solve,
            n_quad=n_quad,
        )
        raw_grad = xp.concat([derivative(h) for h in variations])
        if raw_grad.shape != inv_scale.shape:
            raise ValueError("objective derivative must have one value per free parameter")
        gradient = inv_scale * raw_grad
        norm = float(xp.linalg.vector_norm(gradient))
        if not isfinite(norm):
            raise FloatingPointError("nonfinite objective gradient")
        if norm < options.gradient_norm_tolerance:
            break
        area_rows = _orthonormal_area_equality_rows(
            coeffs, parametrization, inv_scale, n_fixed=n_fixed
        )
        accepted = False
        for _ in range(options.max_line_search_backtracks):
            # In whitened coordinates, projecting onto linear constraints is Euclidean.
            desired_step = -step * gradient / norm
            inequality_rows: list[Array] = []
            inequality_lower_bounds: list[float] = []
            update = desired_step - (desired_step @ xp.matrix_transpose(area_rows)) @ area_rows
            for _ in range(options.max_constraint_projection_iterations):
                if inequality_rows:
                    projected = _project_step_onto_linear_constraints(
                        desired_step,
                        update,
                        area_rows,
                        inequality_rows,
                        inequality_lower_bounds,
                        tolerance=options.projection_solver_tolerance,
                    )
                    if projected is None:
                        break
                    update = projected
                tangent_step = inv_scale * update
                local_step = parametrization.embed_free_step(
                    xp.reshape(tangent_step, (n_movable, parametrization.n_free_parameters))
                )
                trial = xp.concat([parameters[:n_fixed], parameters[n_fixed:] + local_step], axis=0)
                trial_coeffs = parametrization.fourier_coefficients(trial, centers)
                area, _ = normalized_area(trial_coeffs)
                if bool(xp.any(area <= 0)):
                    break
                if not parametrization.area_is_linear_in_free_parameters:
                    trial = _rescale_movable_bodies_to_unit_area(trial, area, n_fixed=n_fixed)
                    trial_coeffs = parametrization.fourier_coefficients(trial, centers)
                difference = xp.reshape(
                    parametrization.extract_free_parameters((trial - parameters)[n_fixed:]), (-1,)
                )
                slope = float(raw_grad @ difference)
                if (
                    slope >= 0
                    or float(xp.linalg.vector_norm(difference)) < options.parameter_step_tolerance
                ):
                    break
                try:
                    violations = _collect_linearized_constraint_violations(
                        trial,
                        trial_coeffs,
                        reference_parameters=parameters,
                        reference_coefficients=coeffs,
                        centers=centers,
                        target_points=exterior_targets,
                        parametrization=parametrization,
                        constraints=constraints,
                        certificate_options=options.subdivision_certificate,
                    )
                except FloatingPointError:
                    break
                if violations:
                    for violation in violations:
                        gradient_row = xp.reshape(
                            parametrization.extract_free_parameters(violation.gradient[n_fixed:]),
                            (-1,),
                        )
                        row = gradient_row * inv_scale
                        length = float(xp.linalg.vector_norm(row))
                        if length > 0:
                            inequality_rows.append(row / length)
                            correction = float(gradient_row @ (difference - tangent_step))
                            inequality_lower_bounds.append(
                                (
                                    options.linearized_constraint_margin
                                    - violation.margin
                                    - correction
                                )
                                / length
                            )
                    continue
                if not bodies_unnested_and_targets_outside(
                    trial_coeffs, exterior_targets, clearance=constraints.minimum_clearance
                ):
                    break
                new_shape, new_density, value, new_terms = evaluate(trial_coeffs)
                if value < loss and value <= loss + options.armijo_decrease_factor * slope:
                    parameters, coeffs = trial, trial_coeffs
                    shape, density, loss, terms = new_shape, new_density, value, new_terms
                    history.append(loss)
                    accepted = True
                break
            if accepted:
                step = min(1, 2 * step)
                break
            step *= 0.5
        if not accepted:
            break
    return coeffs, history, solves
