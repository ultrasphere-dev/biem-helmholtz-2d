from itertools import pairwise
from typing import Any

import pytest
from array_api.latest import Array, ArrayNamespace
from ie_circle import NystromInterpolant, Shape

from biem_helmholtz_2d._incident import plane_wave, plane_wave_grad
from biem_helmholtz_2d._objective import FieldTerm, field_objective
from biem_helmholtz_2d.optimization._fourier_optimization import (
    FourierGeometryConstraints,
    FourierOptimizationOptions,
    optimize_fourier_shapes,
)
from biem_helmholtz_2d.optimization._geometry_checks import SubdivisionCertificateOptions
from biem_helmholtz_2d.optimization._parametrization import ShapeFamily

_CONSTRAINTS = FourierGeometryConstraints(
    design_disk_radius=2,
    minimum_clearance=0.25,
    minimum_chord_ratio=0.3,
    scalar_profile_lower_bound=0.2,
    scalar_profile_upper_bound=2,
)
_OPTIONS = FourierOptimizationOptions(
    subdivision_certificate=SubdivisionCertificateOptions(
        max_subdivision_boxes=32_768,
        max_subdivision_depth=48,
        roundoff_guard_factor=64,
    ),
    max_line_search_backtracks=28,
    max_constraint_projection_iterations=12,
    gradient_norm_tolerance=1e-12,
    parameter_step_tolerance=1e-10,
    projection_solver_tolerance=1e-13,
    linearized_constraint_margin=1e-5,
    armijo_decrease_factor=1e-4,
    shape_derivative_batch_size=4,
)


@pytest.mark.parametrize("family", list(ShapeFamily))
def test_fourier_descent_at_fixed_area(
    xp: ArrayNamespace, dtype: Any, device: Any, family: ShapeFamily
) -> None:
    if dtype != xp.float64:
        pytest.skip("Fourier geometry requires float64")
    centers = xp.zeros((1, 2), dtype=dtype, device=device)
    target = xp.asarray([[-2.5, 0]], dtype=dtype, device=device)
    k = xp.asarray(1, dtype=dtype, device=device)
    direction = xp.asarray([1, 0], dtype=dtype, device=device)
    incident = plane_wave(k, direction)
    incident_grad = plane_wave_grad(k, direction)

    def objective(density: NystromInterpolant, shape: Shape, /) -> tuple[Array, list[FieldTerm]]:
        return field_objective(
            density,
            target=target,
            shape=shape,
            incident_field=incident,
            weight_target=-1,
            k=k,
            alpha=k,
            eta=k,
            n_quad=12,
        )

    coeffs, loss, solves = optimize_fourier_shapes(
        centers,
        family=family,
        objective=objective,
        incident_field=incident,
        incident_gradient=incident_grad,
        k=k,
        alpha=k,
        eta=k,
        n_solve=12,
        n_quad=12,
        n_modes=2,
        n_steps=2,
        alpha_reg=0.1,
        k_reg=3,
        target_points=target,
        constraints=_CONSTRAINTS,
        options=_OPTIONS,
    )
    blocks = coeffs[0, 1:]
    modes = xp.arange(1, len(blocks) + 1, dtype=dtype, device=device)
    assert float(xp.linalg.det(blocks) @ modes) == pytest.approx(1, abs=1e-7)
    assert 1 < len(loss) <= solves
    assert all(after < before for before, after in pairwise(loss))
