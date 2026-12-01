from typing import Any

import pytest
from array_api.latest import Array, ArrayNamespace

from biem_helmholtz_2d.optimization._geometry_checks import (
    LinearizedConstraint,
    SubdivisionCertificateOptions,
    find_boundary_constraint_violation,
)

_CERTIFICATE = SubdivisionCertificateOptions(
    max_subdivision_boxes=32_768,
    max_subdivision_depth=48,
    roundoff_guard_factor=64,
)


@pytest.mark.parametrize("second_mode", [0.0, 0.1])
def test_positive_fourier_chord(
    xp: ArrayNamespace, dtype: Any, device: Any, second_mode: float
) -> None:
    coeffs = xp.zeros((1, 3, 2, 2), dtype=dtype, device=device)
    coeffs[0, 1, :, :] = xp.eye(2, dtype=dtype, device=device)
    coeffs[0, 2, 0, 0] = second_mode
    assert (
        find_boundary_constraint_violation(
            coeffs,
            centers=xp.zeros((1, 2), dtype=dtype, device=device),
            design_radius=1.5,
            target_points=xp.asarray([[2, 0]], dtype=dtype, device=device),
            clearance=0.2,
            minimum_chord_ratio=0.7,
            options=_CERTIFICATE,
        )
        is None
    )


def test_geometry_rejects_float32(xp: ArrayNamespace, dtype: Any, device: Any) -> None:
    coeffs = xp.zeros((1, 2, 2, 2), dtype=xp.float32, device=device)
    with pytest.raises(ValueError, match="float64"):
        find_boundary_constraint_violation(
            coeffs,
            centers=xp.zeros((1, 2), dtype=dtype, device=device),
            design_radius=1.5,
            target_points=xp.empty((0, 2), dtype=dtype, device=device),
            clearance=0.2,
            minimum_chord_ratio=0.7,
            options=_CERTIFICATE,
        )


def test_figure_eight_violates_chord_bound(xp: ArrayNamespace, dtype: Any, device: Any) -> None:
    coeffs = xp.zeros((1, 3, 2, 2), dtype=dtype, device=device)
    coeffs[0, 1, 1, 0] = 1
    coeffs[0, 2, 1, 1] = 1
    violation = find_boundary_constraint_violation(
        coeffs,
        centers=xp.zeros((1, 2), dtype=dtype, device=device),
        design_radius=2,
        target_points=xp.empty((0, 2), dtype=dtype, device=device),
        clearance=0.2,
        minimum_chord_ratio=0.2,
        options=_CERTIFICATE,
    )
    assert violation is not None
    assert violation.candidate_margin < 0


def test_off_grid_pair_collision_linearizes_at_reference(
    xp: ArrayNamespace, dtype: Any, device: Any
) -> None:
    coeffs = xp.zeros((2, 2, 2, 2), dtype=dtype, device=device)
    coeffs[:, 1, :, :] = xp.broadcast_to(xp.eye(2, dtype=dtype, device=device), (2, 2, 2))
    coeffs[1, 0, 0, :] = xp.asarray([1.25, 0.8], dtype=dtype, device=device)
    reference = xp.asarray(coeffs, copy=True)
    reference[1, 0, 0, :] *= 3
    centers = reference[:, 0, 0, :]
    target_points = xp.empty((0, 2), dtype=dtype, device=device)

    violation = find_boundary_constraint_violation(
        coeffs,
        centers=centers,
        design_radius=5,
        target_points=target_points,
        clearance=0.1,
        minimum_chord_ratio=None,
        options=_CERTIFICATE,
    )
    assert violation is not None

    def linearize_at(q: Array, /) -> LinearizedConstraint:
        return violation.linearize(q)

    linearized = linearize_at(reference)
    assert violation.candidate_margin < 0 < linearized.margin
    assert linearized.gradient.dtype == dtype and linearized.gradient.device == coeffs.device
    assert xp.all(linearized.gradient[0, 0, 0, :] == -linearized.gradient[1, 0, 0, :])
    assert xp.abs(xp.linalg.vector_norm(linearized.gradient[0, 0, 0, :]) - 1) <= 1e-7

    step = xp.zeros_like(reference)
    step[1, 0, 0, 1] = 1e-5
    plus, minus = linearize_at(reference + step), linearize_at(reference - step)
    assert xp.abs(xp.sum(linearized.gradient * step) - (plus.margin - minus.margin) / 2) <= 1e-11
