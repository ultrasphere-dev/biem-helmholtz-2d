import json
from pathlib import Path
from typing import Any

import pytest
from array_api.latest import ArrayNamespace

from biem_helmholtz_2d.cli import app
from biem_helmholtz_2d.optimization._example import (
    _two_way_backtracking,
    example_optimization,
    project_coefficients,
)


@pytest.mark.parametrize("n_scatterers", [1, 2])
def test_optimization(
    xp: ArrayNamespace, dtype: Any, device: Any, tmp_path: Path, n_scatterers: int
) -> None:
    parameters = []
    centers = xp.asarray([[0, 0], [5, 0]], dtype=dtype, device=device)[:n_scatterers]
    for alpha_reg in (0, 0.1):
        path = tmp_path / f"alpha_reg_{alpha_reg}"
        for n_modes in (2, 3, 4):
            case = path / f"n_modes_{n_modes}"
            example_optimization(
                k=1,
                centers=centers,
                target=xp.asarray([[-2, 3]], dtype=dtype, device=device),
                weight_target=1.0,
                far_angles=None,
                n_modes=n_modes,
                n_steps=2,
                alpha=1,
                eta=1,
                n=16,
                alpha_reg=alpha_reg,
                path=case,
            )
            assert (case / "optimization_history.json").is_file()
            assert (case / "optimized_shape.json").is_file()
            assert (case / "optimized_near_field.json").is_file()
            field = json.loads((case / "optimized_near_field.json").read_text())
            assert field["utot"]["re"]["extent"] == [-3, 2.5 if n_scatterers == 1 else 7.5, -3, 4]
            history = json.loads((case / "optimization_history.json").read_text())
            assert history["alpha_reg"] == alpha_reg
            assert all(
                b <= a for a, b in zip(history["val_hist"], history["val_hist"][1:], strict=False)
            )
            cos = xp.asarray(history["final_parameters"]["cos_coefs"], dtype=dtype, device=device)[
                :, 1:
            ]
            sin = xp.asarray(history["final_parameters"]["sin_coefs"], dtype=dtype, device=device)
            assert cos.shape == (n_scatterers, n_modes)
            assert history["r_min"] == pytest.approx(0.1)
            assert bool(xp.all(xp.sum(xp.sqrt(cos**2 + sin**2), axis=-1) <= 0.9 + 1e-12))
            if n_modes == 3:
                parameters.append(xp.stack([cos, sin]))
        (path / "old-plot.svg").write_text("preserve")
    app(
        ["plot-optimize", "--path", str(tmp_path)],
        exit_on_error=False,
        result_action="return_value",
    )
    figures = list(tmp_path.glob("*.svg"))
    assert {figure.name for figure in figures} == {
        "optimized_shape.svg",
        "optimized_coefficients.svg",
        "optimization_history.svg",
        "optimized_total_field_part1.svg",
        "optimized_total_field_part2.svg",
    }
    for figure in (
        tmp_path / "optimized_shape.svg",
        tmp_path / "optimized_coefficients.svg",
        tmp_path / "optimization_history.svg",
    ):
        text = figure.read_text()
        assert all(f"N={n_modes}" in text for n_modes in (2, 3, 4))
        assert all(f"= {alpha}" in text or f"={alpha}" in text for alpha in ("0", "0.1"))
    total_field_1 = tmp_path / "optimized_total_field_part1.svg"
    total_field_2 = tmp_path / "optimized_total_field_part2.svg"
    assert total_field_1.read_text().count("<image ") == 5
    assert total_field_2.read_text().count("<image ") == 3
    existing = {figure: figure.read_bytes() for figure in figures if figure != total_field_1}
    total_field_1.unlink()
    app(
        ["plot-optimize", "--path", str(tmp_path), "--per-scatterer"],
        exit_on_error=False,
        result_action="return_value",
    )
    assert total_field_1.is_file()
    assert all(figure.read_bytes() == contents for figure, contents in existing.items())
    coefficients = (tmp_path / "optimized_coefficients_per_scatterer.svg").read_text()
    for body in range(n_scatterers):
        assert all(
            f"Body {body + 1}: $|{component}_m|$" in coefficients for component in ("a", "b")
        )
    assert all(
        (tmp_path / f"alpha_reg_{alpha}" / "old-plot.svg").read_text() == "preserve"
        for alpha in (0, 0.1)
    )
    assert bool(xp.any(xp.abs(parameters[0] - parameters[1]) > 1e-8))


def test_zero_gradient_is_reported(
    xp: ArrayNamespace, dtype: Any, device: Any, tmp_path: Path
) -> None:
    with pytest.warns(RuntimeWarning, match="gradient norm is zero"):
        example_optimization(
            path=tmp_path,
            centers=xp.asarray([[0, 0]], dtype=dtype, device=device),
            target=xp.asarray([[-2, 3]], dtype=dtype, device=device),
            weight_target=1,
            far_angles=None,
            k=1,
            alpha=1,
            eta=1,
            n=4,
            n_modes=0,
            n_steps=1,
        )
    history = json.loads((tmp_path / "optimization_history.json").read_text())
    assert len(history["val_hist"]) == 1


def test_cloaking_optimization(xp: ArrayNamespace, dtype: Any, device: Any, tmp_path: Path) -> None:
    example_optimization(
        path=tmp_path,
        centers=xp.asarray([[0, 0], [5, 0]], dtype=dtype, device=device),
        target=xp.asarray([[-2, 3], [2, 3]], dtype=dtype, device=device),
        weight_target=0.7,
        far_angles=xp.linspace(-0.5, 0.5, 12, dtype=dtype, device=device),
        k=1,
        alpha=1,
        eta=1,
        n=12,
        n_quad=14,
        n_modes=2,
        n_steps=2,
    )
    history = json.loads((tmp_path / "optimization_history.json").read_text())
    assert history["target"] == [[-2, 3], [2, 3]]
    assert history["weight_target"] == pytest.approx(0.7)
    assert len(history["far_angles"]) == 12
    assert history["n"] == 12 and history["n_quad"] == 14
    assert history["val_hist"][-1] < history["val_hist"][0]
    assert all(b <= a for a, b in zip(history["val_hist"], history["val_hist"][1:], strict=False))


@pytest.mark.parametrize(
    ("start", "target", "previous_step", "tau", "c", "expected_step"),
    [
        (0, 0.135, 1, 0.5, 1e-4, 0.25),
        (0, 0.135, 0.03125, 0.5, 1e-4, 0.25),
        (0, 0.135, 1, 0.5, 0.1, 0.125),
        (0, 0.135, 0.03125, 0.5, 0.1, 0.125),
        (0, 0.16, 1, 0.3, 1e-4, 0.3),
        (0, 0.16, 0.027, 0.3, 1e-4, 0.3),
        (0, 0.16, 1, 0.3, 0.1, 0.09),
        (0.8, 1.4, 1, 0.5, 1e-4, 1),
    ],
)
def test_two_way_backtracking(
    xp: ArrayNamespace,
    dtype: Any,
    device: Any,
    start: float,
    target: float,
    previous_step: float,
    tau: float,
    c: float,
    expected_step: float,
) -> None:
    x = xp.asarray([[start, 0]], dtype=dtype, device=device)
    goal = xp.asarray([[target, 0]], dtype=dtype, device=device)
    derivative = x - goal

    def fun(candidate: Any, /) -> float:
        return float(xp.sum((candidate - goal) ** 2) / 2)

    value = fun(x)
    result = _two_way_backtracking(
        x,
        fun=fun,
        value=value,
        derivative=derivative,
        direction=derivative / xp.linalg.vector_norm(derivative),
        weights=xp.ones(1, dtype=dtype, device=device),
        step=previous_step,
        tau=tau,
        c=c,
    )
    assert result is not None
    candidate, trial, step = result
    assert step == pytest.approx(expected_step)
    assert trial <= value + c * float(xp.sum(derivative * (candidate - x)))
    assert float(xp.linalg.vector_norm(candidate)) <= 1


@pytest.mark.parametrize(
    ("start", "gradient", "direction", "step", "error", "message"),
    [
        (0, float("nan"), -1, 1, FloatingPointError, "not finite"),
        (0, float("inf"), -1, 1, FloatingPointError, "not finite"),
        (0, 1, -1, 1, RuntimeError, "positive"),
        (1, -1, -1, 1, RuntimeWarning, "nonnegative"),
        (1, -1, 1, None, RuntimeWarning, "nonnegative"),
        (0, 1, 1, 1, RuntimeError, "Armijo line search failed"),
    ],
)
def test_two_way_backtracking_reports_stop(
    xp: ArrayNamespace,
    dtype: Any,
    device: Any,
    start: float,
    gradient: float,
    direction: float,
    step: float | None,
    error: type[Exception],
    message: str,
) -> None:
    x = xp.asarray([[start, 0]], dtype=dtype, device=device)
    context = (
        pytest.warns(RuntimeWarning, match=message)
        if error is RuntimeWarning
        else pytest.raises(error, match=message)
    )
    result = None
    with context:
        result = _two_way_backtracking(
            x,
            fun=lambda candidate: float(xp.sum(candidate**2)),
            value=0,
            derivative=xp.asarray([[gradient, 0]], dtype=dtype, device=device),
            direction=xp.asarray([[direction, 0]], dtype=dtype, device=device),
            weights=xp.ones(1, dtype=dtype, device=device),
            step=xp.finfo(dtype).eps if step is None else step,
            tau=0.5,
            c=1e-4,
        )
    assert result is None


@pytest.mark.parametrize(
    ("tau", "c"),
    [(0, 1e-4), (1, 1e-4), (float("nan"), 1e-4), (0.5, 0), (0.5, 1), (0.5, float("nan"))],
)
def test_two_way_backtracking_invalid_parameters(
    xp: ArrayNamespace, dtype: Any, device: Any, tau: float, c: float
) -> None:
    x = xp.asarray([[0, 0]], dtype=dtype, device=device)
    with pytest.raises(ValueError, match="between 0 and 1"):
        _two_way_backtracking(
            x,
            fun=lambda candidate: 0.0,
            value=0,
            derivative=x,
            direction=x,
            weights=xp.ones(1, dtype=dtype, device=device),
            step=1,
            tau=tau,
            c=c,
        )


@pytest.mark.parametrize(
    ("coefficients", "expected"),
    [
        ([[0, 0], [0, 0]], [[0, 0], [0, 0]]),
        ([[0.3, 0.4], [0, 0]], [[0.3, 0.4], [0, 0]]),
        ([[3, 4], [0, 1]], [[0.6, 0.8], [0, 0]]),
        ([[2, 0], [0, 2]], [[0.5, 0], [0, 0.5]]),
    ],
)
def test_projection(
    xp: ArrayNamespace, dtype: Any, device: Any, coefficients: Any, expected: Any
) -> None:
    coefficients = xp.asarray(coefficients, dtype=dtype, device=device)
    expected = xp.asarray(expected, dtype=dtype, device=device)
    result = project_coefficients(coefficients)
    tolerance = 20 * xp.finfo(dtype).eps
    assert bool(xp.all(xp.abs(result - expected) < tolerance))
    assert bool(xp.all(xp.abs(project_coefficients(result) - result) < tolerance))


def test_weighted_projection(xp: ArrayNamespace, dtype: Any, device: Any) -> None:
    coefficients = xp.asarray([[[1, 0], [0, 1]], [[0, 0], [0.1, 0]]], dtype=dtype, device=device)
    weights = xp.asarray([1, 4], dtype=dtype, device=device)
    result = project_coefficients(coefficients, weights=weights)
    expected = xp.asarray([[0.2, 0], [0, 0.8]], dtype=dtype, device=device)
    tolerance = 20 * xp.finfo(dtype).eps
    assert bool(xp.all(xp.abs(result[0] - expected) < tolerance))
    assert bool(xp.all(xp.abs(result[1] - coefficients[1]) < tolerance))
    assert bool(xp.all(xp.abs(project_coefficients(result, weights=weights) - result) < tolerance))
    # At an active boundary, metric projection of a Riesz step is descent.
    derivative = xp.asarray([[1, 0], [-1, 0]], dtype=dtype, device=device)
    boundary = xp.asarray([[0.5, 0], [0.5, 0]], dtype=dtype, device=device)
    next_step = project_coefficients(boundary - derivative / weights[:, None], weights=weights)
    assert float(xp.sum(derivative * (next_step - boundary))) < 0
    candidate = xp.asarray([[0.3, 0.2], [0.1, -0.1]], dtype=dtype, device=device)
    normal = weights[:, None] * (coefficients[0] - result[0])
    assert float(xp.sum(normal * (candidate - result[0]))) <= tolerance
