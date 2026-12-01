import json
import pathlib
from collections.abc import Callable
from datetime import datetime
from logging import DEBUG, INFO, basicConfig, getLogger
from math import pi, tau
from time import perf_counter
from typing import Annotated, Any, Literal, Self

import array_api_compat.numpy as xp
from array_api.latest import Array
from cyclopts import App, Parameter
from ie_circle import NystromInterpolant, Shape
from rich.logging import RichHandler

from biem_helmholtz_2d._acoustic import scattering_dirichlet
from biem_helmholtz_2d._incident import plane_wave, plane_wave_grad
from biem_helmholtz_2d._objective import FieldTerm, field_objective
from biem_helmholtz_2d.optimization._accuracy import example_accuracy, example_accuracy_plot
from biem_helmholtz_2d.optimization._example import example_optimization, example_optimization_plot
from biem_helmholtz_2d.optimization._fourier_optimization import (
    FourierGeometryConstraints,
    FourierOptimizationOptions,
    optimize_fourier_shapes,
)
from biem_helmholtz_2d.optimization._geometry_checks import SubdivisionCertificateOptions
from biem_helmholtz_2d.optimization._parametrization import ShapeFamily
from biem_helmholtz_2d.optimization._shape import FourierShape

try:
    import array_api_compat.torch as torch_xp
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch_xp = None

app = App(name="biem-helmholtz-2d")

LOG = getLogger(__name__)


def _namespace(device: str, /) -> Any:
    if device == "cpu":
        return xp
    if device == "cuda" or device.startswith("cuda:"):
        if torch_xp is None:
            raise ValueError("CUDA requires the 'cuda' extra: uv sync --extra cuda")
        if not torch_xp.cuda.is_available():
            raise ValueError("PyTorch cannot access CUDA on this system")
        return torch_xp
    raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'")


class Device(str):
    """A validated array device name."""

    def __new__(cls, value: str, /) -> Self:
        """Validate the device name."""
        _namespace(value)
        return super().__new__(cls, value)


class Values(str):
    """A single comma-separated list of positive quadrature parameters."""

    values: list[int]

    def __new__(cls, value: str, /) -> Self:
        """Parse one comma-separated list of positive integers."""
        values = [int(part) for part in value.split(",")]
        if min(values) < 1:
            raise ValueError("quadrature parameters must be positive integers")
        result = super().__new__(cls, value)
        result.values = values
        return result


class Points(str):
    """A comma-separated list of x,y target coordinates."""

    values: list[list[float]]

    def __new__(cls, value: str, /) -> Self:
        """Parse coordinates as x1,y1,x2,y2,... ."""
        coordinates = [float(part) for part in value.split(",")]
        if len(coordinates) < 2 or len(coordinates) % 2:
            raise ValueError("target must contain x,y coordinate pairs")
        result = super().__new__(cls, value)
        result.values = [coordinates[i : i + 2] for i in range(0, len(coordinates), 2)]
        return result


def _configuration(
    objective: Literal["point", "cloaking"],
    /,
    *,
    device: Device,
    target: Points | None,
    far_angles: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    namespace = _namespace(device)
    if objective == "point":
        config: dict[str, Any] = {
            "centers": [[-2.5, 0], [2.5, 0]],
            "k": 4,
            "alpha": 1,
            "eta": 1,
            "target": [[0.5, 2.5]],
            "desired_total_field": 0,
            "n_solve": 256,
            "mode_counts": (3, 6, 9, 12),
        }
    elif objective == "cloaking":
        # Equal-area samples on a Fermat spiral in the unit disk.
        n_targets = 16
        i = namespace.arange(n_targets, dtype=namespace.float64, device=device)
        radius = namespace.sqrt((i + 0.5) / n_targets)
        angle = i * namespace.pi * (3 - 5**0.5)
        config = {
            "centers": [[-3.2, 0], [0, -3.2], [3.2, 0], [0, 3.2]],
            "k": 1,
            "alpha": 1,
            "eta": 1,
            "target": namespace.stack(
                [radius * namespace.cos(angle), radius * namespace.sin(angle)], axis=-1
            ),
            "desired_total_field": 0,
            "n_solve": 200,
            "mode_counts": (5, 10, 20),
        }
    else:
        raise ValueError(f"unknown objective: {objective}")
    config["centers"] = namespace.asarray(config["centers"], dtype=namespace.float64, device=device)
    config["target"] = namespace.asarray(
        target.values if target is not None else config["target"],
        dtype=namespace.float64,
        device=device,
    )
    if far_angles is None and objective == "cloaking":
        count = 2 * config["n_solve"] - 1
        far_angles = tuple(tau * i / count for i in range(count))
    config["far_angles"] = (
        None
        if far_angles is None
        else namespace.asarray(far_angles, dtype=namespace.float64, device=device)
    )
    return config


_DEFAULT_DEVICE = Device("cuda" if torch_xp is not None and torch_xp.cuda.is_available() else "cpu")


@app.command()
def optimize(
    *,
    objective: Literal["point", "cloaking"] = "point",
    target: Points | None = None,
    weight_target: float = 1.0,
    far_angles: tuple[float, ...] | None = None,
    device: Device = _DEFAULT_DEVICE,
    n_quad: int | None = None,
    verbose: bool = False,
) -> None:
    """
    Compare optimization results with/without Hilbertian regularization.

    Parameters
    ----------
    objective : Literal["point", "cloaking"]
        Point-field or combined point and far-field loss.
    target : Points or None
        Comma-separated coordinates x1,y1,x2,y2,...; defaults depend on the objective.
    weight_target : float
        Signed weight of the mean squared total field at the target points.
    far_angles : tuple[float, ...] or None
        Observation angles in radians; cloaking defaults to a full turn.
    device : Device
        Array device: cpu, cuda, or cuda:N.
    n_quad : int or None
        Integration parameter; defaults to the solve parameter.
    verbose : bool
        Enable debug logging.

    """
    path = pathlib.Path(f"optimization/{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    config = _configuration(objective, device=device, target=target, far_angles=far_angles)
    n_solve = config.pop("n_solve")
    mode_counts = config.pop("mode_counts")
    for alpha_reg in (0, 1, 1e-2, 1e-4):
        for n_modes in mode_counts:
            example_optimization(
                **config,
                n=n_solve,
                n_quad=n_quad,
                n_modes=n_modes,
                n_steps=25,
                weight_target=weight_target,
                alpha_reg=alpha_reg,
                path=path / f"alpha_reg_{alpha_reg}" / f"n_modes_{n_modes}",
            )


@app.command()
def accuracy(
    *,
    objective: Literal["point", "cloaking"] = "point",
    target: Points | None = None,
    weight_target: float = 1.0,
    far_angles: tuple[float, ...] | None = None,
    n_quad_ref: Annotated[int | None, Parameter(name=("--n-reference", "--n-quad-ref"))] = None,
    device: Device = _DEFAULT_DEVICE,
    n_solve: Values | None = None,
    n_quad: Values | None = None,
    step: float = 1e-5,
    seed: int = 0,
    verbose: bool = False,
) -> None:
    """
    Export field and sensitivity errors for independent quadrature parameters.

    Parameters
    ----------
    objective : Literal["point", "cloaking"]
        Point-field or combined point and far-field loss.
    target : Points or None
        Comma-separated coordinates x1,y1,x2,y2,...; defaults depend on the objective.
    weight_target : float
        Signed weight of the mean squared total field at the target points.
    far_angles : tuple[float, ...] or None
        Observation angles in radians; cloaking defaults to a full turn.
    n_quad_ref : int or None
        Reference parameter; defaults to 1.5 times the largest study parameter, rounded up.
    device : Device
        Array device: cpu, cuda, or cuda:N.
    n_solve : Values or None
        Comma-separated solve parameters; defaults to powers of two and the optimization value.
    n_quad : Values or None
        Comma-separated integration parameters; defaults to the same values.
    step : float
        Central-difference step at the center of the logarithmic sweep.
    seed : int
        Random seed for reproducible stress cases.
    verbose : bool
        Enable debug logging.

    """
    config = _configuration(objective, device=device, target=target, far_angles=far_angles)
    default_solve = config.pop("n_solve")
    n_modes = max(config.pop("mode_counts"))
    default_values = [2**power for power in range(1, default_solve.bit_length())]
    if not default_values or default_values[-1] != default_solve:
        default_values.append(default_solve)
    path = pathlib.Path(f"accuracy/{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    example_accuracy(
        **config,
        path=path,
        weight_target=weight_target,
        n_solve=n_solve.values if n_solve is not None else default_values,
        n_quad=n_quad.values if n_quad is not None else default_values,
        n_reference=n_quad_ref,
        n_modes=n_modes,
        step=step,
        seed=seed,
    )
    LOG.info("Saved accuracy studies to %s", path)


@app.command()
def compare_fourier(
    *,
    n: int,
    n_modes: int,
    n_steps: int,
    n_reference: int,
    device: Device = _DEFAULT_DEVICE,
) -> None:
    """Compare boundary families for point and far-field objectives."""
    namespace = _namespace(device)

    def real(x: Any, /) -> Array:
        return namespace.asarray(x, dtype=namespace.float64, device=device)

    def run(case: str, bounds: tuple[float, float] | None, sign: int, /) -> None:
        fixed = int(bounds is not None)
        centers = real([[0, 0], [-3.2, 0], [3.2, 0]] if fixed else [[-2.5, 0], [2.5, 0]])
        target = None if fixed else real([[0.5, 2.5]])
        k, alpha = real(1 if fixed else 4), real(1)
        direction = real([1, 0])
        incident = plane_wave(k, direction)
        incident_grad = plane_wave_grad(k, direction)

        def objective(
            order: int, /
        ) -> Callable[[NystromInterpolant, Shape], tuple[Array, list[FieldTerm]]]:
            angles = None
            if bounds is not None:
                start, stop = bounds
                indices = namespace.arange(2 * order - 1, dtype=k.dtype, device=device)
                angles = start + (stop - start) * (
                    indices + (0 if stop - start == tau else 0.5)
                ) / len(indices)

            def evaluate(
                density: NystromInterpolant, shape: Shape, /
            ) -> tuple[Array, list[FieldTerm]]:
                return field_objective(
                    density,
                    shape=shape,
                    target=target,
                    weight_target=sign,
                    far_angles=angles,
                    incident_field=incident,
                    k=k,
                    alpha=alpha,
                    eta=k,
                    n_quad=order,
                )

            return evaluate

        reference = objective(n_reference)
        constraints = FourierGeometryConstraints(
            design_disk_radius=2.5,
            minimum_clearance=0.25,
            minimum_chord_ratio=0.3,
            scalar_profile_lower_bound=0.2,
            scalar_profile_upper_bound=2,
        )
        options = FourierOptimizationOptions(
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
        for family in ShapeFamily:
            start = perf_counter()
            coeffs, history, solves = optimize_fourier_shapes(
                centers,
                family=family,
                objective=objective(n),
                incident_field=incident,
                incident_gradient=incident_grad,
                k=k,
                alpha=alpha,
                eta=k,
                n_solve=n,
                n_quad=n,
                n_modes=n_modes,
                n_steps=n_steps,
                alpha_reg=0.1,
                k_reg=3,
                target_points=target,
                constraints=constraints,
                options=options,
                n_fixed=fixed,
            )
            seconds = perf_counter() - start
            shape = FourierShape(coeffs)
            density = scattering_dirichlet(
                k=k, shape=shape, incident_field=incident, alpha=alpha, eta=k, n=n_reference
            )
            print(
                json.dumps({
                    "case": case,
                    "family": family,
                    "n": n,
                    "n_modes": n_modes,
                    "n_reference": n_reference,
                    "n_steps": n_steps,
                    "device": str(device),
                    "centers": namespace.asarray(centers, device="cpu").tolist(),
                    "target": None
                    if target is None
                    else namespace.asarray(target, device="cpu").tolist(),
                    "bounds": bounds,
                    "intensity_history": [sign * loss for loss in history],
                    "reference_intensity": sign * float(reference(density, shape)[0]),
                    "forward_solves": solves,
                    "seconds": seconds,
                    "coefficients": namespace.asarray(coeffs, device="cpu").tolist(),
                }),
                flush=True,
            )

    run("point-min", None, 1)
    run("point-max", None, -1)
    run("full", (0, tau), 1)
    run("sector", (-pi / 4, pi / 4), 1)


@app.command()
def plot_accuracy(*, path: pathlib.Path | None = None, verbose: bool = False) -> None:
    """
    Plot studies under a directory, or all studies in accuracy/.

    Parameters
    ----------
    path : pathlib.Path or None
        Directory to search; defaults to accuracy/.
    verbose : bool
        Enable debug logging.

    """
    root = path if path is not None else pathlib.Path("accuracy")
    paths = [file.parent for file in root.rglob("accuracy.json")]
    if not paths:
        LOG.warning("No accuracy studies found.")
        return
    for directory in paths:
        example_accuracy_plot(directory)
        LOG.info("Plotted %s", directory)


_JSON_FILES = ("optimization_history.json", "optimized_shape.json", "optimized_near_field.json")


@app.command()
def plot_optimize(*, path: pathlib.Path | None = None, verbose: bool = False) -> None:
    """
    Plot unplotted optimization comparisons under a directory.

    Parameters
    ----------
    path : pathlib.Path or None
        Directory to search; defaults to optimization/.
    verbose : bool
        Enable debug logging.

    """
    root = path if path is not None else pathlib.Path("optimization")
    if not root.is_dir():
        LOG.warning("No optimization directory found: %s", root)
        return
    groups = set()
    for file in root.rglob("optimization_history.json"):
        group = file.parent
        if group.name.startswith("n_modes_"):
            group = group.parent
        if group.name.startswith("alpha_reg_"):
            group = group.parent
        groups.add(group)
    for group in sorted(groups):
        if all(
            (group / name).is_file()
            for name in (
                "optimized_shape.svg",
                "optimized_coefficients.svg",
                "optimization_history.svg",
                "optimized_total_field.svg",
            )
        ):
            continue
        cases = [
            file.parent
            for file in group.rglob("optimization_history.json")
            if file.parent == group
            or file.parent.parent == group
            or file.parent.parent.parent == group
        ]
        if any(not all((case / name).is_file() for name in _JSON_FILES) for case in cases):
            LOG.warning("Incomplete optimization data in %s", group)
            continue
        example_optimization_plot(group)
        LOG.info("Plotted %s", group)


def main() -> None:
    """Configure logging and run the selected command."""
    command, bound, _ = app.parse_args()
    basicConfig(
        level=DEBUG if bound.arguments.get("verbose", False) else INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True)],
    )
    command(*bound.args, **bound.kwargs)
