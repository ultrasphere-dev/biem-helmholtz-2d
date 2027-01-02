import pathlib
from datetime import datetime
from logging import DEBUG, INFO, basicConfig, getLogger
from math import tau
from typing import Annotated, Any, Literal, Self

import array_api_compat.numpy as xp
from cyclopts import App, Parameter
from rich.logging import RichHandler

from biem_helmholtz_2d.optimization._accuracy import example_accuracy, example_accuracy_plot
from biem_helmholtz_2d.optimization._example import (
    evaluate_cloak,
    example_optimization,
    example_optimization_plot,
    plot_eval_cloak,
    plot_near_fields,
)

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
    objective: Literal["point", "cloaking", "cloak16"],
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
            "target": [[0.0, 1.5]],
            "desired_total_field": 0,
            "n_solve": 256,
            "mode_counts": (3, 6, 9, 12),
            "r_min": 0.1,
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
            "r_min": 0.1,
        }
    elif objective == "cloak16":
        n_targets = 48
        i = namespace.arange(n_targets, dtype=namespace.float64, device=device)
        radius = namespace.sqrt((i + 0.5) / n_targets)
        angle = i * namespace.pi * (3 - 5**0.5)
        ring_in = [
            [2.3 * float(xp.cos(tau * j / 8)), 2.3 * float(xp.sin(tau * j / 8))] for j in range(8)
        ]
        ring_out = [
            [3.45 * float(xp.cos(tau * (j + 0.5) / 8)), 3.45 * float(xp.sin(tau * (j + 0.5) / 8))]
            for j in range(8)
        ]
        config = {
            "centers": ring_in + ring_out,
            "k": 2.5,
            "alpha": 1,
            "eta": 1,
            "target": namespace.stack(
                [radius * namespace.cos(angle), radius * namespace.sin(angle)], axis=-1
            ),
            "desired_total_field": 0,
            "n_solve": 48,
            "mode_counts": (5, 10, 15, 20),
            "initial_radius": 0.38,
            "r_min": 0.16,
            "r_max": 1.4,
        }
    else:
        raise ValueError(f"unknown objective: {objective}")
    config["centers"] = namespace.asarray(config["centers"], dtype=namespace.float64, device=device)
    config["target"] = namespace.asarray(
        target.values if target is not None else config["target"],
        dtype=namespace.float64,
        device=device,
    )
    if far_angles is None and objective in ("cloaking", "cloak16"):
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
    objective: Literal["point", "cloaking", "cloak16"] = "point",
    target: Points | None = None,
    weight_target: float = 1.0,
    far_angles: tuple[float, ...] | None = None,
    device: Device = _DEFAULT_DEVICE,
    n_quad: int | None = None,
    n_steps: int = 25,
    alpha_regs: tuple[float, ...] | None = None,
    mode_counts: tuple[int, ...] | None = None,
    move_centers: bool = False,
    free_radius: bool = False,
    r_min: float | None = None,
    k_interior: float | None = None,
    transmission_lambda: float = 1.0,
    barzilai_borwein: bool = False,
    lbfgs: bool = False,
    save_near_field: bool = True,
    out: pathlib.Path | None = None,
    verbose: bool = False,
) -> None:
    """
    Compare optimization results with/without Hilbertian regularization.

    Parameters
    ----------
    objective : Literal["point", "cloaking", "cloak16"]
        Point-field, 4-body cloaking, or 16-body two-ring cloaking preset.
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
    n_steps : int
        Number of optimization iterations per run.
    alpha_regs : tuple[float, ...] or None
        Sobolev regularization parameters to sweep.
    mode_counts : tuple[int, ...] or None
        Maximum Fourier degrees ``N`` to sweep; defaults depend on the objective.
    move_centers : bool
        Allow scatterer centers to move within disk-clearance bounds.
    free_radius : bool
        Allow each scatterer's mean radius to vary within positivity bounds.
    r_min : float or None
        Strict positive lower bound on each radial profile; defaults depend on the objective.
    k_interior : float or None
        Interior wavenumber for transmission scattering; None uses Dirichlet.
    transmission_lambda : float
        Flux ratio parameter for transmission scattering.
    barzilai_borwein : bool
        Use Barzilai-Borwein spectral step sizes with non-monotone line search.
    lbfgs : bool
        Use W-metric projected L-BFGS with Riesz fallback on active bounds.
    save_near_field : bool
        Save cloak-only near-field and shape JSONs at the final step.
    out : pathlib.Path or None
        Output study directory; defaults to ``optimization/<timestamp>``.
    verbose : bool
        Enable debug logging.

    """
    path = (
        out
        if out is not None
        else pathlib.Path(f"optimization/{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    )
    config = _configuration(objective, device=device, target=target, far_angles=far_angles)
    if r_min is not None:
        config["r_min"] = r_min
    n_solve = config.pop("n_solve")
    modes = mode_counts if mode_counts is not None else config.pop("mode_counts")
    config.pop("mode_counts", None)
    alphas = (
        alpha_regs
        if alpha_regs is not None
        else (
            (0, 1e-3, 1e-2, 1e-1)
            if objective == "cloak16"
            else (
                (0.0, 1.0 / 9**2, 1.0 / 6**2, 1.0 / 3**2)
                if objective == "point"
                else (0, 1e-2, 1e-1, 1)
            )
        )
    )
    for alpha_reg in alphas:
        for n_modes in modes:
            example_optimization(
                **config,
                n=n_solve,
                n_quad=n_quad,
                n_modes=n_modes,
                n_steps=n_steps,
                weight_target=weight_target,
                alpha_reg=alpha_reg,
                move_centers=move_centers,
                free_radius=free_radius,
                k_interior=k_interior,
                transmission_lambda=transmission_lambda,
                barzilai_borwein=barzilai_borwein,
                lbfgs=lbfgs,
                save_near_field=save_near_field,
                path=path / f"alpha_reg_{alpha_reg:g}" / f"n_modes_{n_modes}",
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
    config.pop("r_min", None)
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


@app.command()
def plot_optimize(
    *,
    path: pathlib.Path | None = None,
    overwrite: bool = False,
    max_cols: int = 2,
    per_scatterer: bool = False,
    verbose: bool = False,
) -> None:
    """
    Plot optimization comparisons under a directory.

    Parameters
    ----------
    path : pathlib.Path or None
        Directory to search; defaults to optimization/.
    overwrite : bool
        Regenerate existing SVG figures.
    max_cols : int
        Maximum number of subplot columns per figure.
    per_scatterer : bool
        Also save per-scatterer Fourier coefficient plots.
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
        example_optimization_plot(
            group, overwrite=overwrite, max_cols=max_cols, per_scatterer=per_scatterer
        )
        LOG.info("Plotted %s", group)


@app.command()
def eval_cloak(
    *,
    path: pathlib.Path,
    n_objects: int = 50,
    n_ref: int = 72,
    seed: int = 0,
    object_index: int = 0,
    grid_n: int = 200,
    extent: float = 5.5,
    overwrite: bool = False,
    verbose: bool = False,
) -> None:
    """
    Evaluate optimized transmission cloak(s) on random hidden objects inside the unit disk.

    Parameters
    ----------
    path : pathlib.Path
        Single run directory or parent directory containing ``optimization_history.json``.
    n_objects : int
        Number of random smooth hidden objects to evaluate.
    n_ref : int
        Reference Nyström quadrature order.
    seed : int
        RNG seed for hidden-object generation.
    object_index : int
        Index of the hidden object used for near-field grid evaluation.
    grid_n : int
        Grid resolution along each axis for wavefield evaluation.
    extent : float
        Half-width of the square plotting domain ``[-extent, extent]^2``.
    overwrite : bool
        Recompute even if ``summary.json`` and ``blind_eval_fields.npz`` already exist.
    verbose : bool
        Enable debug logging.

    """
    evaluate_cloak(
        path,
        n_objects=n_objects,
        n_ref=n_ref,
        seed=seed,
        object_index=object_index,
        grid_n=grid_n,
        extent=extent,
        overwrite=overwrite,
    )
    LOG.info("Evaluated cloak(s) under %s", path)


@app.command(name="plot-eval-cloak")
def plot_eval_cloak_cmd(
    paths: tuple[pathlib.Path, ...],
    *,
    out: pathlib.Path | None = None,
    labels: tuple[str, ...] | None = None,
    reevaluate_shared: bool = True,
    fig_width: float | None = None,
    font_size: float | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    verbose: bool = False,
) -> None:
    """
    Plot standalone wavefields, shapes, convergence, and blind-evaluation distributions.

    Parameters
    ----------
    paths : tuple[pathlib.Path, ...]
        One or more evaluated cloak run directories.
    out : pathlib.Path or None
        Output directory for standalone figures.
    labels : tuple[str, ...] or None
        Optional custom legend/title labels matching ``paths``.
    reevaluate_shared : bool
        When comparing multiple runs with different saved hidden objects, re-evaluate
        other cloaks on the first run's hidden object so wavefields match.
    fig_width : float or None
        Optional target figure width in inches for wavefield plots.
    font_size : float or None
        Optional base font size in points for wavefield plots.
    xlim : tuple[float, float] or None
        Optional x-axis limits for wavefield plots.
    ylim : tuple[float, float] or None
        Optional y-axis limits for wavefield plots.
    verbose : bool
        Enable debug logging.

    """
    plot_eval_cloak(
        paths,
        out=out,
        labels=labels,
        reevaluate_shared=reevaluate_shared,
        fig_width=fig_width,
        font_size=font_size,
        xlim=xlim,
        ylim=ylim,
    )
    LOG.info("Plotted cloak evaluation figures to %s", out or paths[0] / "plots")


@app.command(name="plot-near-field")
def plot_near_field_cmd(
    paths: tuple[pathlib.Path, ...],
    *,
    out: pathlib.Path | None = None,
    field: Literal["utot", "uscat", "uin"] = "utot",
    component: Literal["re", "im", "abs"] = "re",
    shared_scale: bool = True,
    show_title: bool = False,
    fmt: Literal["png", "svg"] = "png",
    dpi: int = 200,
    fig_width: float | None = None,
    font_size: float | None = None,
    verbose: bool = False,
) -> None:
    """
    Extract and plot standalone near-field wavefields from optimization run directories.

    Parameters
    ----------
    paths : tuple[pathlib.Path, ...]
        One or more optimization run directories containing ``optimized_near_field.json``.
    out : pathlib.Path or None
        Output directory for standalone figures.
    field : {"utot", "uscat", "uin"}
        Wavefield to plot: total (``utot``), scattered (``uscat``), or incident (``uin``).
    component : {"re", "im", "abs"}
        Component to plot: real part, imaginary part, or magnitude.
    shared_scale : bool
        Use a shared color scale across all ``paths``.
    show_title : bool
        Display ``alpha`` and ``N`` in each figure title.
    fmt : {"png", "svg"}
        Output file format.
    dpi : int
        Resolution in dots per inch (used for raster formats).
    fig_width : float or None
        Optional target figure width in inches (useful for exact print scaling).
    font_size : float or None
        Optional base font size in points for axis labels and ticks.
    verbose : bool
        Enable debug logging.

    """
    saved = plot_near_fields(
        paths,
        out=out,
        field=field,
        component=component,
        shared_scale=shared_scale,
        show_title=show_title,
        fmt=fmt,
        dpi=dpi,
        fig_width=fig_width,
        font_size=font_size,
    )
    for destination in saved:
        LOG.info("Saved near-field figure to %s", destination)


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
