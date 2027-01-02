import json
from itertools import combinations
from math import dist
from pathlib import Path
from typing import Literal

import pytest
from cyclopts.exceptions import CycloptsError

from biem_helmholtz_2d.cli import Device, _configuration, app, torch_xp


def invoke(args: list[str]) -> None:
    app(args, exit_on_error=False, print_error=False, result_action="return_value")


def test_help(capsys: pytest.CaptureFixture[str]) -> None:
    """The help message includes the CLI name and commands."""
    invoke(["--help"])
    output = capsys.readouterr().out
    assert "biem-helmholtz-2d" in output
    assert "accuracy" in output
    assert "plot-accuracy" in output
    assert "plot-optimize" in output
    expected_device = "cuda" if torch_xp is not None and torch_xp.cuda.is_available() else "cpu"
    for name in ("accuracy", "optimize"):
        _, bound, _ = app.parse_args([name], exit_on_error=False, print_error=False)
        bound.apply_defaults()
        assert bound.arguments["device"] == expected_device


@pytest.mark.parametrize(
    "args",
    [
        ["--n-solve", "3", "4"],
        ["--n-quad", "3", "--n-quad", "4"],
        ["--n-quad", "3,,4"],
        ["--n-solve", "0,2"],
    ],
)
def test_invalid_quadrature_lists(args: list[str]) -> None:
    with pytest.raises(CycloptsError):
        invoke(["accuracy", *args])


@pytest.mark.parametrize(
    ("objective", "custom_target"), [("point", False), ("cloaking", False), ("cloaking", True)]
)
def test_accuracy_and_plot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    objective: Literal["point", "cloaking"],
    custom_target: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    args = [
        "accuracy",
        "--objective",
        objective,
        "--n-solve",
        "3,4",
        "--n-quad",
        "3,5",
        "--n-reference",
        "8",
    ]
    if custom_target:
        args += [
            "--target",
            "0,0.1,0,0.6,0.3,0.5",
            "--weight-target",
            "0.7",
            "--far-angles",
            "-0.5",
            "--far-angles",
            "0.5",
        ]
    invoke(args)
    files = list((tmp_path / "accuracy").rglob("accuracy.json"))
    assert len(files) == 1
    directory = files[0].parent
    data = json.loads(files[0].read_text())
    assert data["settings"]["n_reference"] == 8
    assert data["settings"]["n_solve"] == [3, 4]
    assert data["settings"]["n_quad"] == [3, 5]
    defaults = _configuration(objective, device=Device("cpu"), target=None)
    assert data["settings"]["centers"] == defaults["centers"].tolist()
    assert all(
        len(coefficients) == max(defaults["mode_counts"])
        for coefficients in data["settings"]["coefficients"]
    )
    expected_target = (
        [[0, 0.1], [0, 0.6], [0.3, 0.5]] if custom_target else defaults["target"].tolist()
    )
    assert len(data["settings"]["target"]) == len(expected_target)
    for actual, expected in zip(data["settings"]["target"], expected_target, strict=True):
        assert actual == pytest.approx(expected, abs=1e-14)
    assert data["settings"]["weight_target"] == pytest.approx(0.7 if custom_target else 1)
    expected_angles = [-0.5, 0.5] if custom_target else defaults["far_angles"]
    assert data["settings"]["far_angles"] == (
        None if expected_angles is None else list(expected_angles)
    )
    assert data["total_field"]["extent"] == pytest.approx(
        [-5, 5, -3, 3] if objective == "point" else [-5.7, 5.7, -6.2, 6.2]
    )
    assert len(data["central_difference"]["steps"]) == 7
    assert len(data["central_difference"]["values"]) == 7
    assert all(len(values) == 2 for values in data["central_difference"]["values"])
    figures = ["scattered_field.svg", "total_field.svg"] + [
        f"{case}/{name}.svg"
        for case in ("highest_mode", "random")
        for name in ("central_difference", "shape_derivative")
    ]
    assert all((directory / name).is_file() for name in figures)
    invoke(["plot-accuracy", "--path", str(directory)])
    assert all((directory / name).is_file() for name in figures)
    scattered = (directory / "scattered_field.svg").read_text()
    assert "Quadrature parameter $n^*$ for scattered field" in scattered
    assert "Absolute difference from reference" in scattered
    assert "Real part of the total field" in (directory / "total_field.svg").read_text()
    central = (directory / "highest_mode" / "central_difference.svg").read_text()
    assert "Finite-difference step size" in central
    assert "Absolute difference from reference adjoint" in central


def test_configurations() -> None:
    point = _configuration("point", device=Device("cpu"), target=None)
    cloak = _configuration("cloaking", device=Device("cpu"), target=None)
    assert point["target"].tolist() == [[0.0, 1.5]]
    assert point["r_min"] == pytest.approx(0.1)
    assert cloak["r_min"] == pytest.approx(0.1)
    centers, targets = cloak["centers"], cloak["target"]
    assert len(centers) == 4 and len(targets) == 16
    assert min(dist(a, b) for a, b in combinations(centers, 2)) > 4
    assert min(dist(center, (0, 0)) for center in centers) > 3
    squared_radii = [float(target @ target) for target in targets]
    assert squared_radii == pytest.approx([(i + 0.5) / 16 for i in range(16)])


@pytest.mark.parametrize("objective", ["point", "cloaking"])
def test_optimize_objective_options(objective: str) -> None:
    _, bound, _ = app.parse_args(
        [
            "optimize",
            "--device",
            "cpu",
            "--objective",
            objective,
            "--target",
            "0,0.1,0,0.6",
            "--weight-target",
            "0.7",
            "--n-quad",
            "17",
            "--r-min",
            "0.15",
        ],
        exit_on_error=False,
        print_error=False,
    )
    assert bound.arguments["objective"] == objective
    assert bound.arguments["target"].values == [[0, 0.1], [0, 0.6]]
    assert bound.arguments["weight_target"] == pytest.approx(0.7)
    assert bound.arguments["n_quad"] == 17
    assert bound.arguments["r_min"] == pytest.approx(0.15)


def test_invalid_target() -> None:
    with pytest.raises(CycloptsError):
        invoke(["accuracy", "--target", "0,1,2"])


def test_plot_near_field(tmp_path: Path) -> None:
    run_a = tmp_path / "alpha_reg_0" / "n_modes_3"
    run_b = tmp_path / "alpha_reg_0.0277778" / "n_modes_3"
    for run_dir, alpha_reg, scale in ((run_a, 0.0, 1.0), (run_b, 1.0 / 36.0, 0.5)):
        run_dir.mkdir(parents=True)
        history = {
            "alpha_reg": alpha_reg,
            "n_modes": 3,
            "target": [[0.0, 1.5]],
            "final_parameters": {
                "center": [[-2.5, 0.0], [2.5, 0.0]],
                "cos_coefs": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                "sin_coefs": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            },
        }
        (run_dir / "optimization_history.json").write_text(json.dumps(history))
        grid = [[scale, -scale], [0.0, scale]]
        field_block = {
            "re": {"data": grid, "extent": [-5.0, 5.0, -3.0, 3.0], "vmin": -scale, "vmax": scale},
            "im": {"data": grid, "extent": [-5.0, 5.0, -3.0, 3.0], "vmin": -scale, "vmax": scale},
            "abs": {
                "data": [[abs(v) for v in row] for row in grid],
                "extent": [-5.0, 5.0, -3.0, 3.0],
                "vmin": 0.0,
                "vmax": scale,
            },
        }
        (run_dir / "optimized_near_field.json").write_text(
            json.dumps({"uin": field_block, "uscat": field_block, "utot": field_block})
        )

    out_dir = tmp_path / "extracted"
    invoke([
        "plot-near-field",
        str(run_a),
        str(run_b),
        "--field",
        "uscat",
        "--component",
        "re",
        "--out",
        str(out_dir),
        "--fmt",
        "png",
    ])
    assert (out_dir / "alpha_reg_0_n_modes_3_uscat_re.png").is_file()
    assert (out_dir / "alpha_reg_0.0277778_n_modes_3_uscat_re.png").is_file()
