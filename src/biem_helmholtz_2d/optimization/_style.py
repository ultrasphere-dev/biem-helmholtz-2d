"""Color-barrier-free (Okabe--Ito / CUD) plotting styles."""

from __future__ import annotations

from typing import Any

# Okabe-Ito Color Universal Design (CUD) palette, extended with neutral gray
# for 8-series convergence plots.
CUD_COLORS: tuple[str, ...] = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#000000",  # black
    "#7F7F7F",  # neutral gray
)

# Classic 4-series linestyles ordered strictly from densest to sparsest.
CUD_LINESTYLES_4: tuple[str, ...] = (
    "-",
    "--",
    "-.",
    ":",
)

# Extended 8-series linestyles ordered strictly from densest to sparsest.
CUD_LINESTYLES_8: tuple[str | tuple[int, tuple[int, ...]], ...] = (
    "-",
    (0, (8, 2)),
    "--",
    "-.",
    (0, (5, 2, 1, 2, 1, 2)),
    (0, (2.5, 2)),
    ":",
    (0, (1, 2.5)),
)

CUD_MARKERS: tuple[str, ...] = (
    "o",
    "s",
    "^",
    "D",
    "v",
    "P",
    "X",
    "*",
)

CUD_HATCHES: tuple[str, ...] = (
    "///",
    "\\\\\\",
    "xxx",
    "...",
)


def cud_line_style(
    index: int,
    /,
    *,
    total: int | None = None,
    sparse_first: bool = False,
    with_marker: bool = True,
) -> dict[str, Any]:
    """
    Return colorblind-safe color, linestyle, zorder, and optional marker kwargs.

    When ``sparse_first`` is True (for ascending resolution/degree parameters
    such as Fourier degree ``N`` or solve parameter ``n``), smaller indices
    receive sparser linestyles. Sparser linestyles always receive a higher
    ``zorder`` so they remain visible on top of denser lines.
    """
    styles = CUD_LINESTYLES_4 if total is not None and total <= 4 else CUD_LINESTYLES_8
    if sparse_first and total is not None:
        density_rank = max(0, total - 1 - index)
    else:
        density_rank = index
    style: dict[str, Any] = {
        "color": CUD_COLORS[index % len(CUD_COLORS)],
        "linestyle": styles[density_rank % len(styles)],
        "zorder": 2 + density_rank,
    }
    if with_marker:
        style["marker"] = CUD_MARKERS[index % len(CUD_MARKERS)]
    return style
