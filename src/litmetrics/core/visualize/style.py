"""How a chart looks, as data: ``StyleSpec``, which chart kinds each option changes, and its JSON
form. Nothing here draws: ``ui/charts/builder.py`` turns it into an ECharts option.

Only what a person decides is a style option. The rest follows from the data: the heatmap scale
is diverging when its values cross zero, axes are always named, the legend goes on top, and
animation is off when there are many elements (R-V6).
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal, get_args

from litmetrics.core import jsondata
from litmetrics.core.visualize.spec import ChartKind

# How a color is written: what the color picker gives and the charts read.
_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")

type SortOrder = Literal["data", "desc", "asc", "label"]
type ChartSize = Literal["small", "medium", "large"]
# How the numbers of a value axis are written: "full" (1,250,000) or "compact" (1.25M).
type AxisFormat = Literal["full", "compact"]

# Height (px) of each chart size.
HEIGHTS: dict[ChartSize, int] = {"small": 340, "medium": 460, "large": 640}
# Most decimals a value label can be rounded to.
MAX_DECIMALS = 6


@dataclass(frozen=True)
class StyleSpec:
    """How a chart looks. Never part of a cache key (R-V3).

    Attributes:
        title: Title over the chart; empty for none.
        palette: Series colors, in order, resolved by the page from ``palette_name`` and
            ``color`` for the active theme. Never saved: it changes with light and dark mode.
        palette_name: Palette chosen (a key of ``palettes``).
        color: Color picked for a chart of one series, replacing the first of the palette;
            None to keep the palette.
        legend: Show the legend (on top). Only drawn with more than one series, or for a pie.
        labels: Values written on bars, slices, points and cells.
        label_decimals: Decimals the values written on bars, points and cells are rounded to
            (0 to ``MAX_DECIMALS``); whole numbers never get trailing zeros.
        axis_format: Numbers of the value axes (and of the heatmap scale) in full with
            thousands separators, or compact (1.2K, 3.4M). Never in scientific notation.
        horizontal: Bars and boxes along the y axis.
        color_each: Boxplot: each box takes the next color of the palette, instead of all of
            them the first one.
        stack: Series of bars, lines and histograms stacked instead of side by side.
        sort: Order of the bars: as computed (most frequent first, or intervals in order), by
            value, or by label (numeric when every label is a number, natural otherwise).
        area: Lines filled down to the axis.
        connect_gaps: Lines go on across intervals or periods without a value, instead of
            stopping there.
        donut: Pie with a hole.
        symbol_size: Diameter (px) of the scatter points.
        opacity: Opacity of the scatter points.
        trend: Least squares line over the scatter.
        log_scale: Logarithmic value axis (zeros and negatives are not drawn).
        size: Height of the chart (``HEIGHTS``).
    """

    title: str = ""
    palette: tuple[str, ...] = ()
    palette_name: str = "Theme"
    color: str | None = None
    legend: bool = True
    labels: bool = False
    label_decimals: int = 2
    axis_format: AxisFormat = "full"
    horizontal: bool = False
    color_each: bool = False
    stack: bool = False
    sort: SortOrder = "data"
    area: bool = False
    connect_gaps: bool = False
    donut: bool = True
    symbol_size: int = 7
    opacity: float = 0.7
    trend: bool = True
    log_scale: bool = False
    size: ChartSize = "medium"

    @property
    def height(self) -> int:
        """Height of the chart in px."""
        return HEIGHTS[self.size]


_ALL = frozenset(ChartKind)
# Chart kinds each field of ``StyleSpec`` changes; the page only draws its widget for them, and
# a saved configuration only carries those of its kind. Fields not listed change every kind.
# Kinds of one series take a color; scatter points and boxes have no single value to label.
STYLE_KINDS: dict[str, frozenset[ChartKind]] = {
    "color": _ALL - {ChartKind.PIE, ChartKind.HEATMAP},
    "color_each": frozenset({ChartKind.BOXPLOT}),
    "horizontal": frozenset({ChartKind.BAR, ChartKind.BOXPLOT}),
    "stack": frozenset({ChartKind.BAR, ChartKind.LINE, ChartKind.HISTOGRAM}),
    "sort": frozenset({ChartKind.BAR}),
    "area": frozenset({ChartKind.LINE}),
    "connect_gaps": frozenset({ChartKind.LINE}),
    "donut": frozenset({ChartKind.PIE}),
    "symbol_size": frozenset({ChartKind.SCATTER}),
    "opacity": frozenset({ChartKind.SCATTER}),
    "trend": frozenset({ChartKind.SCATTER}),
    "labels": _ALL - {ChartKind.SCATTER, ChartKind.BOXPLOT},
    # A pie writes the share, already rounded to one decimal.
    "label_decimals": _ALL - {ChartKind.SCATTER, ChartKind.BOXPLOT, ChartKind.PIE},
    "axis_format": _ALL - {ChartKind.PIE},
    "log_scale": _ALL - {ChartKind.PIE},
}


def applies(field: str, kind: ChartKind) -> bool:
    """Whether the ``StyleSpec`` field ``field`` changes a chart of ``kind``."""
    return kind in STYLE_KINDS.get(field, _ALL)


# Fields of ``StyleSpec`` that are not saved: ``palette`` is derived from the theme.
_NOT_SAVED = frozenset({"palette"})
# Allowed values of the ``Literal`` fields, checked when a configuration is loaded.
_CHOICES: dict[str, tuple[str, ...]] = {
    "sort": get_args(SortOrder.__value__),
    "size": get_args(ChartSize.__value__),
    "axis_format": get_args(AxisFormat.__value__),
}


def style_to_dict(style: StyleSpec, kind: ChartKind, *, auto_title: str = "") -> dict[str, Any]:
    """``style`` as JSON values: only the fields that change a chart of ``kind``
    (``STYLE_KINDS``), without ``palette`` (the page rebuilds it from the theme).

    Args:
        style: The look to save.
        kind: Kind of the chart it is saved with. A "trend" or "donut" in the file of a line
            chart reads as an option the chart has and ignores.
        auto_title: The title the page writes when the person leaves it empty: saved as empty,
            so a loaded chart titles itself after its own columns.
    """
    out = {
        f.name: getattr(style, f.name)
        for f in fields(style)
        if f.name not in _NOT_SAVED and applies(f.name, kind)
    }
    if out["title"] == auto_title:
        out["title"] = ""
    return out


def style_from_dict(raw: Any) -> StyleSpec:
    """The ``StyleSpec`` that ``style_to_dict`` wrote. Unknown keys are ignored, missing ones
    take their default.

    Raises:
        ValueError: A value is not of the type of its field, or not one of its choices.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("The chart style must be an object.")
    saved = [f for f in fields(StyleSpec) if f.name not in _NOT_SAVED and f.name in raw]
    return StyleSpec(**{f.name: _checked(f.name, raw[f.name], f.default) for f in saved})


def _checked(name: str, value: Any, default: Any) -> Any:
    """``value`` if the field ``name``, whose default is ``default``, can take it.

    Raises:
        ValueError: It cannot.
    """
    label = f"style {name}"
    if name in _CHOICES:
        return jsondata.one_of(value, _CHOICES[name], label)
    if name == "label_decimals":
        # The browser rejects a fraction or more than 100 decimals: the chart goes blank.
        return jsondata.whole(value, label, 0, MAX_DECIMALS)
    if name == "color":
        # Any other text would reach the charts and the color picker, which only read
        # ``#rrggbb``.
        if value is not None and not _HEX_COLOR.fullmatch(jsondata.typed(value, str, label)):
            raise ValueError(f"{label!r} has a wrong value: {value!r}.")
        return value
    number = isinstance(default, (int, float)) and not isinstance(default, bool)
    return jsondata.typed(value, (int, float) if number else type(default), label)
