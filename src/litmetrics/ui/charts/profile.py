"""Charts of the Profile page. Every builder receives data already aggregated (counts, bins, a
capped list of points), never a whole column (R-V2 in docs/performance.md).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from litmetrics.ui.charts.colors import ChartColors, with_alpha
from litmetrics.ui.charts.parts import (
    ENTRY,
    NO_OUTLINE,
    axis,
    bin_axis,
    color_scale,
    grid,
    hovered_cell,
    outlier_dots,
)

# Line type of the marks, by name; others are solid.
_MARK_LINES = {"Median": "solid", "Mean": "dashed"}
# Opacity of the box fill of the boxplot, over the page background.
_BOX_FILL_OPACITY = 0.35


@dataclass(frozen=True)
class Mark:
    """Vertical line on a chart at a notable value, such as the median.

    Attributes:
        name: Short name shown on the line ("Median").
        position: Bar index (histogram) or value (boxplot) where the line goes.
        text: The value, already formatted, shown next to the name.
    """

    name: str
    position: float
    text: str


def heatmap_options(matrix: pd.DataFrame, colors: ChartColors) -> dict[str, Any]:
    """Heatmap of a square correlation matrix. Undefined cells are left empty."""
    labels = [str(c) for c in matrix.columns]
    values = matrix.to_numpy(dtype=float)
    data = [
        [j, i, round(float(values[i, j]), 2)]
        for i in range(len(labels))
        for j in range(len(labels))
        if not np.isnan(values[i, j])
    ]
    return {
        "tooltip": {"position": "top"},
        "grid": {"top": 10, "left": 10, "right": 80, "bottom": 10, "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"rotate": 45, "interval": 0},
            "splitArea": {"show": True},
        },
        # inverse: the first column is drawn at the top, as in a table.
        "yAxis": {
            "type": "category",
            "data": labels,
            "inverse": True,
            "axisLabel": {"interval": 0},
            "splitArea": {"show": True},
        },
        "visualMap": color_scale(-1, 1, list(colors.diverging), right=0, top="center"),
        "series": [
            {
                "type": "heatmap",
                "data": data,
                # Smaller numbers as the cells get smaller, so they still fit.
                "label": {"show": True, "fontSize": heatmap_label_size(len(labels))},
                "emphasis": hovered_cell(colors),
            }
        ],
    }


def heatmap_label_size(n_columns: int) -> int:
    """Font size (px) of the numbers in the cells of a heatmap of ``n_columns`` columns.

    "-0.12" at 12 px is about 30 px wide, at 9 px about 22 px: wide enough cells at the
    page widths the heatmap is shown at (full width from ``heatmap_full_width_columns``).
    """
    if n_columns <= 8:
        return 12
    if n_columns <= 16:
        return 10
    return 9


def heatmap_height(n_columns: int) -> str:
    """Height that keeps the heatmap cells readable."""
    return f"{max(320, 28 * n_columns + 140)}px"


def bar_options(
    labels: list[str], values: list[float], colors: ChartColors, unit: str = ""
) -> dict[str, Any]:
    """Vertical bar chart, one bar per label. ``unit`` is appended to the values ("%")."""
    return {
        "tooltip": {"trigger": "axis"},
        "grid": {"top": 16, "left": 8, "right": 16, "bottom": 8, "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": labels,
            # Long names are cut with "…"; the tooltip shows them in full.
            "axisLabel": {
                "interval": 0,
                "rotate": 30 if len(labels) > 6 else 0,
                "width": 90,
                "overflow": "truncate",
            },
        },
        "yAxis": axis("value", "{value}" + unit),
        "series": [{"type": "bar", "data": values, "itemStyle": {"color": colors.accent}}],
    }


def histogram_options(
    labels: list[str],
    counts: list[int],
    colors: ChartColors,
    show_labels: bool = False,
    marks: list[Mark] | None = None,
) -> dict[str, Any]:
    """Vertical bars from precomputed counts: a histogram, or one bar per value.

    Bin labels ("12.5 to 15") are too long for the axis, so they are only shown in the tooltip
    unless ``show_labels`` (one bar per value, short labels).

    Args:
        marks: Lines to draw over the bars, such as the median. ``Mark.position`` is the index
            of the bar the value falls in (``columns.bar_index``).
    """
    marks = marks or []
    series: dict[str, Any] = {
        "name": "Rows",
        "type": "bar",
        "data": counts,
        "barCategoryGap": "6%",
        "itemStyle": {
            "color": _vertical_gradient(colors.accent_light, colors.accent),
            "borderRadius": [4, 4, 0, 0],
        },
        "emphasis": {"itemStyle": {"color": colors.highlight}},
        **ENTRY,
    }
    if marks:
        series["markLine"] = _mark_lines([labels[int(m.position)] for m in marks], marks, colors)
    return {
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}<br/><b>{c}</b> rows",
        },
        "grid": {**grid(), "top": 16 + 16 * len(marks)},
        "xAxis": bin_axis(labels, show_labels=show_labels),
        "yAxis": axis("value", minInterval=1),
        "series": [series],
    }


def hbar_options(labels: list[str], counts: list[int], colors: ChartColors) -> dict[str, Any]:
    """Horizontal bars with the count at their end, the first label on top."""
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": grid(),
        "xAxis": axis("value", minInterval=1),
        "yAxis": {"type": "category", "data": labels[::-1]},
        "series": [
            {
                "name": "Rows",
                "type": "bar",
                "data": counts[::-1],
                "itemStyle": {"color": colors.accent, "borderRadius": [0, 4, 4, 0]},
                "label": {
                    "show": True,
                    "position": "right",
                    "color": colors.emphasis,
                    **NO_OUTLINE,
                },
            }
        ],
    }


def hbar_height(n_bars: int) -> str:
    """Height that gives each horizontal bar room for its label."""
    return f"{40 + 24 * n_bars}px"


def boxplot_options(
    name: str,
    box: tuple[float, float, float, float, float],
    outliers: list[float],
    data_range: tuple[float, float],
    zoom_ratio: float,
    colors: ChartColors,
    marks: list[Mark] | None = None,
) -> dict[str, Any]:
    """Horizontal boxplot from precomputed statistics, with outliers as dots.

    Args:
        box: Lower whisker, Q1, median, Q3 and upper whisker.
        outliers: Values drawn as dots (already capped by the caller).
        data_range: Lowest and highest value of the column, outliers included.
        zoom_ratio: If the data spans more than this many times the whiskers, the chart opens
            zoomed on the box, with a slider to reach the farthest outliers. Otherwise they
            squash the box into a line, and the box is what most users look at first.
        marks: Lines over the box, such as the median and the mean (``Mark.position`` is the
            value), styled as in ``histogram_options``.
    """
    marks = [m for m in marks or [] if pd.notna(m.position)]
    margins = grid()
    body: dict[str, Any] = {
        "name": name,
        "type": "boxplot",
        "data": [list(box)],
        "boxWidth": [50, 90],
        "itemStyle": {
            "color": _vertical_gradient(
                colors.accent_light, colors.accent, opacity=_BOX_FILL_OPACITY
            ),
            "borderColor": colors.accent,
            "borderWidth": 2,
        },
        "emphasis": {"itemStyle": {"borderColor": colors.highlight, "borderWidth": 3}},
        **ENTRY,
    }
    if marks:
        body["markLine"] = _mark_lines([float(m.position) for m in marks], marks, colors)
        margins["top"] = 16 + 16 * len(marks)
    dots = outlier_dots([[v, 0] for v in outliers], colors, size=9)
    option: dict[str, Any] = {
        "tooltip": {"trigger": "item"},
        "grid": margins,
        "xAxis": axis("value", scale=True),
        "yAxis": {
            "type": "category",
            "data": [name],
            "axisLabel": {"show": False},
            "axisTick": {"show": False},
        },
        "series": [body, dots | {"emphasis": {"scale": 1.6, "itemStyle": {"opacity": 1}}}],
    }
    span, (low, high) = box[-1] - box[0], data_range
    if span > 0 and (high - low) > zoom_ratio * span:
        option["dataZoom"] = _zoom_on(box[0] - span * 0.15, box[-1] + span * 0.15)
        margins["bottom"] = 36
    return option


def _zoom_on(start: float, end: float) -> list[dict[str, Any]]:
    """Zoom that opens on ``start`` to ``end`` of the x axis: mouse wheel, and a slider below."""
    window = {"xAxisIndex": 0, "filterMode": "none", "startValue": start, "endValue": end}
    return [{"type": "inside", **window}, {"type": "slider", "height": 18, "bottom": 4, **window}]


def _mark_lines(positions: list[Any], marks: list[Mark], colors: ChartColors) -> dict[str, Any]:
    """``markLine`` with one vertical line per mark at ``positions`` (axis values).

    Labels are stacked, so two marks at the same place do not overlap.
    """
    return {
        "silent": True,
        "symbol": "none",
        "data": [
            {
                "xAxis": position,
                "lineStyle": {"color": color, "width": 2, "type": line},
                "label": {
                    "formatter": f"{mark.name} {mark.text}",
                    "color": color,
                    "fontWeight": "bold",
                    "distance": [0, 4 + 16 * i],
                },
            }
            for i, (position, mark) in enumerate(zip(positions, marks, strict=True))
            for color, line in [_mark_style(mark.name, colors)]
        ],
    }


def _mark_style(name: str, colors: ChartColors) -> tuple[str, str]:
    """Color and line type of the mark called ``name``."""
    color = {"Median": colors.median, "Mean": colors.mean}.get(name, colors.highlight)
    return color, _MARK_LINES.get(name, "solid")


def _vertical_gradient(top: str, bottom: str, opacity: float = 1.0) -> dict[str, Any]:
    """ECharts linear gradient from ``top`` to ``bottom``, as plain JSON (no JavaScript)."""
    return {
        "type": "linear",
        "x": 0,
        "y": 0,
        "x2": 0,
        "y2": 1,
        "colorStops": [
            {"offset": 0, "color": with_alpha(top, opacity)},
            {"offset": 1, "color": with_alpha(bottom, opacity)},
        ],
    }
