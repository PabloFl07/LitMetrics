"""Pieces of an ECharts option every builder uses: axes, margins, grid lines, outlier dots, the
color scale of a heatmap, JavaScript functions and the look laid under each chart.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from litmetrics.ui.charts.colors import ChartColors, ChartTheme

# Grid lines: a translucent gray that reads on a light and on a dark background, so it does not
# depend on the mode the page had when the chart was built.
SPLIT_LINE = {"type": "solid", "color": "rgba(128, 128, 128, 0.14)"}
# Text without the outline ECharts draws around labels outside a mark (bar ends). ECharts
# writes them in its own dark gray with a light stroke, and the "streamlit" theme does not
# recolor them: in dark mode only the stroke could be read and the letters looked hollow.
# Such labels get the text color of the theme (``ChartColors.emphasis``) instead.
NO_OUTLINE = {"textBorderWidth": 0, "textBorderColor": "transparent", "textShadowBlur": 0}
# Text of a tooltip on the color of the theme's buttons, which Streamlit writes in white too.
_ON_TOOLTIP = "#FFFFFF"
_TOOLTIP_EDGE = "rgba(255, 255, 255, 0.4)"
# Entry animation of the series of Profile and Compare.
ENTRY = {"animationDuration": 700, "animationEasing": "cubicOut"}


@dataclass(frozen=True)
class Js:
    """A JavaScript function for an ECharts option (a ``formatter``...).

    ``ui/echarts.py`` turns it into ``JsCode`` when the chart is drawn, so this module never
    imports ``streamlit_echarts``. In tests, ``json.dumps(option, default=lambda o: o.code)``.
    """

    code: str


def replace_js(value: Any, wrap: Callable[[str], Any]) -> Any:
    """Copy of ``value`` with every ``Js`` replaced by ``wrap(js.code)``; the rest is shared."""
    if isinstance(value, Js):
        return wrap(value.code)
    if isinstance(value, dict):
        return {k: replace_js(v, wrap) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [replace_js(v, wrap) for v in value]
    return value


def themed(option: dict[str, Any], theme: ChartTheme) -> dict[str, Any]:
    """``option`` with the look shared by every chart underneath: what the option sets wins.

    Text and background colors are left to the ``"streamlit"`` theme of ``st_echarts``, which
    follows light / dark mode in the browser as soon as the user switches.
    """
    defaults = {
        "color": list(theme.palette),
        "backgroundColor": "transparent",
        "textStyle": {"fontFamily": theme.font},
    }
    # Only when the chart has a tooltip: adding the key alone would turn one on.
    if isinstance(option.get("tooltip"), dict):
        defaults["tooltip"] = {"textStyle": {"fontFamily": theme.font}}
        # With several series the tooltip names each one by the dot of its color, and the first
        # color is that of this background: those keep the surface of the "streamlit" theme.
        if len(option.get("series", [])) == 1:
            defaults["tooltip"] = {
                "backgroundColor": theme.tooltip,
                # Tells it apart from a bar of its same color under it.
                "borderColor": _TOOLTIP_EDGE,
                "borderWidth": 1,
                "textStyle": {"fontFamily": theme.font, "color": _ON_TOOLTIP},
            }
    return _merge(defaults, option)


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """New dict with ``override`` on top of ``base``, merging nested dicts. Inputs untouched."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def grid() -> dict[str, Any]:
    """Tight margins; ``containLabel`` keeps the axis labels inside the chart."""
    return {"left": 8, "right": 16, "top": 16, "bottom": 8, "containLabel": True}


def axis(kind: str, formatter: Js | str | None = None, **options: Any) -> dict[str, Any]:
    """Axis of numbers (``"value"``, ``"log"``) with the faint grid lines of the app."""
    option: dict[str, Any] = {"type": kind, "splitLine": {"lineStyle": SPLIT_LINE}, **options}
    if formatter is not None:
        option["axisLabel"] = {**option.get("axisLabel", {}), "formatter": formatter}
    return option


def bin_axis(labels: list[str], *, show_labels: bool = False) -> dict[str, Any]:
    """Category axis of a histogram. Bin labels ("12.5 to 15") are too long for it, so they are
    only shown in the tooltip unless ``show_labels`` (one bar per value, short labels)."""
    return {
        "type": "category",
        "data": labels,
        "axisLabel": {"show": show_labels, "hideOverlap": True},
        "axisTick": {"show": False},
    }


def outlier_dots(points: list[Any], colors: ChartColors, size: int) -> dict[str, Any]:
    """Outliers of a boxplot as dots, edged with the background so overlapping ones separate."""
    return {
        "name": "Outliers",
        "type": "scatter",
        "data": points,
        "symbolSize": size,
        "itemStyle": {
            "color": colors.outlier,
            "opacity": 0.6,
            "borderColor": colors.background,
            "borderWidth": 1,
        },
    }


def color_scale(
    low: float, high: float, stops: list[str], text_color: str, **options: Any
) -> dict[str, Any]:
    """``visualMap`` of a heatmap whose cells go from ``low`` to ``high``, at its right. Its
    ends are written in ``text_color``."""
    return {
        "textStyle": {"color": text_color},
        "min": low,
        "max": high,
        "calculable": True,
        "orient": "vertical",
        "inRange": {"color": stops},
        **options,
    }


def hovered_cell(colors: ChartColors) -> dict[str, Any]:
    """``emphasis`` of a heatmap: the cell under the pointer gets a border."""
    return {"itemStyle": {"borderColor": colors.emphasis, "borderWidth": 1}}
