"""Charts of the Compare page: A (the reference) against B, with the same two colors everywhere."""

from dataclasses import dataclass
from typing import Any

from litmetrics.ui.charts.colors import CompareColors, with_alpha
from litmetrics.ui.charts.parts import ENTRY, NO_OUTLINE, Js, axis, bin_axis, grid

# Opacity of the bars of A in the Distribution chart: B is drawn as an outline on top.
_SIDE_A_FILL = 0.35
# Tooltip values of the Compare charts, already in %.
_PCT = Js("function (v) { return v == null ? '' : v.toFixed(1) + '%'; }")


def compare_histogram_options(
    labels: list[str],
    share_a: list[float],
    share_b: list[float],
    colors: CompareColors,
) -> dict[str, Any]:
    """Histograms of A and B on the same bins, on top of each other.

    A is drawn as translucent bars, B as an outline over them, so both stay visible where they
    overlap. Heights are shares of the rows of each side (0 to 1), shown as %.

    Args:
        labels: One label per bin ("10 to 12.5"), shown only in the tooltip.
        share_a: Share of the values of A in each bin.
        share_b: Same for B.
    """

    def bars(name: str, data: list[float], style: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": name,
            "type": "bar",
            "data": [round(v * 100, 2) for v in data],
            # Both series on the same slot: B over A.
            "barGap": "-100%",
            "barCategoryGap": "4%",
            "itemStyle": style,
            **ENTRY,
        }

    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": _PCT},
        "grid": grid(),
        "xAxis": bin_axis(labels),
        "yAxis": axis("value", "{value}%"),
        "series": [
            bars("A", share_a, {"color": with_alpha(colors.a, _SIDE_A_FILL)}),
            bars(
                "B",
                share_b,
                {"color": "transparent", "borderColor": colors.b, "borderWidth": 2},
            ),
        ],
    }


def compare_cdf_options(
    x: list[float],
    cdf_a: list[float],
    cdf_b: list[float],
    gap_at: float | None,
    gap_label: str,
    colors: CompareColors,
    axis_formatter: Js | None = None,
) -> dict[str, Any]:
    """Cumulative shares of A (solid) and B (dashed), with a line at their largest gap.

    Args:
        x: Values where the shares are given, in increasing order.
        cdf_a: Share of the values of A at or below each value of ``x`` (0 to 1).
        cdf_b: Same for B.
        gap_at: Value of the largest gap (the KS distance), or None to draw no line.
        gap_label: Text of that line ("Largest gap 18.4% at 149,500").
        axis_formatter: Labels of the x axis (dates are seconds); None writes the numbers.
    """

    def curve(name: str, shares: list[float], color: str, line: str) -> dict[str, Any]:
        return {
            "name": name,
            "type": "line",
            "data": [[v, round(s * 100, 2)] for v, s in zip(x, shares, strict=True)],
            "showSymbol": False,
            "lineStyle": {"color": color, "width": 2.5, "type": line},
            "itemStyle": {"color": color},
            **ENTRY,
        }

    a = curve("A", cdf_a, colors.a, "solid")
    if gap_at is not None:
        a["markLine"] = {
            "silent": True,
            "symbol": "none",
            "data": [
                {
                    "xAxis": gap_at,
                    "lineStyle": {"color": colors.gap, "width": 1.5, "type": "solid"},
                    "label": {
                        "formatter": gap_label,
                        "color": colors.gap,
                        "fontWeight": "bold",
                        **NO_OUTLINE,
                    },
                }
            ],
        }
    x_axis = _measure_axis(axis_formatter) | {"splitLine": {"show": False}}
    return {
        "tooltip": {"trigger": "axis", "valueFormatter": _PCT},
        "grid": {**grid(), "top": 32},
        "xAxis": x_axis,
        "yAxis": axis("value", "{value}%", min=0, max=100),
        "series": [a, curve("B", cdf_b, colors.b, "dashed")],
    }


@dataclass(frozen=True)
class QuantileDots:
    """The percentiles of one side in the Quantiles chart.

    Attributes:
        values: Value of each percentile, from the lowest.
        texts: Label of each dot: its value formatted (and, in B, the change).
    """

    values: list[float]
    texts: list[str]


def compare_quantiles_options(
    labels: list[str],
    a: QuantileDots,
    b: QuantileDots,
    colors: CompareColors,
    axis_formatter: Js | None = None,
) -> dict[str, Any]:
    """One row per percentile: a dot for A, a dot for B and a line joining them.

    Args:
        labels: Percentiles, from the lowest ("p5") to the highest; the lowest is drawn on top.
        a, b: The dots of each side, aligned with ``labels``.
        axis_formatter: Labels of the x axis (dates are seconds); None writes the numbers.
    """
    pairs = list(zip(a.values, b.values, strict=True))
    # A on the side of lower values, B on the other, so the labels never overlap.
    a_left = [x <= y for x, y in pairs]
    links = [
        {
            "type": "line",
            "silent": True,
            "symbol": "none",
            "data": [[x, i], [y, i]],
            "lineStyle": {"color": colors.neutral, "width": 3},
            "tooltip": {"show": False},
        }
        for i, (x, y) in enumerate(pairs)
    ]
    return {
        "tooltip": {"trigger": "item"},
        # Room on both sides for the labels of the outer dots.
        "grid": {"left": 48, "right": 120, "top": 8, "bottom": 8, "containLabel": True},
        "xAxis": _measure_axis(axis_formatter),
        "yAxis": {
            "type": "category",
            "data": labels,
            "inverse": True,
            "axisTick": {"show": False},
            "axisLine": {"show": False},
        },
        "series": [
            *links,
            _dots("A", a, a_left, colors.a, colors.a_text),
            _dots("B", b, [not left for left in a_left], colors.b, colors.b_text),
        ],
    }


def _dots(
    name: str, side: QuantileDots, on_left: list[bool], color: str, text_color: str
) -> dict[str, Any]:
    """The dots of one side, each with its label to its left or to its right."""
    return {
        "name": name,
        "type": "scatter",
        "symbolSize": 13,
        "z": 3,
        "data": [
            {
                "value": [value, i],
                "label": {"formatter": text, "position": "left" if left else "right"},
            }
            for i, (value, text, left) in enumerate(
                zip(side.values, side.texts, on_left, strict=True)
            )
        ],
        "itemStyle": {"color": color},
        "label": {"show": True, "color": text_color, **NO_OUTLINE},
    }


def _measure_axis(formatter: Js | None) -> dict[str, Any]:
    """Axis of the values compared, from the lowest to the highest (not from zero)."""
    return axis("value", formatter, scale=True, axisLabel={"hideOverlap": True})


def date_axis_formatter() -> Js:
    """Labels of an axis whose values are dates as seconds since 1970 (UTC): YYYY-MM-DD."""
    return Js("function (v) { return new Date(v * 1000).toISOString().slice(0, 10); }")
