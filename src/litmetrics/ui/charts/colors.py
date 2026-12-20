"""Colors of the charts: the arithmetic of ``#rrggbb`` colors and the sets of colors a builder
receives. ``ui/theme.py`` fills them from the theme; nothing here knows where colors come from.
"""

import re
from dataclasses import dataclass

# The only color format ``mix`` and ``with_alpha`` read.
HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


@dataclass(frozen=True)
class ChartColors:
    """Colors the builders give to their series. Built from the theme by ``ui/theme.py``.

    Attributes:
        accent: Bars and box outline (primaryColor of the theme).
        accent_light: Lighter tone of ``accent``: top of the bar gradient, box fill.
        highlight: Bars under the pointer and marks without a style of their own.
        outlier: Outlier dots of the boxplot.
        median: Line and label of the median.
        mean: Line and label of the mean.
        background: Page background: border of the outlier dots, so overlapping dots separate.
        emphasis: The text color: border of the heatmap cell under the pointer, and labels
            outside the marks.
        diverging: Five stops for values in [-1, 1], from negative to positive. Symmetric, with
            a neutral middle that works on the page background.
    """

    accent: str
    accent_light: str
    highlight: str
    outlier: str
    median: str
    mean: str
    background: str
    emphasis: str
    diverging: tuple[str, str, str, str, str]


@dataclass(frozen=True)
class CompareColors:
    """Colors of the two sides of the Compare page, the same in every chart and table.

    Built from the theme by ``theme.compare_colors``.

    Attributes:
        a: Marks of the reference (A): the accent of the theme.
        b: Marks of the dataset compared with it (B): the theme's yellow, far from the accent.
        a_text: Text in the color of A (labels), readable on the page (4.5:1).
        b_text: Same for B: the yellow darkened (light mode) or lightened (dark mode).
        gap: The line at the largest gap of the cumulative curves: the text color.
        neutral: Lines joining A and B in the Quantiles chart.
    """

    a: str
    b: str
    a_text: str
    b_text: str
    gap: str
    neutral: str


@dataclass(frozen=True)
class ChartTheme:
    """Look shared by every chart, applied by ``themed`` on top of what a builder returns.

    Attributes:
        palette: Series colors, in order (``option["color"]``); the first is the accent.
        font: CSS font family of every text in the chart.
    """

    palette: tuple[str, ...]
    font: str


def with_alpha(color: str, opacity: float) -> str:
    """``#rrggbb`` as ``rgba(...)`` with ``opacity``; unchanged when fully opaque.

    Only ``#rrggbb``: ``theme.palette`` rejects any other format when the theme is read.
    """
    if opacity >= 1:
        return color
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {opacity})"


def mix(color: str, other: str, amount: float) -> str:
    """``#rrggbb`` between ``color`` (``amount`` 0) and ``other`` (``amount`` 1)."""
    a = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    b = (int(other[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x + (y - x) * amount):02X}" for x, y in zip(a, b, strict=True))
