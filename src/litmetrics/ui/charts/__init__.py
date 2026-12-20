"""ECharts option builders. Each one returns the dict passed to ``echarts.show``.

Kept apart from the pages so they only decide what to show, not how the chart is configured. Pure:
no Streamlit, and no ``streamlit_echarts`` (JavaScript is a ``Js`` marker).

    colors    arithmetic of colors, and the colors a builder receives
    parts     pieces shared by every builder: axes, grid lines, outlier dots, the base look
    profile   charts of Profile: histogram, bars, boxplot, correlation heatmap
    compare   charts of Compare: A against B
    builder   charts of Visualization: any kind, from ``ChartData`` and ``StyleSpec``

The names pages use are re-exported here (``charts.<name>``), but for those of ``builder``, used
only by Visualization.
"""

from litmetrics.ui.charts.colors import (
    ChartColors,
    ChartTheme,
    CompareColors,
    mix,
    with_alpha,
)
from litmetrics.ui.charts.compare import (
    QuantileDots,
    compare_cdf_options,
    compare_histogram_options,
    compare_quantiles_options,
    date_axis_formatter,
)
from litmetrics.ui.charts.parts import (
    Js,
    replace_js,
    themed,
)
from litmetrics.ui.charts.profile import (
    Mark,
    bar_options,
    boxplot_options,
    hbar_height,
    hbar_options,
    heatmap_height,
    heatmap_label_size,
    heatmap_options,
    histogram_options,
)

__all__ = [
    "ChartColors",
    "ChartTheme",
    "CompareColors",
    "Js",
    "Mark",
    "QuantileDots",
    "bar_options",
    "boxplot_options",
    "compare_cdf_options",
    "compare_histogram_options",
    "compare_quantiles_options",
    "date_axis_formatter",
    "hbar_height",
    "hbar_options",
    "heatmap_height",
    "heatmap_label_size",
    "heatmap_options",
    "histogram_options",
    "mix",
    "replace_js",
    "themed",
    "with_alpha",
]
