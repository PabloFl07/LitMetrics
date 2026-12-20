"""Tab Style of the chart editor: how the chart looks (``StyleSpec``)."""

from collections.abc import Callable, Mapping
from typing import Any

import streamlit as st

from litmetrics.core import visualize as viz
from litmetrics.ui import state, theme
from litmetrics.ui.charts import builder
from litmetrics.ui.pages.visualize import keys
from litmetrics.ui.pages.visualize.data_controls import ADDITIVE

_K = viz.ChartKind
_DEFAULTS = viz.StyleSpec()
# When "Value labels" is not drawn although it is on: more marks would overlap.
_LIMITS = builder.LABEL_LIMITS
_LABELS_HELP = {
    _K.LINE: f"Drawn when each line has {_LIMITS[_K.LINE]} points or fewer.",
    _K.HISTOGRAM: f"Drawn with {_LIMITS[_K.HISTOGRAM]} bins or fewer.",
    _K.HEATMAP: f"Up to {_LIMITS[_K.HEATMAP]} cells they are always drawn; this adds them to "
    "larger ones.",
}
_SORT_LABELS = {"data": "Default", "desc": "Value ↓", "asc": "Value ↑", "label": "A-Z, 1-9"}
_AXIS_FORMAT_LABELS = {"full": "1,250,000", "compact": "1.25M"}


def auto_title(spec: viz.DataSpec, hints: viz.ColumnHints) -> str:
    """Title of a chart whose title is left empty."""
    return viz.describe(spec, over_time=spec.x in hints.datetime)


def draw(spec: viz.DataSpec, hints: viz.ColumnHints) -> viz.StyleSpec:
    """Look of the chart. Nothing here changes the data, so no widget touches pandas (R-V1).

    Only what a person decides: the heatmap scale, axis names, legend position and animation
    follow from the data (``ui/charts/builder.py``).
    """
    default_title = auto_title(spec, hints)
    title = state.kept_widget(
        st.text_input, "Title", key=keys.STYLE["title"], placeholder=default_title
    )
    options = _Options(spec.kind)
    colors = _colors(spec, options)
    _marks(spec, options)
    _numbers(spec, options)
    return viz.StyleSpec(title=title or default_title, **colors, **options.picked)


class _Options:
    """The style options picked so far. Each one is drawn only for the kinds it changes
    (``visualize.applies``), starting at its default in ``StyleSpec``."""

    def __init__(self, kind: viz.ChartKind) -> None:
        self.kind = kind
        self.picked: dict[str, Any] = {}

    def toggle(self, field: str, label: str, *, when: bool = True, help: str | None = None) -> None:
        self.ask(field, st.toggle, label, when=when, help=help)

    def choice(self, field: str, label: str, names: Mapping[str, str], **kwargs: Any) -> None:
        """One of ``names`` (value -> how it is shown), as a segmented control."""
        self.ask(
            field, st.segmented_control, label, list(names),
            format_func=names.__getitem__, required=True, **kwargs,
        )  # fmt: skip

    def ask(
        self, field: str, draw: Callable[..., Any], label: str, *args: Any,
        when: bool = True, **kwargs: Any,
    ) -> None:  # fmt: skip
        """Draw the widget of ``field`` and keep what is picked, when the kind has it."""
        if when and viz.applies(field, self.kind):
            self.picked[field] = state.kept_widget(
                draw, label, *args, key=keys.STYLE[field], default=getattr(_DEFAULTS, field),
                **kwargs,
            )  # fmt: skip


def _colors(spec: viz.DataSpec, options: _Options) -> dict[str, Any]:
    """The palette, and the color of a chart of one series: fields of ``StyleSpec``."""
    named = builder.palettes(theme.chart_theme().palette, theme.chart_colors())
    palette_key, color_key = keys.STYLE["palette_name"], keys.STYLE["color"]
    palette_name = state.kept_widget(
        st.selectbox, "Colors", list(named), key=palette_key, default=_DEFAULTS.palette_name,
        fits=named.__contains__,
        # A color picked for the previous palette would hide the new one.
        on_change=state.forget_widgets, args=([color_key],),
    )  # fmt: skip
    palette, color = named[palette_name], None
    # A boxplot is one series: its boxes share a color unless each takes one of the palette.
    options.toggle(
        "color_each", "One color per box", when=spec.x is not None,
        help="Each box takes the next color of the palette.",
    )  # fmt: skip
    one_color = spec.group is None and not options.picked.get("color_each")
    if viz.applies("color", spec.kind) and one_color:
        picked = state.kept_widget(st.color_picker, "Color", key=color_key, default=palette[0])
        if picked != palette[0]:
            color, palette = picked, (picked, *palette[1:])
    return {"palette": palette, "palette_name": palette_name, "color": color}


def _marks(spec: viz.DataSpec, options: _Options) -> None:
    """How the bars, lines, slices and boxes are drawn."""
    options.toggle("horizontal", "Horizontal")
    additive = spec.value is None or spec.agg in ADDITIVE
    options.toggle("stack", "Stack series", when=spec.group is not None and additive)
    options.choice("sort", "Order", _SORT_LABELS)
    options.toggle("area", "Fill area")
    options.toggle(
        "connect_gaps", "Connect gaps",
        help="Join the line across intervals or periods without a value.",
    )  # fmt: skip
    options.toggle("trend", "Trend line")
    options.toggle("donut", "Donut")


def _numbers(spec: viz.DataSpec, options: _Options) -> None:
    """Values written on the marks, the axes, the legend and the size."""
    kind = spec.kind
    label = "Percent on slices" if kind == _K.PIE else "Value labels"
    options.toggle("labels", label, help=_LABELS_HELP.get(kind))
    options.ask(
        "label_decimals", st.number_input, "Label decimals",
        # A heatmap writes its values on small grids even with "Value labels" off.
        when=bool(options.picked.get("labels")) or kind == _K.HEATMAP,
        min_value=0, max_value=viz.MAX_DECIMALS, step=1,
        help="Values written on the chart are rounded to this many decimals.",
    )  # fmt: skip
    options.choice(
        "axis_format", "Axis numbers", _AXIS_FORMAT_LABELS,
        help="In full with thousands separators, or shortened (K, M, B).",
    )  # fmt: skip
    options.toggle("log_scale", "Log scale", help="Zeros and negative values are not drawn.")
    # Only when there is more than one thing to name: series, a trend line or slices.
    named = spec.group is not None or kind in (_K.PIE, _K.SCATTER)
    options.toggle("legend", "Legend", when=named)
    options.choice("size", "Size", {size: size.capitalize() for size in viz.HEIGHTS})
