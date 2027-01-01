"""Colors and fonts of the theme, for what Streamlit does not draw: our stylesheets and the charts.

``ui/theme.toml`` is the only place where they are written. Streamlit applies it to its own
widgets; this module reads it again and gives:

- ``css_variables``: the theme options the stylesheets use, as CSS variables (``--lm-*``). Each
  color is ``light-dark(<light>, <dark>)``: Streamlit sets ``color-scheme`` on the app from the
  active mode, so the browser picks the right one when the user switches, without a rerun.
- ``chart_colors``, ``compare_colors``, ``chart_theme``: colors and font of the ECharts charts.
  A chart is a canvas: it cannot read CSS variables, so it gets the colors of the active mode.
"""

from collections.abc import Callable
from typing import Any, Literal

import streamlit as st

from litmetrics.ui.charts.colors import HEX_COLOR, ChartColors, ChartTheme, CompareColors, mix

type Mode = Literal["light", "dark"]
# Reads a theme option by its full name ("theme.light.primaryColor"); None when it is not set.
type Lookup = Callable[[str], Any]

MODES: tuple[Mode, ...] = ("light", "dark")

# CSS variables of the stylesheets, without ``--lm-``, and the theme option each one is. Tones the
# theme has no option for are mixed from these in ``styles/frame.css``.
CSS_COLORS: dict[str, str] = {
    # The strong color: what is selected, and the marks of side A of Compare.
    "accent": "primaryColor",
    # The accent as text, and the focus ring: readable in both modes, ``accent`` only in light.
    "accent-text": "linkColor",
    # Quiet tint of the accent: hover, the row picked, counters.
    "accent-soft": "blueBackgroundColor",
    # Amber. Only marks: the line under the active page and tab.
    "highlight": "orangeColor",
    # The gray behind the cards (why this option: ui/theme.toml).
    "page": "dataframeHeaderBackgroundColor",
    # Cards, bars and inputs.
    "surface": "backgroundColor",
    # Quiet zones inside a card.
    "well": "codeBackgroundColor",
    "text": "textColor",
    "text-muted": "dataframeHeaderTextColor",
    # Edge of cards and bars, and the lighter lines inside them.
    "border": "borderColor",
    "line": "dataframeBorderColor",
    "success": "greenColor",
    "warning": "yellowColor",
    # Text of side B of Compare; side A takes ``accent-text``.
    "side-b-text": "yellowTextColor",
}

# Share of the card color mixed into the inner stops of the diverging scale, and into its neutral
# middle (gray). Opaque mixes, not transparency: the heatmap draws striped bands behind its
# cells, and they would show through.
_DIVERGING_INNER = 0.5
_DIVERGING_MIDDLE = 0.85
# Share of the card color mixed into the gray of the lines joining A and B.
_NEUTRAL = 0.4


def color(option: str, mode: Mode, lookup: Lookup = st.get_option) -> str:
    """Theme color ``option`` ("primaryColor") of ``mode``, as ``#rrggbb``.

    Args:
        lookup: Where to read options from. ``st.get_option`` (the default) already includes the
            theme file set as ``theme.base``; tests pass a reader of the file.

    Raises:
        ValueError: The theme does not set it, or not as ``#rrggbb``, which ``charts.mix`` needs.
    """
    return _checked(option, mode, lookup(f"theme.{mode}.{option}"))


def series_colors(mode: Mode, lookup: Lookup = st.get_option) -> tuple[str, ...]:
    """Colors of the series of a chart, in order (``chartCategoricalColors``)."""
    option = "chartCategoricalColors"
    values = lookup(f"theme.{mode}.{option}") or [None]
    return tuple(_checked(option, mode, value) for value in values)


def _checked(option: str, mode: Mode, value: Any) -> str:
    if not HEX_COLOR.fullmatch(str(value)):
        raise ValueError(
            f"The theme must set {option} for {mode} mode as #rrggbb, not {value!r}. Is the app "
            "started with ui/theme.toml as theme.base? (docs/styling.md)"
        )
    return value


def active_mode() -> Mode:
    """Mode of the browser that runs this session. Light until the browser has reported it.

    It can lag one rerun behind right after the user switches mode in the settings menu.
    """
    return "dark" if st.context.theme.type == "dark" else "light"


def font_family(option: str | None, fallback: str) -> str:
    """CSS font stack of a theme font option, ending in ``fallback``.

    ``"'Roboto Mono':https://..."`` gives ``"'Roboto Mono', <fallback>"``.
    """
    if not option:
        return fallback
    return f"{option.split(':http', 1)[0]}, {fallback}"


def css_variables(lookup: Lookup = st.get_option) -> str:
    """``:root`` rule with the colors of ``CSS_COLORS`` and the fonts as ``--lm-*`` variables."""
    lines = [
        f"  --lm-{name}: light-dark({color(option, 'light', lookup)}, "
        f"{color(option, 'dark', lookup)});"
        for name, option in CSS_COLORS.items()
    ]
    lines.append(f"  --lm-font: {font_family(lookup('theme.font'), 'sans-serif')};")
    lines.append(f"  --lm-font-mono: {font_family(lookup('theme.codeFont'), 'monospace')};")
    return ":root {\n" + "\n".join(lines) + "\n}"


def chart_colors(mode: Mode | None = None, lookup: Lookup = st.get_option) -> ChartColors:
    """Colors the chart builders give to their series, in ``mode`` (default: the active one)."""
    mode = mode or active_mode()
    card = color("backgroundColor", mode, lookup)
    blue, red = color("blueColor", mode, lookup), color("redColor", mode, lookup)
    highlight = color("orangeColor", mode, lookup)
    return ChartColors(
        accent=series_colors(mode, lookup)[0],
        highlight=highlight,
        outlier=red,
        median=highlight,
        mean=color("greenColor", mode, lookup),
        background=card,
        emphasis=color("textColor", mode, lookup),
        # Blue for negative, red for positive, same steps towards the card on both sides, so 0 is
        # a quiet gray close to it in either mode.
        diverging=(
            blue,
            mix(blue, card, _DIVERGING_INNER),
            mix(color("grayColor", mode, lookup), card, _DIVERGING_MIDDLE),
            mix(red, card, _DIVERGING_INNER),
            red,
        ),
    )


def compare_colors(mode: Mode | None = None, lookup: Lookup = st.get_option) -> CompareColors:
    """Colors of A and B in the Compare page for ``mode`` (default: the active one).

    Marks need 3:1 on the card, text 4.5:1: each side has a color for each.
    """
    mode = mode or active_mode()
    card = color("backgroundColor", mode, lookup)
    return CompareColors(
        a=series_colors(mode, lookup)[0],
        b=color("yellowColor", mode, lookup),
        a_text=color("linkColor", mode, lookup),
        b_text=color("yellowTextColor", mode, lookup),
        gap=color("textColor", mode, lookup),
        neutral=mix(color("grayColor", mode, lookup), card, _NEUTRAL),
    )


def chart_theme(mode: Mode | None = None, lookup: Lookup = st.get_option) -> ChartTheme:
    """Series colors, font and tooltip shared by every chart."""
    mode = mode or active_mode()
    return ChartTheme(
        palette=series_colors(mode, lookup),
        font=font_family(lookup("theme.font"), "sans-serif"),
        tooltip=color("primaryColor", mode, lookup),
    )
