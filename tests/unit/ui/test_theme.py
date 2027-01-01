"""Unit tests of ``ui/theme.py`` and of the theme file, ``ui/theme.toml``: its colors reach the
stylesheets and the charts, and can be read in both modes.
"""

import tomllib
from typing import Any

import pytest

from litmetrics import THEME
from litmetrics.ui import theme

# WCAG AA contrast ratios: body text, and large text / graphical objects such as a focus ring.
AA_TEXT = 4.5
AA_GRAPHIC = 3.0
DOC = tomllib.loads(THEME.read_text(encoding="utf-8"))


def _lookup(name: str) -> Any:
    """``st.get_option``-like reader of the theme file: ``"theme.light.primaryColor"``."""
    node: Any = DOC
    for part in name.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _luminance(color: str) -> float:
    """Relative luminance of ``#rrggbb`` as WCAG 2 defines it."""
    channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("mode", theme.MODES)
def test_theme_meets_wcag_aa(mode):
    """Text, buttons, badges and the marks of the charts meet WCAG AA on their backgrounds.

    Case: a color edit makes muted text, a badge or side B of Compare unreadable in one mode.
    Affects: ui/theme.toml, ui/theme.py (CSS_COLORS, chart_colors, compare_colors)
    How: computes the contrast of each pair against its threshold (4.5 text, 3.0 graphics).
    """
    css = {name: theme.color(option, mode, _lookup) for name, option in theme.CSS_COLORS.items()}
    for name in ("text", "text-muted", "accent-text", "side-b-text"):
        for background in ("page", "surface"):
            assert _contrast(css[name], css[background]) >= AA_TEXT, (name, background)
    # The option picked, on its tint; and names of columns, on the quiet zone inside a card.
    assert _contrast(css["accent-text"], css["accent-soft"]) >= AA_TEXT
    assert _contrast(css["text-muted"], css["well"]) >= AA_TEXT
    # Primary buttons and the picked option of a switch are written in white.
    assert _contrast("#FFFFFF", css["accent"]) >= AA_TEXT
    for name in ("blue", "green", "yellow", "red", "orange", "violet", "gray"):
        text = theme.color(f"{name}TextColor", mode, _lookup)
        badge = theme.color(f"{name}BackgroundColor", mode, _lookup)
        assert _contrast(text, badge) >= AA_TEXT, name
        assert _contrast(text, css["surface"]) >= AA_TEXT, name
    sides = theme.compare_colors(mode, _lookup)
    marks = (theme.chart_colors(mode, _lookup).accent, sides.a, sides.b)
    assert all(_contrast(mark, css["surface"]) >= AA_GRAPHIC for mark in marks)


def test_css_variables_follow_the_mode():
    """CSS variables switch with the browser mode through ``light-dark()``.

    Case: variables hold only the light colors, so the stylesheets break in dark mode.
    Affects: ui/theme.py (css_variables)
    How: builds the CSS and checks one color and one font.
    """
    css = theme.css_variables(_lookup)
    light, dark = (_lookup(f"theme.{mode}.primaryColor") for mode in theme.MODES)
    assert f"--lm-accent: light-dark({light}, {dark});" in css
    assert "--lm-font-mono: 'Roboto Mono', monospace;" in css


def test_active_theme_is_read_through_streamlit():
    """Without a lookup, colors are read from Streamlit's options.

    Case: the default path reads a hard-coded file instead of the theme Streamlit applies.
    Affects: ui/theme.py (color), .streamlit/config.toml
    How: compares the default variables with those read from the theme file.
    """
    assert theme.css_variables() == theme.css_variables(_lookup)


def test_chart_colors_come_from_the_theme():
    """Chart colors and the chart theme are those of the mode asked for.

    Case: dark mode draws the navy of light mode, invisible on a dark card.
    Affects: ui/theme.py (chart_colors, chart_theme)
    How: compares the colors of dark mode with the file.
    """
    colors, chart = (make("dark", _lookup) for make in (theme.chart_colors, theme.chart_theme))
    assert colors.accent == chart.palette[0] == DOC["theme"]["dark"]["chartCategoricalColors"][0]
    assert colors.diverging[0] == DOC["theme"]["dark"]["blueColor"]
    assert colors.diverging[-1] == DOC["theme"]["dark"]["redColor"]
    assert chart.font == "'Figtree', sans-serif"


@pytest.mark.parametrize("bad", ["#abc", "rgb(1, 2, 3)", "red", None])
def test_colors_that_are_not_rrggbb_are_rejected(bad):
    """A color that is missing or not ``#rrggbb`` is a ``ValueError`` when the theme is read.

    Case: the app starts without the theme, or a short or named color passes and breaks color
    mixing (``mix``, ``with_alpha``) later.
    Affects: ui/theme.py (color)
    How: replaces the light primary color with each bad value.
    """
    with pytest.raises(ValueError, match="#rrggbb"):
        theme.css_variables(
            lambda name: bad if name == "theme.light.primaryColor" else _lookup(name)
        )
