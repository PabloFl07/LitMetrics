"""Unit tests of ``core/visualize/style.py``: the look of a chart saved as JSON."""

import json
from dataclasses import replace

import pytest

from litmetrics.core import visualize as viz

K = viz.ChartKind


def test_style_round_trips_through_json_without_its_colors():
    """The style saved as JSON reads back the same, with the palette by name only.

    Case: the hex colors of light mode are saved and a loaded chart keeps them in dark mode.
    Affects: core/visualize/style.py (style_to_dict, style_from_dict)
    How: writes a style with every kind of field and reads it back.
    """
    style = viz.StyleSpec(
        title="Mine",
        palette=("#000000",),
        palette_name="Contrast",
        color="#123456",
        legend=False,
        sort="label",
        size="large",
        log_scale=True,
        labels=True,
        label_decimals=0,
        axis_format="compact",
    )
    # A bar chart draws every field of this style.
    raw = json.loads(json.dumps(viz.style_to_dict(style, K.BAR)))
    assert "palette" not in raw
    assert viz.style_from_dict(raw) == replace(style, palette=())


def test_automatic_title_is_saved_empty():
    """A title the page wrote itself is saved empty, so a loaded chart titles itself.

    Case: "Rows by plan" is saved and stays the title after the loaded chart changes columns.
    Affects: core/visualize/style.py (style_to_dict)
    How: saves a style whose title is the automatic one.
    """
    style = viz.StyleSpec(title="Rows by plan")
    assert viz.style_to_dict(style, K.BAR, auto_title="Rows by plan")["title"] == ""


@pytest.mark.parametrize(
    ("kind", "saved", "not_saved"),
    [
        pytest.param(K.LINE, {"area", "connect_gaps"}, {"trend", "donut", "sort"}, id="line"),
        pytest.param(K.SCATTER, {"trend", "symbol_size"}, {"labels", "area"}, id="scatter"),
        pytest.param(K.PIE, {"donut", "labels"}, {"color", "log_scale"}, id="pie"),
    ],
)
def test_saved_style_only_has_the_options_of_its_kind(kind, saved, not_saved):
    """A saved configuration only carries the style options its chart kind draws.

    Case: the file of a line chart said ``trend: true`` and ``donut: true``, which a line
    never draws: it read as a trend line that failed to appear.
    Affects: core/visualize/style.py (style_to_dict, STYLE_KINDS, applies)
    How: saves the default style with each kind and reads the keys.
    """
    raw = viz.style_to_dict(viz.StyleSpec(), kind)
    assert saved <= raw.keys()
    assert not not_saved & raw.keys()


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param({"size": "huge"}, id="not-a-choice"),
        pytest.param({"legend": "yes"}, id="text-for-a-toggle"),
        pytest.param({"symbol_size": True}, id="bool-for-a-number"),
        pytest.param({"color": "red"}, id="color-not-hex"),
        pytest.param({"label_decimals": 2.5}, id="fraction-of-a-decimal"),
        pytest.param({"label_decimals": 50}, id="too-many-decimals"),
        pytest.param({"axis_format": "scientific"}, id="unknown-axis-format"),
    ],
)
def test_style_with_wrong_values_is_rejected(raw):
    """A style value of the wrong type or outside its choices raises ``ValueError``.

    Case: a hand-edited file gives a widget a value it cannot show, and the page raises.
    Affects: core/visualize/style.py (style_from_dict)
    How: reads each malformed style.
    """
    with pytest.raises(ValueError):
        viz.style_from_dict(raw)
