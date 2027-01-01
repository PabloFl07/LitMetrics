"""Unit tests of the stylesheets (``ui/styles/``) against what Python gives them: the parts of
``ui/style.py`` and the variables of ``ui/theme.py``. A name that only one side knows raises no
error in the app: the page only looks wrong.
"""

import re
from typing import get_args

from litmetrics.ui import style, theme

CSS = "\n".join(
    re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
    for path in style.STYLESHEETS
)


def test_every_stylesheet_is_loaded():
    """Every file of ``ui/styles/`` is in ``STYLESHEETS``, and the other way round.

    Case: a new stylesheet is written and never loaded, or one is renamed and the app stops.
    Affects: ui/style.py (STYLESHEETS), ui/styles/
    How: compares the list with the files of the folder.
    """
    folder = style.STYLESHEETS[0].parent
    assert sorted(style.STYLESHEETS) == sorted(folder.glob("*.css"))


def test_stylesheets_and_pages_share_the_same_parts():
    """The stylesheets target exactly the parts and states ``style.box`` can draw.

    Case: a part is renamed on one side only and its rules stop applying, or a rule targets the
    key of a widget, which any page may change.
    Affects: ui/style.py (Part, State), ui/styles/*.css
    How: reads every ``st-key-`` selector and compares its names with the declared ones.
    """
    targets = set(re.findall(r"st-key-([\w-]+)", CSS))
    parts, states = set(get_args(style.Part.__value__)), set(get_args(style.State.__value__))
    pieces = [t.removeprefix("lm-").rstrip("-").split("--") for t in targets]
    assert all(t.startswith("lm-") for t in targets)
    assert {p[0] for p in pieces} == parts
    assert {p[1] for p in pieces if len(p) > 1} == states


def test_stylesheets_only_use_colors_of_the_theme():
    """No color is written in a stylesheet, and every ``--lm-`` variable used exists.

    Case: a literal color that does not follow the theme nor dark mode, or a misspelled variable,
    which the browser ignores without a warning.
    Affects: ui/styles/*.css, ui/theme.py (CSS_COLORS, css_variables)
    How: looks for hex, ``rgb`` and ``hsl`` colors, and compares the variables used with those
    defined by the theme or in the stylesheets.
    """
    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgb|hsl)a?\(", CSS)
    defined = set(re.findall(r"--lm-[\w-]+(?=:)", theme.css_variables() + CSS))
    assert set(re.findall(r"var\((--lm-[\w-]+)", CSS)) <= defined
