"""Look of the app beyond the theme: the stylesheets, and the pieces of markup every page shares.

``ui/theme.toml`` sets what Streamlit has an option for. The stylesheets (``ui/styles/``) add the
rest. They reach an element of ours only when it is drawn inside ``box(<part>)``: ``Part`` is the
whole list of names Python and CSS share, so widget keys can change without breaking the look.
docs/styling.md explains how to add one.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from litmetrics.core.io.base import LoadedDataset
from litmetrics.ui import theme

_UI = Path(__file__).parent
_LOGO = _UI / "logo.svg"
# Stylesheets in the order they are loaded: the whole app first, then single pages.
STYLESHEETS = tuple(
    _UI / "styles" / f"{name}.css"
    for name in ("frame", "widgets", "parts", "cleaning", "compare", "visualization")
)

# Every element the stylesheets can target. CSS class: ``st-key-lm-<part>``, and
# ``st-key-lm-<part>--<name>`` for the parts drawn several times on a page
# (``st-key-lm-<part>--<state>--<name>`` in one of the states written beside it).
type Part = Literal[
    # Any page (parts.css)
    "card",
    "headline",
    "measures",
    "switch",
    # Cleaning
    "feed",
    "panel",
    "ruleset",
    "rule",  # idle, off
    "rules-empty",
    # Compare
    "summary",
    "swap",
    "row",  # picked
    "only-one-side",
    "only-b",
    "distance",
    "verdict",
    # Visualization
    "range-ends",
]

type State = Literal["idle", "off", "picked"]


def apply() -> None:
    """Inject the stylesheets and draw the logo. Call it on every rerun, before the page draws
    anything.
    """
    # Streamlit sets ``color-scheme`` on the app, but draws dialogs, popovers and lists of options
    # outside it: without this, ``light-dark()`` gives them the light colors in dark mode.
    scheme = f":root {{ color-scheme: {theme.active_mode()}; }}"
    # A <style>-only st.html takes no space on the page.
    st.html(f"<style>{theme.css_variables()}\n{scheme}\n{_css()}</style>")
    st.logo(_LOGO)


@cache
def _css() -> str:
    """The stylesheets as one text, read once per process."""
    return "\n".join(path.read_text(encoding="utf-8") for path in STYLESHEETS)


def box(
    part: Part, name: str | int | None = None, *, state: State | None = None, **layout: Any
) -> DeltaGenerator:
    """Container the stylesheets know as ``part``: ``with style.box("switch", "kind"): ...``.

    Args:
        name: Tells apart the boxes of the same part on a page; required when there are several.
        state: Draws the part another way: a rule turned off, the row picked.
        layout: Other arguments of ``st.container`` (``border``, ``horizontal``, ``gap``...).
    """
    key = "--".join(str(piece) for piece in (f"lm-{part}", state, name) if piece is not None)
    return st.container(key=key, **layout)


def card(name: str) -> DeltaGenerator:
    """White card with a border: ``with style.card("missing_by_column"):``. ``name`` must be
    unique on the page.
    """
    return box("card", name, border=True)


@dataclass(frozen=True)
class Headline:
    """One of the headline numbers at the top of a page.

    Attributes:
        label: What it counts.
        value: The number, already written for the user.
        note: Remark under the value.
        note_color: Streamlit color of the note; "off" is gray.
        arrow: Draw the arrow of a rise or a fall next to the note.
    """

    label: str
    value: str | int
    note: str | int | None = None
    note_color: Literal["off", "yellow"] = "off"
    arrow: bool = False


def headline(numbers: Sequence[Headline], *, per_row: int | None = None) -> None:
    """The headline numbers of a page as cards: all side by side, or ``per_row`` of them in each
    row. Cards of a row have the same height.
    """
    width = per_row or len(numbers)
    with box("headline"):
        places = [place for _ in range(0, len(numbers), width) for place in st.columns(width)]
    for place, n in zip(places, numbers, strict=False):
        place.metric(
            n.label,
            n.value,
            n.note,
            delta_color=n.note_color,
            delta_arrow="auto" if n.arrow else "off",
            border=True,
            height="stretch",
        )


def dataset_headline(dataset: LoadedDataset) -> None:
    """Rows, columns and format of a dataset."""
    headline(
        (
            Headline("Rows", f"{dataset.n_rows:,}"),
            Headline("Columns", f"{dataset.n_cols:,}"),
            Headline("Format", dataset.format),
        )
    )
