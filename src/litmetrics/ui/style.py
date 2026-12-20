"""Look of the app beyond the theme: the stylesheet of the style variant, the CSS variables
derived from the theme, and the markup shared by every page (cards and
headline numbers).

Colors, fonts and radii live in the theme file of the variant (``ui/themes/``). The
stylesheet only adds what the theme cannot set, using the ``--lm-*`` variables written by
``ui/theme.py``. How variants work: docs/styling.md.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from litmetrics.config import StyleConfig
from litmetrics.core.io.base import LoadedDataset
from litmetrics.ui import theme

# Folder with the stylesheets of every style variant.
_STYLES = Path(__file__).parent / "styles"
# Rules of the elements of one page, loaded by every variant (standalone ones too).
_PAGES = (_STYLES / "styles_clean.css", _STYLES / "styles_pages.css")


def variant() -> int:
    """Number of the active style variant: ``LITMETRICS_STYLE``, else the default."""
    value = os.environ.get(StyleConfig.env_var, "")
    return int(value) if value.isdigit() else StyleConfig.default_variant


def stylesheet(number: int) -> Path:
    """Stylesheet of variant ``number``: ``styles.css`` for 0, ``styles_<n>.css`` otherwise.

    Falls back to ``styles.css`` when the variant has no stylesheet of its own.
    """
    path = _STYLES / (f"styles_{number}.css" if number else "styles.css")
    return path if path.is_file() else _STYLES / "styles.css"


def stylesheets(number: int) -> tuple[Path, ...]:
    """Stylesheets of variant ``number``, in the order they are loaded: the shared rules
    (``styles_base.css``), the rules of single pages (``_PAGES``) and then the variant's own,
    which win on equal selectors. Variants in ``StyleConfig.standalone_variants`` skip
    ``styles_base.css``; every variant loads those of the pages, so they are written once.
    """
    own = stylesheet(number)
    if number in StyleConfig.standalone_variants and own.name != "styles.css":
        return (*_PAGES, own)
    return (_STYLES / "styles_base.css", *_PAGES, own)


@cache
def _css(path: Path) -> str:
    """Contents of a stylesheet, read once per process."""
    return path.read_text(encoding="utf-8")


def apply() -> None:
    """Inject the theme variables and the stylesheet. Call it on every rerun, before the page
    draws anything.
    """
    css = "\n".join(_css(path) for path in stylesheets(variant()))
    # A <style>-only st.html takes no space on the page.
    st.html(f"<style>{theme.css_variables()}\n{css}</style>")


def card(name: str) -> DeltaGenerator:
    """Bordered container drawn as a card, styled by ``[class*="st-key-card_"]``.

    Use it as ``with style.card("missing_by_column"):``. ``name`` must be unique on the page.
    """
    return st.container(border=True, key=f"card_{name}")


@dataclass(frozen=True)
class Headline:
    """One of the headline numbers at the top of a page.

    Attributes:
        label: What it counts.
        value: The number, already written for the user.
        icon: Name of a Material icon, next to the label.
        note: Remark under the value.
        note_color: Streamlit color of the note; "off" is gray.
        arrow: Draw the arrow of a rise or a fall next to the note.
    """

    label: str
    value: str | int
    icon: str | None = None
    note: str | int | None = None
    note_color: Literal["off", "yellow"] = "off"
    arrow: bool = False


def headline(numbers: Sequence[Headline], *, per_row: int | None = None) -> None:
    """The headline numbers of a page as cards, styled by ``.st-key-headline``: all side by
    side, or ``per_row`` of them in each row. Cards of a row have the same height.
    """
    width = per_row or len(numbers)
    with st.container(key="headline"):
        places = [place for _ in range(0, len(numbers), width) for place in st.columns(width)]
    for place, n in zip(places, numbers, strict=False):
        place.metric(
            n.label,
            n.value,
            n.note,
            delta_color=n.note_color,
            delta_arrow="auto" if n.arrow else "off",
            icon=f":material/{n.icon}:" if n.icon else None,
            border=True,
            height="stretch",
        )


def dataset_headline(dataset: LoadedDataset) -> None:
    """Rows, columns and format of a dataset."""
    headline(
        (
            Headline("Rows", f"{dataset.n_rows:,}", "table_rows"),
            Headline("Columns", f"{dataset.n_cols:,}", "view_column"),
            Headline("Format", dataset.format, "description"),
        )
    )
