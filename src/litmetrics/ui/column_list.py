"""List of the columns of a dataset where the user picks one, shown in detail beside it: the
panel on the left of the Compare page and of the Columns tab of Profile.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import streamlit as st

from litmetrics.ui import style, text

# From this many rows the list scrolls inside a box of this height (px), so the detail next to
# it stays in view.
_SCROLL_ROWS = 12
_HEIGHT = 700


@dataclass(frozen=True)
class Row:
    """One column of the list.

    Attributes:
        position: Names the row. Its place among all the columns, not only the ones shown: it
            does not change with a filter, and column names may hold any character.
        name: The column, shown as written.
        caption: Under the name, smaller.
        mark: Markdown on the left: a dot, an icon.
        value: Markdown on the right.
        says: What ``mark`` and ``value`` mean, for screen readers (they hear the name first).
        tip: Tooltip of the row.
    """

    position: int
    name: str
    caption: str
    mark: str
    value: str
    says: str
    tip: str


def column_list(
    rows: Sequence[Row], picked: str | None, on_pick: Callable[[str], None], *, key: str
) -> None:
    """One clickable row per column; ``on_pick`` gets the name of the one clicked.

    Each row holds a button laid over it (part ``row`` of ``styles/parts.css``), labelled with
    what the row shows for screen readers.

    Args:
        picked: Column whose row is drawn as picked.
        key: Prefix of the keys of the buttons, unique on the page.
    """
    height = _HEIGHT if len(rows) > _SCROLL_ROWS else "content"
    with st.container(height=height, border=False, gap=None):
        for row in rows:
            look: style.State | None = "picked" if row.name == picked else None
            # wrap=False: a long name wraps inside its own cell, the value stays on the right.
            with style.box(
                "row",
                row.position,
                state=look,
                horizontal=True,
                vertical_alignment="center",
                gap="small",
                wrap=False,
            ):
                st.markdown(row.mark, width="content")
                # A caption: smaller than the name.
                with st.container(gap=None, width="stretch"):
                    st.markdown(text.code(row.name))
                    st.caption(row.caption)
                st.markdown(row.value, width="content")
                st.button(
                    f"{text.md(row.name)}: {row.says}",
                    key=f"{key}_{row.position}",
                    help=row.tip,
                    on_click=on_pick,
                    args=(row.name,),
                    type="tertiary",
                )
