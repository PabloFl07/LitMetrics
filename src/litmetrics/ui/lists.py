"""Row of a list of things the user keeps: a title with an Active badge, a caption below it and
its buttons beside them.

Shared by every such list (the datasets in memory and the datasets of a file in the Load page,
the saved rulesets in the Cleaning page), so they all look and behave the same.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st

from litmetrics.ui import text


@contextmanager
def item_row(key: str, title: str, caption: str, active: bool) -> Iterator[None]:
    """Row with ``title`` (bold, with an Active badge when ``active``) and ``caption``; the
    buttons drawn inside the ``with`` block go on its right.

    ``title`` is a name the user gave (a file, a table, a ruleset), shown as written;
    ``caption`` is Markdown. ``key`` names the row's container.
    """
    with st.container(horizontal=True, vertical_alignment="center", key=key):
        with st.container(gap=None):
            badge = " :green-badge[Active]" if active else ""
            st.markdown(f"**{text.md(title)}**{badge}")
            if caption:
                st.caption(caption)
        yield
