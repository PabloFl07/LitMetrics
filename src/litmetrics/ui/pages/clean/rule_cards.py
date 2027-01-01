"""Rules as the side panel and Steps show them: the header of a list of rules, the card of one rule
and the sentence of a rule as Markdown. Shared by the general and the column rules.
"""

from collections.abc import Callable
from typing import Any

import streamlit as st

from litmetrics.ui import phrasing, style, text


def header(
    title: str, count: int, key: str, on_edit: Callable[..., None], args: tuple[Any, ...] = ()
) -> bool:
    """Title of a list of rules, with their count and its Edit button (``on_edit`` fills the
    editor). Returns whether the editor is to be opened."""
    with st.container(horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):  # fmt: skip
        st.markdown(f"**{title}** :gray[{count}]", width="content")
        return st.button(
            "Edit", icon=":material/edit:", type="tertiary", key=key, on_click=on_edit, args=args
        )


def rule_card(
    kind: str,
    i: int,
    sentence: phrasing.Sentence,
    *,
    on: bool,
    matched: bool,
    help: str | None = None,
) -> None:
    """Rule ``i`` of ``kind`` ("general" or "column") as a card: its sentence, with ``help`` as
    its tooltip. The stylesheet draws a dot at its right edge from its state: gray when the rule
    is turned off, else green, or yellow when it matches nothing."""
    look: style.State | None = "off" if not on else None if matched else "idle"
    with style.box("rule", f"{kind}-{i}", state=look, border=True):
        st.markdown(sentence_md(sentence), help=help)


def empty_state(kind: str, message: str) -> None:
    """The list of rules of ``kind`` with none yet: ``message`` in a dashed zone, as the file
    uploader's."""
    with style.box("rules-empty", kind, border=True):
        st.caption(message)


def sentence_md(sentence: phrasing.Sentence) -> str:
    """Markdown of a rule's sentence: verb and values in bold, column names as gray badges
    (as in the titles of the feed), the rest as written."""
    pieces = []
    for part in sentence:
        shown_text = text.md(part.text)
        match part.role:
            case "verb" | "value":
                pieces.append(f"**{shown_text}**")
            case "column":
                pieces.append(f":gray-badge[{shown_text}]")
            case _:
                pieces.append(shown_text)
    return "".join(pieces)
