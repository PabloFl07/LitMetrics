"""Rows of a rules editor: which rules it shows and the widgets of each one.

The general and the column rules are edited the same way: a dialog with one row per rule, each row
an id that names the widgets of its rule. The widgets are seeded by callbacks, when the dialog
opens and when a row is added, and are never given a value when drawn: they read it from their
key. So the editor can read every row from the state, before or after they are drawn.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import streamlit as st

from litmetrics.ui import state


@dataclass(frozen=True)
class RuleRows[T]:
    """The rows of one editor, for rules of type ``T``.

    Attributes:
        prefix: Start of the keys of its widgets.
        fields: Fields of a rule, one widget each.
        values: The values of the fields of a rule; a field left out gets no value.
        get, set: Where the ids are kept (``ui/state``), in the order they are drawn.
        per_dataset: Whether the widgets offer columns of the dataset, and go with it.
    """

    prefix: str
    fields: tuple[str, ...]
    values: Callable[[T], Mapping[str, Any]]
    get: Callable[[], tuple[int, ...]]
    set: Callable[[tuple[int, ...]], None]
    per_dataset: bool = False

    def key(self, row: int, field: str) -> str:
        """Key of the widget of ``field`` in ``row``."""
        name = f"{self.prefix}_{row}_{field}"
        return state.widget_key(name) if self.per_dataset else name

    def value(self, row: int, field: str) -> Any:
        """Value of ``field`` in ``row``, or None if its widget has none."""
        return state.get_widget(self.key(row, field))

    def put(self, row: int, field: str, value: Any) -> None:
        """Change ``field`` of ``row``: from a callback, or before drawing it."""
        state.set_widget(self.key(row, field), value)

    # Callbacks

    def open(self, rules: Iterable[T]) -> None:
        """Fill the editor with ``rules``, one row each, dropping the rows it had."""
        self._forget(self.get())
        self.set(tuple(self._seed(rule) for rule in rules))

    def add(self, rule: T) -> None:
        self.set((*self.get(), self._seed(rule)))

    def remove(self, row: int) -> None:
        self._forget((row,))
        self.set(tuple(r for r in self.get() if r != row))

    def move(self, row: int, step: int) -> None:
        """Move ``row`` one place up (``step`` -1) or down (+1)."""
        rows = list(self.get())
        at = rows.index(row)
        to = at + step
        if 0 <= to < len(rows):
            rows[at], rows[to] = rows[to], rows[at]
            self.set(tuple(rows))

    def _seed(self, rule: T) -> int:
        row = state.new_editor_id()
        for field, value in self.values(rule).items():
            self.put(row, field, value)
        return row

    def _forget(self, rows: Iterable[int]) -> None:
        for row in rows:
            state.forget_widgets(self.key(row, field) for field in self.fields)


def apply_button(key: str, valid: bool, on_apply: Callable[..., None], args: tuple) -> None:
    """The Apply button of an editor, off while its rules are not ``valid``. ``on_apply`` runs
    as a callback: it reads the widgets from the state (``close_if_applied``)."""
    st.button(
        "Apply rules", icon=":material/check:", type="primary", disabled=not valid, key=key,
        on_click=on_apply, args=args,
    )  # fmt: skip


def close_if_applied(key: str) -> None:
    """First thing in an editor's dialog: once its Apply button ran, rerun the whole page, which
    closes the dialog."""
    if state.get_widget(key):
        st.rerun()
