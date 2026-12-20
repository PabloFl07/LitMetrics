"""Slots: each value the session keeps, declared once with its key, its default and whether it
goes with the dataset.

A module of the package declares its slots (``_DECISIONS = Slot("clean_decisions", {}, ...)``) and
offers typed functions over them. ``init_state`` fills the missing ones and ``reset_slots`` puts
back those of the dataset, so declaring a slot is all a new key needs.
"""

from copy import copy

import streamlit as st

# Every slot declared, in order.
_SLOTS: list[Slot] = []


class Slot[T]:
    """One value of the session.

    Args:
        key: Its key in ``st.session_state``.
        default: Its value before anything sets it.
        per_dataset: Whether it is about the active dataset (it names its columns, or holds
            choices made on it): back to the default when the dataset changes.
    """

    def __init__(self, key: str, default: T, *, per_dataset: bool = False) -> None:
        self.key, self.default, self.per_dataset = key, default, per_dataset
        _SLOTS.append(self)

    def get(self) -> T:
        return st.session_state[self.key]

    def set(self, value: T) -> None:
        st.session_state[self.key] = value

    def reset(self) -> None:
        """Back to the default; a copy, so no session changes the default of the others."""
        self.set(copy(self.default))


def init_state() -> None:
    """Fill the missing keys. Called on every rerun from app.py.

    Existing values are kept, so it is safe to call it on every rerun.
    """
    for slot in _SLOTS:
        if slot.key not in st.session_state:
            slot.reset()


def reset_slots() -> None:
    """Put back the default of every slot about the active dataset."""
    for slot in _SLOTS:
        if slot.per_dataset:
            slot.reset()
