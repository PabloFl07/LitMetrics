"""Compare: the dataset compared with the active one, and their order."""

import streamlit as st

from litmetrics.ui.state.slots import Slot
from litmetrics.ui.state.widgets import WIDGET_PREFIX

# Key of the selector of B. Not a ``widget_key``: it lists datasets, not columns; set to B before
# every draw (``sync_compare_switcher``).
COMPARE_WIDGET = "compare_with_selector"
# Id of B, the dataset in memory the active one is compared with. Kept when the active dataset
# changes: the user often loads a new file to compare it with the one before.
_COMPARE_WITH: Slot[str | None] = Slot("compare_with", None)
# Whether B is shown as the reference (A) and the active dataset as B. Back to False whenever A
# or B changes: a swap belongs to one pair.
_COMPARE_SWAPPED: Slot[bool] = Slot("compare_swapped", False, per_dataset=True)
# Column shown in the detail (None: the most changed one).
_COMPARE_COLUMN: Slot[str | None] = Slot(WIDGET_PREFIX + "compare_column", None, per_dataset=True)


def get_compare_with() -> str | None:
    """Id of the dataset Compare compares the active one with (B), or None."""
    return _COMPARE_WITH.get()


def set_compare_with(dataset_id: str | None) -> None:
    """Compare the active dataset with ``dataset_id``. A new B undoes a swap."""
    if _COMPARE_WITH.get() != dataset_id:
        _COMPARE_SWAPPED.set(False)
    _COMPARE_WITH.set(dataset_id)


def is_compare_swapped() -> bool:
    """Whether Compare takes B as the reference (A) and the active dataset as B."""
    return _COMPARE_SWAPPED.get()


def swap_compare() -> None:
    """Swap A and B in Compare. The active dataset does not change."""
    _COMPARE_SWAPPED.set(not _COMPARE_SWAPPED.get())


def get_compare_column() -> str | None:
    """Column shown in the detail of Compare, or None when the user has not picked one."""
    return _COMPARE_COLUMN.get()


def set_compare_column(name: str) -> None:
    """Show column ``name`` in the detail of Compare."""
    _COMPARE_COLUMN.set(name)


def sync_compare_switcher() -> None:
    """Point the selector of B at ``compare_with``. Call it before drawing the selector."""
    st.session_state[COMPARE_WIDGET] = _COMPARE_WITH.get()
