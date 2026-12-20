"""The active dataset: changing it, reading it, its schema and the columns left out.

It changes on a new read (``set_dataset``), when the user picks one kept in memory
(``switch_dataset``) or removes it (``clear_dataset``).
"""

from collections.abc import Iterable

import streamlit as st

from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.schema import Schema
from litmetrics.ui.state import source, widgets
from litmetrics.ui.state.slots import Slot, reset_slots

# Key of the sidebar selector of the active dataset. Not a ``widget_key``: it lists datasets, not
# columns, and is set to the active dataset before every draw (``sync_switcher``).
SWITCHER_WIDGET = "dataset_switcher"
_DATASET: Slot[LoadedDataset | None] = Slot("dataset", None)
# Content hash of the active dataset (``compute_dataset_id``).
_DATASET_ID: Slot[str | None] = Slot("dataset_id", None)
# Semantic types of the active dataset.
_SCHEMA: Slot[Schema | None] = Slot("schema", None, per_dataset=True)
# Columns the user left out of Profile and Visualization.
_SKIPPED: Slot[tuple[str, ...]] = Slot("skipped_columns", (), per_dataset=True)


# Changing it


def set_dataset(dataset: LoadedDataset, dataset_id: str, source_id: str) -> bool:
    """Make ``dataset`` the active one. Return False if it was already active (same content).

    The upload is always marked as processed. The state that depends on the dataset (schema,
    column widgets) is only reset when the content is new, so uploading the same file again
    keeps the user's choices.
    """
    source.mark_read(source_id)
    if _DATASET_ID.get() == dataset_id:
        return False
    _reset_dependent_state()
    _DATASET.set(dataset)
    _DATASET_ID.set(dataset_id)
    return True


def switch_dataset(dataset: LoadedDataset, dataset_id: str, schema: Schema) -> None:
    """Make a dataset kept in memory the active one, without reading any file.

    ``source_id`` is kept: the last read stays done, so ``reading.read_chosen_part`` does not
    read the table picked again and take the place of the dataset chosen. Does nothing if it
    is already active.
    """
    if _DATASET_ID.get() == dataset_id:
        return
    _reset_dependent_state()
    _DATASET.set(dataset)
    _DATASET_ID.set(dataset_id)
    _SCHEMA.set(schema)


def clear_dataset() -> None:
    """Leave the session with no active dataset (it was dropped from memory).

    The upload stays processed, so the file still in the uploader is not read again.
    """
    _reset_dependent_state()
    _DATASET.set(None)
    _DATASET_ID.set(None)


# Reading it


def get_dataset() -> LoadedDataset | None:
    return _DATASET.get()


def require_dataset() -> LoadedDataset:
    """Active dataset, for pages that cannot work without one.

    Raises:
        RuntimeError: No dataset is loaded. Pages should check ``get_dataset()`` first and
            show a message instead.
    """
    dataset = _DATASET.get()
    if dataset is None:
        raise RuntimeError("No dataset loaded")
    return dataset


def get_dataset_id() -> str | None:
    return _DATASET_ID.get()


def require_dataset_id() -> str:
    """Id of the active dataset, for code that runs only when one is loaded.

    Raises:
        RuntimeError: No dataset is loaded.
    """
    dataset_id = _DATASET_ID.get()
    if dataset_id is None:
        raise RuntimeError("No dataset loaded")
    return dataset_id


def require_schema() -> Schema:
    """Schema of the active dataset, for code that runs only when one is loaded.

    Raises:
        RuntimeError: No schema was set (the Load page sets it with the dataset).
    """
    schema = _SCHEMA.get()
    if schema is None:
        raise RuntimeError("No schema for the active dataset")
    return schema


def set_schema(schema: Schema) -> None:
    _SCHEMA.set(schema)


def sync_switcher() -> None:
    """Point the sidebar selector at the active dataset. Call it before drawing the selector.

    The active dataset also changes from the Load page; without this the selector would keep
    showing the one picked before.
    """
    st.session_state[SWITCHER_WIDGET] = _DATASET_ID.get()


# Columns left out of Profile and Visualization


def get_skipped_columns() -> tuple[str, ...]:
    """Columns the user chose to skip (phone numbers, codes...), in dataset order."""
    return _SKIPPED.get()


def set_skipped_columns(names: Iterable[str]) -> None:
    _SKIPPED.set(tuple(names))


def _reset_dependent_state() -> None:
    """Clear everything derived from the active dataset."""
    widgets.forget_dataset_widgets()
    reset_slots()
