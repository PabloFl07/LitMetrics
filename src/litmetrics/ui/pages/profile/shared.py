"""What every tab of the Profile page shares: the active dataset, whole and without the
skipped columns (``active``), the "About this tab" expander and the note on sampled measures.
"""

import dataclasses
from typing import Any

import streamlit as st

from litmetrics.config import ComputeConfig
from litmetrics.core.io.base import LoadedDataset
from litmetrics.ui import opened, state
from litmetrics.ui.opened import OpenDataset


@dataclasses.dataclass(frozen=True, eq=False)
class Active:
    """The active dataset, whole and without the skipped columns.

    Attributes:
        whole: The whole dataset. Its id is the key of the measures of one column, which do not
            depend on the other columns: computed once, whatever the user skips.
        view: The dataset without the skipped columns: what the page describes. Its id is the
            key of what depends on the set of columns, such as duplicate rows.
    """

    whole: OpenDataset
    view: OpenDataset

    @property
    def view_tag(self) -> str:
        """Short text that changes with the skipped columns, for widget keys."""
        if self.view is self.whole:
            return "all"
        return self.view.dataset_id.removeprefix(f"{self.whole.dataset_id}-skip-")


def active() -> Active:
    """The active dataset, whole and without the skipped columns (see ``opened.active``)."""
    whole = opened.active()
    return Active(whole, opened.without(whole, state.get_skipped_columns()))


def about(body: str) -> None:
    """Collapsible explanation of a tab, for users new to data profiling."""
    with st.expander("About this tab", icon=":material/help:"):
        st.markdown(body)


def sample_note(dataset: LoadedDataset, what: str) -> None:
    """Say that ``what`` was computed on a sample, if the dataset is larger than the sample."""
    n = ComputeConfig.sample_rows
    if dataset.n_rows > n:
        st.caption(
            f":material/info: {what} computed on a random sample of up to {n:,} values "
            f"per column ({dataset.n_rows:,} rows in the dataset)."
        )


def metric(
    where: Any, label: str, value: Any, note: str | None = None, help_text: str | None = None
) -> None:
    """A metric whose ``note`` is a neutral remark under the value, not a rise or a fall."""
    where.metric(
        label, value, note, delta_color="off", delta_arrow="off", help=help_text, width="content"
    )
