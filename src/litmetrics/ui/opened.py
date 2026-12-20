"""A dataset with what every page needs of it: its id, its data and its schema together, so a
cached result is never asked for with the id of one dataset and the data of another.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

import pandas as pd

from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.schema import Schema, drop_columns
from litmetrics.ui import cache, state


@dataclass(frozen=True, eq=False)
class OpenDataset:
    """One dataset kept in memory, or a view of it without some columns.

    Attributes:
        dataset_id: Key of its cached results.
        dataset: The dataset. Shared: never modify it.
        schema: Its semantic types.
    """

    dataset_id: str
    dataset: LoadedDataset
    schema: Schema

    @property
    def df(self) -> pd.DataFrame:
        return self.dataset.df


def active() -> OpenDataset:
    """The active dataset of the session. Raises if there is none: pages check it first.

    Fragments call it instead of receiving the data as arguments, so a fragment rerun always
    sees the current dataset (R-E2).
    """
    return OpenDataset(state.require_dataset_id(), state.require_dataset(), state.require_schema())


def without(whole: OpenDataset, skipped: Iterable[str]) -> OpenDataset:
    """``whole`` without the ``skipped`` columns, under an id of its own. No copy: the view
    shares the columns of the dataset. ``whole`` itself when there is nothing to leave out.
    """
    skipped = tuple(skipped)
    if not skipped:
        return whole
    df, schema = drop_columns(whole.df, whole.schema, skipped)
    view_id = cache.view_id(whole.dataset_id, skipped)
    return OpenDataset(view_id, replace(whole.dataset, df=df), schema)
