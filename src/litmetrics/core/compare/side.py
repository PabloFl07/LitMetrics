"""One dataset of a comparison, and what Compare measures on it alone.

A sample of 200,000 values or the counts of a category depend on one dataset, not on the pair:
kept in ``KeptColumns`` (one per dataset), they are reused by the table of columns, the detail of
each one, the swapped pair and any other dataset compared with it.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from litmetrics.core import measures
from litmetrics.core.compare.structure import ValueKind
from litmetrics.core.sampling import sample_array
from litmetrics.core.schema import Schema
from litmetrics.core.store import BoundedStore
from litmetrics.core.values import as_integers, is_number


class KeptColumns:
    """Results of the columns of one dataset, the last ones used. Safe between threads.

    Never holds the dataset itself, nor anything as long as its rows: samples are bounded
    by ``sample_rows``, and so are the counts kept.

    Args:
        max_columns: Columns kept of each kind of result (a sample takes 1.6 MB).
        sample_rows: Values sampled per column (R-P2).
    """

    def __init__(self, max_columns: int, sample_rows: int) -> None:
        self.sample_rows = sample_rows
        self._values: BoundedStore[tuple[str, ValueKind], np.ndarray] = BoundedStore(max_columns)
        self._counts: BoundedStore[str, pd.Series] = BoundedStore(max_columns)

    def values(self, df: pd.DataFrame, name: str, kind: ValueKind) -> np.ndarray:
        """See ``Side.values``."""
        key = (name, kind)
        if (kept := self._values.get(key)) is None:
            kept = np.sort(_sampled(df[name], kind, self.sample_rows))
            # Shared by every caller: an accidental change must fail, not spoil the others.
            kept.flags.writeable = False
            self._values.put(key, kept)
        return kept

    def counts(self, df: pd.DataFrame, name: str) -> pd.Series:
        """See ``Side.counts``."""
        if (kept := self._counts.get(name)) is None:
            column = df[name]
            if is_number(column):  # 1, not 1.0, also when the column has missing values
                column = as_integers(column.dropna())
            kept = measures.value_counts(column)
            # An id compared as text (its type changed) has as many values as rows.
            if len(kept) <= self.sample_rows:
                self._counts.put(name, kept)
        return kept


@dataclass(frozen=True, eq=False)
class Side:
    """One dataset of the pair.

    Attributes:
        df: The whole dataset. Never modified.
        schema: Its semantic types.
        stats: ``columns.numeric_stats`` of its numeric columns, the table Profile shows:
            Compare and Profile give the same numbers for the same column.
        kept: Its results so far. The same object for every ``Side`` of the dataset.
    """

    df: pd.DataFrame
    schema: Schema
    stats: pd.DataFrame
    kept: KeptColumns

    def values(self, name: str, kind: ValueKind) -> np.ndarray:
        """Values of column ``name`` that KS compares, as sorted ``float64``: finite numbers,
        dates as seconds or text lengths, from a sample of the ones present (R-P2).
        """
        return self.kept.values(self.df, name, kind)

    def counts(self, name: str) -> pd.Series:
        """Rows of each distinct value of column ``name``, as text (``measures.value_counts``)."""
        return self.kept.counts(self.df, name)

    def stats_of(self, name: str) -> pd.Series:
        """The row of ``stats`` of numeric column ``name``."""
        return self.stats.loc[self.stats["column"] == name].iloc[0]


def _sampled(series: pd.Series, kind: ValueKind, n: int) -> np.ndarray:
    if kind == "number":
        return measures.numeric_sample(series, n)
    if kind == "date":
        return sample_array(_seconds(series), n)
    lengths = measures.text_lengths(measures.sample_values(series, n))
    return lengths.to_numpy(dtype="float64")


def _seconds(series: pd.Series) -> np.ndarray:
    """Non-missing dates of a column as seconds since 1970, in UTC when they have a timezone.

    In seconds, not nanoseconds: placeholder dates (9999-12-31) only fit in coarse units.
    """
    values = measures.datetime_values(series)
    if values.empty:
        return np.array([], dtype="float64")
    if values.dt.tz is not None:
        values = values.dt.tz_convert("UTC").dt.tz_localize(None)
    return values.dt.as_unit("s").astype("int64").to_numpy(dtype="float64")
