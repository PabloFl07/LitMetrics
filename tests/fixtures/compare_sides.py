"""Sides of a comparison (``core/compare``) built from a DataFrame, as ``ui/cache.py`` does."""

import pandas as pd

from litmetrics.core import columns, compare
from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.schema import Schema, prepare_dataset


def side(df: pd.DataFrame, schema: Schema | None = None, sample_rows: int = 200_000):
    """``df`` as one side: typed as the Load page types a file, or as it is with ``schema``.

    With its own numeric table and nothing kept yet, so a test sees every value computed.
    """
    if schema is None:
        dataset, schema = prepare_dataset(LoadedDataset(df, "x.csv", "CSV"))
        df = dataset.df
    names = schema.names_of(columns.NUMERIC_TYPES)
    stats = columns.numeric_stats(df, names, sample_rows)
    return compare.Side(df, schema, stats, compare.KeptColumns(8, sample_rows))
