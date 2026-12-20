"""Column table of the Profile page: what each column holds, described for its semantic type.

Two levels:
- ``column_overview``: one short row per column (type, missing, distinct values and the bars
  of a small chart);
- per-type tables (``numeric_stats``, ``categorical_stats``, ``datetime_stats``,
  ``text_stats``), each with only the measures that make sense for its type, and
  ``inspect_column`` with the row and the chart data of one column.

Every table is computed column by column, so a table of one column (the column inspector) costs
only that column and gives the same row as the whole table.

Cost on large datasets (docs/performance.md):
- Counts are exact; quantiles, histograms, skewness, text lengths and the outliers drawn come
  from a sample of the non-missing values of each column (R-P2). Results computed on a sample
  say so in the page.
- Numeric columns are summarised with numpy on their finite values, one column at a time
  (R-P8): 4x faster than the same measures on a DataFrame, with the memory of one column
  instead of several copies of all of them, and in threads when ``workers`` > 1.
- Missing and distinct values come from ``profile.BaseProfile`` instead of being counted again
  (R-P1).
- Date columns are already ``datetime64`` (``schema.apply_schema``): nothing here parses
  dates (R-L2).

Modules: ``tables`` (the per-type tables and the overview), ``bars`` (the small charts) and
``inspector`` (one column in detail). The measures themselves are in ``core/measures.py``, shared
with the other pages.
"""

from litmetrics.core.columns.bars import (
    Bars,
    bar_index,
    datetime_bars,
    numeric_bars,
    outlier_values,
    text_bars,
    top_bars,
)
from litmetrics.core.columns.inspector import (
    ColumnDetail,
    DetailLimits,
    inspect_column,
    text_examples,
)
from litmetrics.core.columns.tables import (
    CATEGORICAL_TYPES,
    DATE_TYPES,
    NUMERIC_STATS_COLUMNS,
    NUMERIC_TYPES,
    OVERVIEW_COLUMNS,
    TEXT_TYPES,
    categorical_stats,
    column_overview,
    datetime_stats,
    numeric_stats,
    shape_label,
    text_stats,
)

__all__ = [
    "CATEGORICAL_TYPES",
    "DATE_TYPES",
    "NUMERIC_STATS_COLUMNS",
    "NUMERIC_TYPES",
    "OVERVIEW_COLUMNS",
    "TEXT_TYPES",
    "Bars",
    "ColumnDetail",
    "DetailLimits",
    "bar_index",
    "categorical_stats",
    "column_overview",
    "datetime_bars",
    "datetime_stats",
    "inspect_column",
    "numeric_bars",
    "numeric_stats",
    "outlier_values",
    "shape_label",
    "text_bars",
    "text_examples",
    "text_stats",
    "top_bars",
]
