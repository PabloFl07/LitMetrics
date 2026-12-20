"""What the Visualization page draws, as data: what a chart shows, aggregated from the dataset, and
how it looks.

Pure: no Streamlit. ``chart_data(df, spec, limits)`` turns the dataset into the small, aggregated
``ChartData`` that a chart draws (R-V1, R-V2 in docs/performance.md). Everything that changes
the numbers is in ``DataSpec``, a frozen dataclass that is the cache key (R-V3), row filters
included (R-V8); everything about the look (colors, title, legend) is in ``StyleSpec``, so
changing the look never touches pandas.

The page is a chart builder: the person picks the kind, the columns and the look. This package
only gives it what to offer and where to start. One module per concern, all re-exported here,
so callers use ``visualize.<name>``:

- ``spec``: chart kinds, ``ROLES`` (for each kind, which columns it takes and of which semantic
  types; the editor is generated from this table), row filters, ``DataSpec``, ``ChartData``
  and ``describe`` (default title).
- ``style``: ``StyleSpec`` and which kinds each of its options changes.
- ``limits``: ``ChartLimits`` and ``HintLimits``, how much is read and drawn; given by the caller.
- ``hints``: ``column_hints``, for each column whether it can go in a chart (constant, empty and
  row number columns cannot) and what a filter on it offers; ``available_kinds``;
  ``default_spec``, a reasonable first chart of a kind, never a recommendation.
- ``saved``: a chart as a JSON file, and how one saved from another dataset is adapted to the
  current one.
- ``data``: ``chart_data`` and ``to_frame``; with ``axes`` and ``filters``, the only code that
  reads rows.
"""

from litmetrics.core.visualize.data import chart_data, to_frame
from litmetrics.core.visualize.hints import (
    ColumnHint,
    ColumnHints,
    Dates,
    FilterOffer,
    Numbers,
    Values,
    available_kinds,
    column_hints,
    default_spec,
)
from litmetrics.core.visualize.limits import ChartLimits, HintLimits
from litmetrics.core.visualize.saved import (
    chart_json,
    config_file_name,
    fit_to_dataset,
    parse_chart,
    spec_from_dict,
    spec_to_dict,
)
from litmetrics.core.visualize.spec import (
    AGGREGATIONS,
    AXIS_INTERVALS,
    DEFAULT_AGGREGATIONS,
    HISTOGRAM_BINS,
    MIN_ROWS,
    ROLES,
    Accepts,
    Agg,
    ChartData,
    ChartKind,
    DataSpec,
    DateFilter,
    RangeFilter,
    Role,
    RowFilter,
    Series,
    TimeUnit,
    ValuesFilter,
    describe,
)
from litmetrics.core.visualize.style import (
    HEIGHTS,
    MAX_DECIMALS,
    AxisFormat,
    ChartSize,
    SortOrder,
    StyleSpec,
    applies,
    style_from_dict,
    style_to_dict,
)

__all__ = [
    "AGGREGATIONS",
    "AXIS_INTERVALS",
    "DEFAULT_AGGREGATIONS",
    "HEIGHTS",
    "HISTOGRAM_BINS",
    "MAX_DECIMALS",
    "MIN_ROWS",
    "ROLES",
    "Accepts",
    "Agg",
    "AxisFormat",
    "ChartData",
    "ChartKind",
    "ChartLimits",
    "ChartSize",
    "ColumnHint",
    "ColumnHints",
    "DataSpec",
    "DateFilter",
    "Dates",
    "FilterOffer",
    "HintLimits",
    "Numbers",
    "RangeFilter",
    "Role",
    "RowFilter",
    "Series",
    "SortOrder",
    "StyleSpec",
    "TimeUnit",
    "Values",
    "ValuesFilter",
    "applies",
    "available_kinds",
    "chart_data",
    "chart_json",
    "column_hints",
    "config_file_name",
    "default_spec",
    "describe",
    "fit_to_dataset",
    "parse_chart",
    "spec_from_dict",
    "spec_to_dict",
    "style_from_dict",
    "style_to_dict",
    "to_frame",
]
