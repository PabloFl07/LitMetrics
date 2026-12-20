"""Two datasets compared: which columns they share, and how much each shared column changed.

A is the reference and B the dataset compared with it. Each common column gets one distance
from 0 (same values) to 1 (nothing in common), measured for its semantic type:

| Type | Distance |
|---|---|
| Numeric | Kolmogorov-Smirnov (KS): largest gap between the cumulative shares of A and B |
| Date | KS over the dates as seconds |
| Categorical, boolean | Total variation distance (TVD): share of rows that would have to change |
| Text | KS over the length of the values ("length only": the words are not compared) |
| Identifier | Share of the distinct values that are not in both (1 - Jaccard) |

Both KS and TVD read as "share of the values that moved", so one pair of thresholds gives the
verdict of every column (``Thresholds``). A column whose type differs between A and B is compared
as categorical: the values as text.

Modules, from the bottom up:

    distances.py   the distances, on arrays and counts of values
    structure.py   common columns, and the ``Method`` each one is compared with
    side.py        ``Side``: what is measured on one dataset alone, kept to be reused
    table.py       every common column: distance, verdict and change of the key measures
    detail.py      one column: the data of its charts and tables

Only what needs both datasets is computed per pair: the distance, the bins and curves shared by
A and B, and the differences. The rest belongs to one side (samples, counts, the numeric table of
Profile) and is computed once per dataset, so swapping A and B or changing B reuses it.

Built for large datasets (docs/performance.md): KS runs on a sample per side (R-P2), the same one
as Profile's quantiles; categories are counted on every row, once per column; KS sorts numpy
arrays, which releases the GIL, one column per thread (R-P8).
"""

from litmetrics.core.compare.detail import (
    CategoryComparison,
    ColumnComparison,
    DetailSize,
    DistributionComparison,
    IdentifierComparison,
    MeasureChange,
    compare_column,
)
from litmetrics.core.compare.distances import KsResult, ks_distance, shared_values, tvd
from litmetrics.core.compare.side import KeptColumns, Side
from litmetrics.core.compare.structure import (
    Method,
    Structure,
    ValueKind,
    compare_structure,
    comparison_type,
    method_of,
)
from litmetrics.core.compare.table import (
    CHANGE_MEASURES,
    ColumnChange,
    Thresholds,
    Verdict,
    compare_columns,
    relative_change,
)

__all__ = [
    "CHANGE_MEASURES",
    "CategoryComparison",
    "ColumnChange",
    "ColumnComparison",
    "DetailSize",
    "DistributionComparison",
    "IdentifierComparison",
    "KeptColumns",
    "KsResult",
    "MeasureChange",
    "Method",
    "Side",
    "Structure",
    "Thresholds",
    "ValueKind",
    "Verdict",
    "compare_column",
    "compare_columns",
    "compare_structure",
    "comparison_type",
    "ks_distance",
    "method_of",
    "relative_change",
    "shared_values",
    "tvd",
]
