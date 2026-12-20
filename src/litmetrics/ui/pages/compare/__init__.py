"""Compare page: how another dataset in memory (B) differs from the active one (A).

From top to bottom:
- The pair: A (the reference, the active dataset), a button to swap them and the selector
  of B among the datasets kept in memory.
- Five summary cards, A -> B: rows, columns, missing cells, duplicate rows and memory.
- The columns panel, the most changed first, as a list (verdict, type and distance) or as a
  matrix of the change of the mean, median, std. dev. and p95. Columns only in one side go
  in its footer.
- The detail of the column picked: verdict, distance, a chart of A against B
  (distribution, cumulative or quantiles) and its measures; categories for categorical columns.

Modules: ``page`` (entry point, pair, summary), ``panel`` (columns panel), ``detail`` (one
column) and ``shared`` (the pair, verdicts and how values are written).

How it stays fast (docs/performance.md): the distances of every column are computed once per
pair (``cache.compare_columns``), with KS on a sample (R-P2), from what was already measured of
each dataset on its own (``cache.compare_side``); the detail of a column is
computed when it is opened (``cache.compare_column``); the summary reuses the base pass of
Profile (``cache.base_profile``). Charts receive bins and curves of a few points (R-V2).
"""

from litmetrics.ui.pages.compare.page import compare_page

__all__ = ["compare_page"]
