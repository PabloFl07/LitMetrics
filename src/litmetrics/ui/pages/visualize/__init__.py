"""Visualization page: build a chart of the active dataset. The person picks the kind, the
columns, the rows and the look; the page never suggests charts.

From top to bottom: "Skip columns" (shared with Profile), the chart kinds the dataset has
columns for, and the editor (Data, Filters and Style tabs, Reset, Save / load) next to the
chart, its notes and the data behind it. Filters are a list the person adds to, one card each,
on any column with two values or more, drawn in the chart or not.

How it stays fast (docs/performance.md, section Visualization):
- Data and look are apart (R-V1): ``core/visualize/`` aggregates what ``DataSpec`` says,
  cached in ``cache.chart_data`` (R-V3, filters included: R-V8); ``ui/charts/builder.py``
  builds the option from it and ``StyleSpec`` on every run, without touching pandas.
- The editor and the chart are one ``st.fragment`` (R-V4), drawn with one chart key (R-V5).
- Only aggregated or sampled data reaches the browser (R-V2, limits in ``VisualizeConfig``).

Streamlit drops the state of a widget that is not drawn, so the options of each chart kind are
kept with ``state.kept_widget`` and come back when the kind is drawn again.

Modules: ``page`` (entry point, kinds, chart and its data), ``data_controls``, ``filters`` and
``style_controls`` (the tabs of the editor), ``configuration`` (Reset, Save / load) and ``keys``
(the keys of the widgets).
"""

from litmetrics.ui.pages.visualize.page import visualize_page

__all__ = ["visualize_page"]
