"""Unit tests of ``core/compare/detail.py``: the data behind the charts of one column."""

import numpy as np
import pandas as pd
import pytest
from fixtures.compare_sides import side

from litmetrics.core import compare
from litmetrics.core.schema import ColumnSchema, Schema, SemanticType

_SIZE = compare.DetailSize(bins=10, cdf_points=20, categories=2)


def _detail(a: list | pd.Series, b: list | pd.Series, kind: SemanticType):
    """The detail of a column "x" of type ``kind`` holding ``a`` and ``b``."""
    schema = Schema((ColumnSchema("x", "", kind),))
    sides = (side(pd.DataFrame({"x": values}), schema) for values in (a, b))
    return compare.compare_column(*sides, "x", _SIZE)


def test_a_column_with_no_values_in_b_is_a_large_change():
    """A column emptied in B moved every value, and comparing it does not fail.

    Case: KS or the quantiles of an all-missing column raise, and the page breaks.
    Affects: core/compare/detail.py (compare_column), core/compare/side.py (values)
    How: B keeps the column but with every value missing.
    """
    detail = _detail([1.5, 2.5, 3.5, 4.5] * 10, [np.nan] * 40, SemanticType.NUMERIC)
    assert detail.gap.distance == 1.0
    assert sum(detail.hist_a) == pytest.approx(1.0)
    assert sum(detail.hist_b) == 0


def test_numeric_detail_puts_a_and_b_on_the_same_bins():
    """The histograms share their bins, each adds up to 100%, and the curves end at 100%.

    Case: bins computed per side (bars of A and B that do not line up), or shares of the
    rows of both sides together.
    Affects: core/compare/detail.py (compare_column, shared_histogram, cumulative_shares)
    How: A = 0..99, B = 149..50, not sorted; checks the edges, the sums and the measures.
    """
    detail = _detail(np.arange(100.0), np.arange(50.0, 150.0)[::-1], SemanticType.NUMERIC)
    assert detail.hist_edges[0] == 0 and detail.hist_edges[-1] == 149
    assert len(detail.hist_a) == len(detail.hist_b) == 10
    assert sum(detail.hist_a) == pytest.approx(1.0) and sum(detail.hist_b) == pytest.approx(1.0)
    assert detail.cdf_a[-1] == detail.cdf_b[-1] == 1.0
    assert detail.gap.distance == pytest.approx(0.5)
    mean = next(m for m in detail.measures if m.key == "mean")
    assert (mean.a, mean.b, mean.diff) == (49.5, 99.5, 50.0)
    assert mean.change == pytest.approx(50 / 49.5)


def test_dates_with_a_timezone_are_compared_as_seconds():
    """Dates with a timezone are compared like naive ones, as seconds.

    Case: a timezone-aware column cannot be cast to integers and the detail raises.
    Affects: core/compare/detail.py (compare_column), core/compare/side.py (_seconds)
    How: the same 10 days in UTC on both sides, B shifted by one day.
    """
    days = pd.date_range("2025-01-01", periods=10, freq="D", tz="UTC")
    detail = _detail(days, days + pd.Timedelta(days=1), SemanticType.DATETIME)
    assert detail.value_kind == "date"
    assert detail.gap.distance == pytest.approx(0.1)
    assert next(m for m in detail.measures if m.key == "median").diff == 86_400


def test_category_table_lists_categories_gone_from_b():
    """Categories missing from B are listed at 0%, and the cut counts what it leaves out.

    Case: categories taken from B only, so the ones that disappeared (the change the user
    looks for) are not in the table.
    Affects: core/compare/detail.py (compare_column, category_shares)
    How: "Lugo" is only in A; the table keeps the 2 largest categories of 3.
    """
    a = ["Lugo"] * 6 + ["Vigo"] * 3 + ["Tui"]
    detail = _detail(a, ["Vigo"] * 9 + ["Tui"], SemanticType.CATEGORICAL)
    table = detail.table.set_index("category")
    assert list(table.index) == ["Vigo", "Lugo"]
    assert (table.loc["Lugo", "pct_a"], table.loc["Lugo", "pct_b"]) == (60.0, 0.0)
    assert table.loc["Vigo", "change_pp"] == pytest.approx(60.0)
    assert detail.others == 1
