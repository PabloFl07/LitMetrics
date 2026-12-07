"""Unit tests of ``core/compare.py``: distances, verdicts and the data of the Compare page.

Unit level: DataFrames built here or from ``fixtures/samples.py``, no Streamlit. Distances are
checked against values worked out by hand, since a wrong distance looks plausible on screen.
"""

import numpy as np
import pandas as pd
import pytest
from fixtures.samples import clean_frame, original_frame

from litmetrics.core import compare
from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.schema import SemanticType, infer_schema, prepare_dataset

# Thresholds of the verdict, as in ``CompareConfig``.
_SAME, _LARGE = 0.05, 0.15


def _prepared(df: pd.DataFrame):
    """``df`` typed as the Load page types a file: (DataFrame, Schema)."""
    dataset, schema = prepare_dataset(LoadedDataset(df, "x.csv", "CSV"))
    return dataset.df, schema


def _compare_all(df_a: pd.DataFrame, df_b: pd.DataFrame) -> pd.DataFrame:
    """``compare_columns`` of every common column of two typed frames."""
    (a, schema_a), (b, schema_b) = _prepared(df_a), _prepared(df_b)
    common = compare.compare_structure(schema_a, schema_b).common
    return compare.compare_columns(
        a, b, schema_a, schema_b, common, sample_rows=200_000, same_below=_SAME, large_above=_LARGE
    )


# Distances


def test_ks_distance_is_the_largest_gap_between_cumulative_shares():
    """KS is the largest gap between the shares of A and B at or below a value, and says where.

    Case: ``searchsorted`` with ``side="left"`` counts the value itself out, which shifts every
    share by one value and gives 0.25 here instead of 0.5.
    Affects: core/compare.py (ks_distance)
    How: A = 1..4, B = 3..6: at 2, A has 50% of its values and B none.
    """
    result = compare.ks_distance(np.array([1.0, 2, 3, 4]), np.array([3.0, 4, 5, 6]))
    assert result.distance == pytest.approx(0.5)
    assert (result.at, result.share_a, result.share_b) == (2.0, 0.5, 0.0)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1.0, 2.0, 3.0], [3.0, 1.0, 2.0], 0.0),
        ([1.0, 2.0], [10.0, 20.0], 1.0),
        ([], [], 0.0),
        ([1.0], [], 1.0),
    ],
    ids=["same-values-any-order", "disjoint", "both-empty", "one-side-empty"],
)
def test_ks_distance_edge_cases(a, b, expected):
    """Same values give 0, values that never overlap 1, and an empty side does not crash.

    Case: unsorted input read as sorted, or ``max()`` of an empty array when a column has no
    values in one of the files.
    Affects: core/compare.py (ks_distance)
    How: compares pairs of small arrays with known distances.
    """
    assert compare.ks_distance(np.array(a), np.array(b)).distance == pytest.approx(expected)


def test_tvd_counts_categories_missing_from_one_side():
    """A category that disappears from B counts as moved rows.

    Case: shares aligned on the categories of B only: "y" is dropped and the distance is 0.
    Affects: core/compare.py (tvd)
    How: A is half "x" and half "y", B is all "x": half the rows must change, TVD = 0.5.
    """
    a = pd.Series({"x": 5, "y": 5})
    b = pd.Series({"x": 10})
    assert compare.tvd(a, b) == pytest.approx(0.5)
    assert compare.tvd(b, a) == pytest.approx(0.5)


def test_shared_values_match_ids_stored_as_numbers_and_as_text():
    """Ids read as numbers in one file and as text in the other are still the same ids.

    Case: comparing ``1`` with ``"1"`` finds nothing in common, and every id looks new.
    Affects: core/compare.py (shared_values)
    How: A holds 1, 2, 3 as integers, B holds "2", "3", "4" as text: 3 and 3 distinct, 2 shared.
    """
    a = pd.Series([1, 2, 3, 3])
    b = pd.Series(["2", "3", "4", None])
    assert compare.shared_values(a, b) == (3, 3, 2)


# Verdict, structure and types


@pytest.mark.parametrize(
    ("distance", "expected"),
    [
        (0.0, "Same"),
        (0.0499, "Same"),
        (0.05, "Small change"),
        (0.15, "Small change"),
        (0.1501, "Large change"),
        (1.0, "Large change"),
    ],
    ids=["zero", "just-below-same", "at-same", "at-large", "just-above-large", "one"],
)
def test_verdict_bounds(distance, expected):
    """Same < 0.05 <= Small change <= 0.15 < Large change, as the page explains it.

    Case: ``<=`` and ``<`` swapped at a bound, so a column at exactly 0.05 says "Same".
    Affects: core/compare.py (verdict)
    How: checks the verdict on both sides of each threshold.
    """
    assert compare.verdict(distance, _SAME, _LARGE) == expected


def test_structure_keeps_the_order_of_each_side():
    """Common and A-only columns follow A; B-only columns follow B.

    Case: columns gathered in a set come out in a different order on every run.
    Affects: core/compare.py (compare_structure)
    How: A = (b, a, c), B = (d, a, b): common (b, a), only in A (c), only in B (d).
    """
    schema_a = infer_schema(pd.DataFrame({"b": [1], "a": [1], "c": [1]}))
    schema_b = infer_schema(pd.DataFrame({"d": [1], "a": [1], "b": [1]}))
    structure = compare.compare_structure(schema_a, schema_b)
    assert structure == compare.Structure(("b", "a"), ("c",), ("d",))


def test_a_column_whose_type_changed_is_compared_as_categories():
    """ "yes" / "no" written as 1 / 0 is a change, not two unrelated distributions.

    Case: KS run on a boolean that became a number fails, or compares nothing.
    Affects: core/compare.py (comparison_type)
    How: checks the type of a changed and of an unchanged column.
    """
    changed = compare.comparison_type(SemanticType.BOOLEAN, SemanticType.NUMERIC)
    assert changed is SemanticType.CATEGORICAL
    same = compare.comparison_type(SemanticType.NUMERIC, SemanticType.NUMERIC)
    assert same is SemanticType.NUMERIC


def test_relative_change_is_undefined_when_a_is_zero():
    """A change relative to 0 has no meaning: NaN, not an infinite percentage.

    Case: a mean of 0 in A turns any change into ``inf``, shown as "+inf%" in the matrix.
    Affects: core/compare.py (relative_change)
    How: checks a normal change, one from 0 and one from a negative value.
    """
    assert compare.relative_change(200.0, 250.0) == pytest.approx(0.25)
    assert np.isnan(compare.relative_change(0.0, 5.0))
    assert compare.relative_change(-10.0, -5.0) == pytest.approx(0.5)


# Every column


def test_a_dataset_compared_with_itself_is_the_same_everywhere():
    """Every column of a dataset against itself has distance 0 and no change.

    Case: A and B sampled on different rows, or a bias in a distance, so identical data
    shows up as changed.
    Affects: core/compare.py (compare_columns, ks_distance, tvd, shared_values)
    How: compares ``original_frame`` with itself, typed as a loaded file.
    """
    table = _compare_all(original_frame(), original_frame())
    assert (table["distance"] == 0).all()
    assert (table["verdict"] == "Same").all()
    assert table.loc[table["column"] == "price", "mean_change"].item() == 0


def test_cleaned_file_shows_what_the_cleaning_changed():
    """The original and the cleaned file differ where the cleaning acted, and only there.

    Case: the column with a new type, or the filled prices, come out "Same"; or the table is
    not sorted from the most changed column.
    Affects: core/compare.py (compare_columns)
    How: compares ``original_frame`` with ``clean_frame`` (duplicates dropped, prices filled
    with the median, ``paid`` written as 1 / 0).
    """
    table = _compare_all(original_frame(), clean_frame())
    by_column = table.set_index("column")
    assert by_column.loc["paid", "verdict"] == "Large change"
    assert by_column.loc["paid", "compared_as"] == "categorical"
    assert by_column.loc["price", "verdict"] != "Same"
    assert by_column.loc["city", "verdict"] == "Same"
    assert list(table["distance"]) == sorted(table["distance"], reverse=True)
    # Numeric measures only for numeric columns.
    assert by_column.loc["city", ["mean_change", "p95_change"]].isna().all()
    assert not np.isnan(by_column.loc["price", "mean_change"])


def test_a_column_with_no_values_in_b_is_a_large_change():
    """A column emptied in B moved every value, and comparing it does not fail.

    Case: KS or the quantiles of an all-missing column raise, and the page breaks.
    Affects: core/compare.py (compare_columns, compare_column)
    How: B keeps the column but with every value missing.
    """
    a = pd.DataFrame({"amount": [1.5, 2.5, 3.5, 4.5] * 10})
    b = a.assign(amount=np.nan)
    schema = infer_schema(a)
    table = compare.compare_columns(
        a, b, schema, schema, ("amount",), sample_rows=100, same_below=_SAME, large_above=_LARGE
    )
    assert table["distance"].item() == 1.0
    detail = compare.compare_column(
        a, b, "amount", SemanticType.NUMERIC,
        sample_rows=100, bins=5, cdf_points=10, top_categories=5,
    )  # fmt: skip
    assert sum(detail.hist_a) == pytest.approx(1.0)
    assert sum(detail.hist_b) == 0


# One column


def test_numeric_detail_puts_a_and_b_on_the_same_bins():
    """The histograms share their bins, each adds up to 100%, and the curves end at 100%.

    Case: bins computed per side (bars of A and B that do not line up), or shares of the
    rows of both sides together.
    Affects: core/compare.py (compare_column, shared_histogram, cumulative_shares)
    How: A = 0..99, B = 50..149; checks the edges, the sums and the measures table.
    """
    a = pd.DataFrame({"x": np.arange(100.0)})
    b = pd.DataFrame({"x": np.arange(50.0, 150.0)})
    detail = compare.compare_column(
        a, b, "x", SemanticType.NUMERIC, sample_rows=1_000, bins=10, cdf_points=20,
        top_categories=5,
    )  # fmt: skip
    assert detail.hist_edges[0] == 0 and detail.hist_edges[-1] == 149
    assert len(detail.hist_a) == len(detail.hist_b) == 10
    assert sum(detail.hist_a) == pytest.approx(1.0) and sum(detail.hist_b) == pytest.approx(1.0)
    assert detail.cdf_a[-1] == detail.cdf_b[-1] == 1.0
    assert detail.distance == pytest.approx(0.5)
    mean = detail.measures.set_index("measure").loc["Mean"]
    assert (mean["a"], mean["b"], mean["diff"]) == (49.5, 99.5, 50.0)
    assert mean["change"] == pytest.approx(50 / 49.5)


def test_dates_with_a_timezone_are_compared_as_seconds():
    """Dates with a timezone are compared like naive ones, as seconds.

    Case: a timezone-aware column cannot be cast to integers and the detail raises.
    Affects: core/compare.py (compare_column, compared_values, _seconds)
    How: the same 10 days in UTC on both sides, B shifted by one day.
    """
    days = pd.date_range("2025-01-01", periods=10, freq="D", tz="UTC")
    a = pd.DataFrame({"when": days})
    b = pd.DataFrame({"when": days + pd.Timedelta(days=1)})
    detail = compare.compare_column(
        a, b, "when", SemanticType.DATETIME, sample_rows=100, bins=5, cdf_points=10,
        top_categories=5,
    )  # fmt: skip
    assert detail.value_kind == "date"
    assert detail.distance == pytest.approx(0.1)
    diff = detail.measures.set_index("measure").loc["Median", "diff"]
    assert diff == 86_400


def test_category_table_lists_categories_gone_from_b():
    """Categories missing from B are listed at 0%, and the cut counts what it leaves out.

    Case: categories taken from B only, so the ones that disappeared (the change the user
    looks for) are not in the table.
    Affects: core/compare.py (compare_column, category_shares)
    How: "Lugo" is only in A; the table keeps the 2 largest categories of 3.
    """
    a = pd.DataFrame({"city": ["Lugo"] * 6 + ["Vigo"] * 3 + ["Tui"]})
    b = pd.DataFrame({"city": ["Vigo"] * 9 + ["Tui"]})
    detail = compare.compare_column(
        a, b, "city", SemanticType.CATEGORICAL, sample_rows=100, bins=5, cdf_points=10,
        top_categories=2,
    )  # fmt: skip
    table = detail.categories.set_index("category")
    assert list(table.index) == ["Vigo", "Lugo"]
    assert (table.loc["Lugo", "pct_a"], table.loc["Lugo", "pct_b"]) == (60.0, 0.0)
    assert table.loc["Vigo", "change_pp"] == pytest.approx(60.0)
    assert detail.other_categories == 1
    assert detail.distance == pytest.approx(0.6)
