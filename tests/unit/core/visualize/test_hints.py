"""Unit tests of ``core/visualize/hints.py``: which columns a chart offers, and what the
filters can use.

Most tests run on ``chart_dataset`` (``samples.chart_frame`` typed by the Load pipeline), which
holds the columns the chart builder must tell apart: a row number, an all-missing column, free
text, a placeholder date and a correlated pair.
"""

from dataclasses import replace

import pandas as pd
from fixtures import samples
from fixtures.chart_limits import HINT_LIMITS

from litmetrics.core import visualize as viz
from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.schema import prepare_dataset

K = viz.ChartKind


def test_hints_offer_columns_in_dataset_order_and_rank_only_for_the_first_chart(chart_dataset):
    """Selectors follow the dataset; the ranking only picks the starting chart.

    Case: selectors sorted by a heuristic hide where a person's columns are, or a category
    with 60 values (free text to the schema) is offered as an axis.
    Affects: core/visualize/hints.py (column_hints, available_kinds)
    How: reads the categorical, ranked and left-out columns of ``chart_frame``.
    """
    _, hints = chart_dataset
    assert hints.categorical == ("plan", "churn")
    assert hints.ranked[:2] == ("churn", "plan")
    assert ("city", "free text") in hints.left_out
    assert hints.datetime == ("date",)
    assert set(hints.best_pair[:2]) == {"a", "b"}
    assert set(viz.available_kinds(hints)) == set(K)


def test_all_missing_numeric_column_is_not_offered(chart_dataset):
    """A numeric column without values is left out as "no values".

    Case: ``min != max`` is True for NaN, so a column without values was offered.
    Affects: core/visualize/hints.py (column_hints)
    How: checks ``empty`` (all NaN) is not numeric and is listed with its reason.
    """
    _, hints = chart_dataset
    assert "empty" not in hints.numeric
    assert ("empty", "no values") in hints.left_out


def test_row_counter_is_left_out_but_an_integer_measure_is_not(chart_dataset):
    """A 1..n integer is a row number even without "id" in its name; an income is a measure.

    Case: an integer measure whose values are almost all distinct (incomes) is taken for an
    id, or a row counter is offered as an axis.
    Affects: core/visualize/hints.py (column_hints), core/schema.py (is_row_number)
    How: checks ``row`` and ``id`` are left out with their reason and ``income`` is numeric.
    """
    _, hints = chart_dataset
    assert ("row", "row number") in hints.left_out
    assert ("id", "identifier") in hints.left_out
    assert {"a", "b", "income"} <= set(hints.numeric)


def test_best_pair_compares_only_the_first_columns():
    """Only the first ``HintLimits.pair_columns`` numeric columns are compared.

    Case: the correlation matrix of every numeric column (n²) on a wide dataset, or a
    literal limit that ignores the one given.
    Affects: core/visualize/hints.py (column_hints, _best_pair)
    How: with ``income, a, b`` in that order, the pair is ``income, a`` when only two are
    compared and ``a, b`` (the correlated one) when three are.
    """
    frame = samples.chart_frame()[["income", "a", "b"]]
    dataset, schema = prepare_dataset(LoadedDataset(frame, "pair.csv", "CSV"))
    two, three = (replace(HINT_LIMITS, pair_columns=n) for n in (2, 3))
    assert viz.column_hints(dataset.df, schema, two).best_pair[:2] == ("income", "a")
    assert set(viz.column_hints(dataset.df, schema, three).best_pair[:2]) == {"a", "b"}


def test_filters_offer_columns_the_chart_never_draws(chart_dataset):
    """Rows can be picked by any column with two values, also one that is never an axis.

    Case: a person cannot keep the rows of one city or of a range of ids because those
    columns are not offered for a chart, or an all-missing column gets a filter.
    Affects: core/visualize/hints.py (column_hints, ColumnHints.offer, _uncharted_offer)
    How: reads what a filter offers on each column of ``chart_frame``.
    """
    _, hints = chart_dataset
    assert hints.filter_columns == (
        "id", "a", "b", "plan", "churn", "city", "date", "row", "income"
    )  # fmt: skip
    assert isinstance(hints.offer("city"), viz.Values) and hints.offer("city").partial
    assert isinstance(hints.offer("plan"), viz.Values) and not hints.offer("plan").partial
    assert isinstance(hints.offer("id"), viz.Numbers)
    assert hints.offer("row") == viz.Numbers(1.0, 3_000.0, integer=True)
    assert isinstance(hints.offer("date"), viz.Dates)
    assert hints.offer("empty") is None


def test_free_text_filter_lists_only_the_most_frequent_values(chart_dataset):
    """A free text column lists at most ``HintLimits.filter_values`` values, most
    frequent first.

    Case: an id or text column with millions of values sent whole to a multiselect.
    Affects: core/visualize/hints.py (_uncharted_offer)
    How: limits the list to 5 and compares it with the top 5 of ``city``.
    """
    df, _ = chart_dataset
    schema = prepare_dataset(LoadedDataset(df, "c.csv", "CSV"))[1]
    hints = viz.column_hints(df, schema, replace(HINT_LIMITS, filter_values=5))
    top = df["city"].value_counts().index[:5]
    assert hints.offer("city").listed == tuple(top)


def test_infinite_values_do_not_set_the_ends_of_a_filter():
    """The range filter of a column with infinite values goes from its lowest to its highest
    finite one.

    Case: a slider up to infinity: the Visualization page failed with ``OverflowError``.
    Affects: core/visualize/hints.py (_ends)
    How: a column with ``inf`` and ``-inf`` among 1 to 4, and one with nothing else.
    """
    inf = float("inf")
    frame = pd.DataFrame({"x": [1.5, inf, 4.0, -inf], "all": [inf, -inf, inf, inf]})
    dataset, schema = prepare_dataset(LoadedDataset(frame, "i.csv", "CSV"))
    hints = viz.column_hints(dataset.df, schema, HINT_LIMITS)
    assert hints.offer("x") == viz.Numbers(1.5, 4.0, integer=False)
    assert ("all", "no values") in hints.left_out
