"""Unit tests of ``core/clean/ops.py``: operations, their JSON form and ``Check``."""

import pandas as pd
import pytest

from litmetrics.core.clean import ops


@pytest.mark.parametrize(
    "op",
    [
        pytest.param(ops.MapValues("c", (("?", None), ("A", "B"))), id="pairs-with-none"),
        pytest.param(ops.SetMissingWhere(ops.Check("a", ">=", other="b")), id="nested-check"),
        pytest.param(ops.ClipWhere(ops.Check("a", "between", (0, 10))), id="check-with-tuple"),
        pytest.param(ops.DropDuplicates(), id="no-fields"),
        pytest.param(
            ops.Where(ops.DropRowsOutside("a", 0.0, 10.0), ops.Check("a", ">", 100)),
            id="nested-operation",
        ),
    ],
)
def test_json_round_trip_keeps_the_operation_and_its_key(op):
    """An operation read back from JSON is equal and has the same digest.

    Case: lists not turned back into tuples (unhashable), or a nested ``Check`` or operation
    read as a dict: the chained checkpoint keys would change between runs.
    Affects: core/clean/ops.py (Op.to_json, from_json, Op.digest)
    How: writes and reads each operation and compares it and its digest.
    """
    back = ops.from_json(op.to_json())
    assert back == op
    assert back.digest() == op.digest()
    hash(back)


@pytest.mark.parametrize(
    ("check", "broken"),
    [
        pytest.param(ops.Check("x", ">", 2), [True, False, False, False], id="greater"),
        pytest.param(ops.Check("x", "between", (2, 5)), [True, False, False, False], id="between"),
        pytest.param(ops.Check("x", "in", (1.0, 5.0)), [False, True, False, False], id="in"),
        pytest.param(ops.Check("x", ">=", other="y"), [False, True, False, False], id="columns"),
    ],
)
def test_check_never_breaks_on_missing_values(check, broken):
    """A check flags the values that break it and never a missing one.

    Case: ``NaN > 2`` is False, so "not ok" would flag every missing value as broken.
    Affects: core/clean/ops.py (Check.broken)
    How: a column with a missing value checked by each kind of operator.
    """
    df = pd.DataFrame({"x": [1.0, 3.0, None, 5.0], "y": [0.0, 4.0, 1.0, None]})
    assert check.broken(df).tolist() == broken


def test_set_missing_on_integers_keeps_the_others():
    """Making a value of an integer column missing keeps the other values exact.

    Case: ``where`` on ``int64`` failing or rounding big integers.
    Affects: core/clean/ops.py (SetMissing)
    How: blanks 999 in an ``int64`` column.
    """
    df = pd.DataFrame({"age": [30, 999, 41]})
    out = ops.SetMissing("age", (999.0,)).apply(df)
    assert out["age"].isna().tolist() == [False, True, False]
    assert out["age"].dropna().tolist() == [30, 41]
    assert df["age"].tolist() == [30, 999, 41]


@pytest.mark.parametrize(
    ("inner", "expected"),
    [
        pytest.param(ops.SetMissingOutside("x", 0.0, 10.0), [-5.0, 5.0, None, 200.0, None],
                     id="make-missing"),
        pytest.param(ops.Clip("x", 0.0, 10.0), [-5.0, 5.0, None, 200.0, 10.0], id="clip"),
        pytest.param(ops.DropRowsOutside("x", 0.0, 10.0), [-5.0, 5.0, None, 200.0],
                     id="drop-rows"),
    ],
)  # fmt: skip
def test_where_applies_only_to_the_values_that_meet_the_check(inner, expected):
    """A rule on each value changes only the values of the finding that meet its condition.

    Case: the operation applied to every value of the finding (the condition ignored), to
    values outside the finding that meet the condition, or to missing values.
    Affects: core/clean/ops.py (Where, Check.holds, rows of SetMissingOutside, Clip and
    DropRowsOutside)
    How: outliers outside 0-10, narrowed to those above 300: only 900 changes; -5 (an outlier
    below 300), 200 (below 300) and the missing value stay.
    """
    df = pd.DataFrame({"x": [-5.0, 5.0, None, 200.0, 900.0]})
    where = ops.Where(inner, ops.Check("x", ">", 300))
    out = where.apply(df)
    assert out["x"].astype("object").where(out["x"].notna(), None).tolist() == expected
    assert where.drops_rows == inner.drops_rows
    assert where.rows(df).sum() == 1


def test_where_on_categories_groups_only_the_chosen_values():
    """Grouping some rare categories keeps the other rare ones and the column's categories.

    Case: the inner operation dropping the categories of values left as they are (they
    become missing), or a category column turned into plain text.
    Affects: core/clean/ops.py (Where on categories, MapValues.rows)
    How: groups "x" and "y" as "Other" but only where the value is "x".
    """
    df = pd.DataFrame({"c": pd.Categorical(["a", "x", "y", "a", None])})
    inner = ops.MapValues("c", (("x", "Other"), ("y", "Other")))
    out = ops.Where(inner, ops.Check("c", "==", "x")).apply(df)
    assert out["c"].tolist()[:4] == ["a", "Other", "y", "a"]
    assert pd.isna(out["c"].iloc[4])
    assert isinstance(out["c"].dtype, pd.CategoricalDtype)


def test_drop_rows_in_drops_only_the_listed_values():
    """Dropping rare categories drops exactly their rows, never the missing ones.

    Case: ``isin`` against numbers in a text column (nothing dropped), or missing values
    dropped with them.
    Affects: core/clean/ops.py (DropRowsIn)
    How: drops "x" from a column with a missing value.
    """
    df = pd.DataFrame({"c": ["a", "x", None, "b"]})
    out = ops.DropRowsIn("c", ("x",)).apply(df)["c"]
    assert out.isna().tolist() == [False, True, False]
    assert out.dropna().tolist() == ["a", "b"]
