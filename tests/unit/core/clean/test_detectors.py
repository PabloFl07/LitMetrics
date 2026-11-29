"""Unit tests of ``core/clean/detectors.py``: detectors whose thresholds have edge cases.
Unit level: one detector on a small frame and its ``StatsBook``."""

import pandas as pd
import pytest

from litmetrics.core.clean.detectors import OTHER, SKIP, Context, infrequent, outliers
from litmetrics.core.clean.stats import StatsBook


def _infrequent(values: list[str | None]) -> list:
    df = pd.DataFrame({"c": pd.Series(values, dtype="category")})
    return infrequent(df, StatsBook.of(df), Context())


def test_rare_categories_are_found_and_left_alone_by_default():
    """A category in a handful of rows of a short list is flagged, and nothing changes alone.

    Case: a typo that survived ("Vgo") never reported, or rare values changed with no rule
    or decision.
    Affects: core/clean/detectors.py (infrequent)
    How: 3 categories of ~330 rows each plus two values in one row each.
    """
    (found,) = _infrequent(["Vigo"] * 330 + ["Lugo"] * 330 + ["Ourense"] * 330 + ["Vgo", "?x"])
    assert found.key == "infrequent/c"
    assert found.affected == 2
    assert found.default == SKIP
    assert set(found.actions) == {"set_missing", "drop_rows", "group", SKIP}
    group = found.choice("group").op
    assert dict(group.pairs) == {"Vgo": OTHER, "?x": OTHER}


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([f"name {i}" for i in range(300)], id="long-tail"),
        pytest.param(["a"] * 500 + ["b"] * 500, id="two-values"),
        pytest.param(["a"] * 400 + ["b"] * 400 + ["c"] * 200 + [None] * 50, id="none-rare"),
        pytest.param([], id="empty"),
    ],
)
def test_columns_without_a_few_odd_values_are_not_flagged(values):
    """Free text, yes/no-like columns, balanced lists and empty columns raise nothing.

    Case: every value of a list of names flagged as rare, or a crash on an empty column.
    Affects: core/clean/detectors.py (infrequent)
    How: runs the detector on each column.
    """
    assert _infrequent(values) == []


def test_outlier_range_and_threshold_are_emphasized_as_written_in_the_reason():
    """The limits of an outlier range and its threshold are marked for bold exactly as the
    reason writes them.

    Case: ``emphasis`` formatted unlike the reason ("5523.0" against "5523"), so the Cleaning
    page finds nothing to bold and shows the limits as plain text.
    Affects: core/clean/detectors.py (outliers, Finding.emphasis)
    How: 200 values around 1 000 and one of 40 000; checks the three emphasized parts are in
    the reason.
    """
    df = pd.DataFrame({"spend": [1000.0 + (i * 37) % 200 for i in range(200)] + [40000.0]})
    (found,) = outliers(df, StatsBook.of(df), Context())
    assert len(found.emphasis) == 3
    assert all(part in found.reason for part in found.emphasis)
