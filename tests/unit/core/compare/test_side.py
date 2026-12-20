"""Unit tests of ``core/compare/side.py``: what is kept of one dataset between comparisons."""

import pandas as pd
from fixtures.compare_sides import side

from litmetrics.core import compare


def test_swapping_the_pair_measures_no_column_again(monkeypatch):
    """What depends on one dataset is measured once, whatever it is compared with.

    Case: results kept per pair, so a swap or another B samples and counts every column of A
    again; or a kept result read for another column.
    Affects: core/compare/side.py (KeptColumns), core/compare/table.py (compare_columns)
    How: compares A with B, forbids any new sample or count, and compares B with A: the same
    distances come out.
    """
    thresholds = compare.Thresholds(0.05, 0.15)
    frame = pd.DataFrame(
        {"n": range(40), "city": ["Vigo", "Lugo"] * 20, "note": [f"note {i}" for i in range(40)]}
    )
    a, b = side(frame), side(frame.assign(n=range(20, 60), city=["Vigo"] * 39 + ["Lugo"]))
    first = compare.compare_columns(a, b, ("n", "city", "note"), thresholds)

    def measured_again(*_args):
        raise AssertionError("a column was measured again")

    monkeypatch.setattr("litmetrics.core.compare.side._sampled", measured_again)
    monkeypatch.setattr("litmetrics.core.compare.side.measures.value_counts", measured_again)
    swapped = compare.compare_columns(b, a, ("n", "city", "note"), thresholds)
    assert {c.name: c.distance for c in swapped} == {c.name: c.distance for c in first}
    assert first[0].distance > 0


def test_counts_as_long_as_the_dataset_are_not_kept():
    """An id compared as text is counted, but its counts are not kept in memory.

    Case: an id whose type changed has one count per row: kept, each comparison holds as much
    memory as the column (R-C1).
    Affects: core/compare/side.py (KeptColumns.counts)
    How: counts a column with more distinct values than ``sample_rows`` and one with fewer.
    """
    one = side(pd.DataFrame({"id": range(50), "city": ["Vigo"] * 50}), sample_rows=10)
    assert len(one.counts("id")) == 50
    assert one.counts("id") is not one.counts("id")
    assert one.counts("city") is one.counts("city")
