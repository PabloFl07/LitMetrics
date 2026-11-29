"""Unit tests of ``core/clean/history.py``: the FIFO history of saved cleaning reports."""

from datetime import datetime

from litmetrics.core.clean.history import EXPORTED, USED, ReportHistory, SavedReport


def _report(report_id: str, action: str = USED) -> SavedReport:
    """A saved report whose data is only what the history reads (the summary)."""
    return SavedReport(report_id, f"{report_id}.csv", datetime(2026, 1, 1), (action,), {})


def test_a_full_history_drops_the_oldest_first():
    """With the history full, saving one more removes the first one saved (FIFO).

    Case: the newest dropped instead of the oldest, or the history growing past its limit.
    Affects: core/clean/history.py (ReportHistory.save, entries)
    How: saves six reports in a history of five and reads the ids, newest first.
    """
    history = ReportHistory(5)
    for n in range(6):
        history.save(_report(f"r{n}"))
    assert [r.id for r in history.entries()] == ["r5", "r4", "r3", "r2", "r1"]


def test_saving_the_same_result_again_adds_the_action_not_an_entry():
    """Using and then exporting one result keeps one report, with both actions.

    Case: the same result filling two places of the history (and pushing out an older
    report), or the second save moving it ahead of newer ones.
    Affects: core/clean/history.py (ReportHistory.save)
    How: saves "a" used, "b", then "a" exported, and reads the entries.
    """
    history = ReportHistory(5)
    history.save(_report("a", USED))
    history.save(_report("b"))
    history.save(_report("a", EXPORTED))
    entries = history.entries()
    assert [r.id for r in entries] == ["b", "a"]
    assert entries[1].actions == (USED, EXPORTED)


def test_reports_can_be_removed_one_by_one_or_all():
    """A report can be deleted alone, and the history emptied.

    Case: deleting one removes another (same dataset), or a missing id raises.
    Affects: core/clean/history.py (ReportHistory.remove, clear)
    How: removes one of two reports, an unknown id, then clears.
    """
    history = ReportHistory(5)
    history.save(_report("a"))
    history.save(_report("b"))
    assert history.remove("a") and not history.remove("zzz")
    assert [r.id for r in history.entries()] == ["b"]
    history.clear()
    assert len(history) == 0
