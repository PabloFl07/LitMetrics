"""History of cleaning reports: the last few results the user kept, to download later.

A report is saved when the user acts on a clean dataset (uses it, or exports it), not on every
run: those are the results worth reviewing. What is kept is the report's data
(``report.build``), small and independent of the run's DataFrames, so it can be rendered in
any format later (``report.render_*``).

The history holds at most ``max_entries`` reports; a new one pushes the oldest out (FIFO).
Saving the same result again (same ``id``: the run's final state key) does not add another
entry: it records the new action on the one already kept.

The app shares one history between sessions, like the dataset library (``core/store.py``).
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from litmetrics.core.store import BoundedStore

# What the user did with the clean dataset of a report (``SavedReport.actions``).
USED, EXPORTED = "used", "exported"


@dataclass(frozen=True, eq=False)
class SavedReport:
    """A report kept in the history.

    Attributes:
        id: Key of the run's final state (``CleanRun.key``): equal for equal results.
        dataset: Name of the dataset that was cleaned.
        saved_at: When it was first saved.
        actions: What the user did with the result, in order (``USED``, ``EXPORTED``).
        data: The report (``report.build``).
    """

    id: str
    dataset: str
    saved_at: datetime
    actions: tuple[str, ...]
    data: Mapping[str, Any]

    @property
    def summary(self) -> Mapping[str, Any]:
        return self.data["summary"]

    @property
    def ruleset(self) -> str:
        return str(self.data["ruleset"])


class ReportHistory:
    """The last ``max_entries`` saved reports, oldest first."""

    def __init__(self, max_entries: int) -> None:
        # touch=False: FIFO, a report looked at again does not outlive a newer one.
        self._entries: BoundedStore[str, SavedReport] = BoundedStore(max_entries, touch=False)

    def save(self, report: SavedReport) -> None:
        """Keep ``report``; the oldest goes when the history is full.

        A report with the id of one kept adds its actions to it and keeps its place.
        """

        def merged(kept: SavedReport | None) -> SavedReport:
            if kept is None:
                return report
            new = tuple(a for a in report.actions if a not in kept.actions)
            return replace(kept, actions=kept.actions + new)

        self._entries.update(report.id, merged)

    def entries(self) -> tuple[SavedReport, ...]:
        """Saved reports, newest first."""
        return self._entries.values()

    def remove(self, report_id: str) -> bool:
        """Forget one report. Return False if it was not kept."""
        return self._entries.remove(report_id)

    def clear(self) -> None:
        """Forget every report."""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
