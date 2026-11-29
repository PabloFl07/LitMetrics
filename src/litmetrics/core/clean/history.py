"""History of cleaning reports: the last few results the user kept, to download later.

A report is saved when the user acts on a clean dataset (uses it, or exports it), not on every
run: those are the results worth reviewing. What is kept is the report's data
(``report.build``), small and independent of the run's DataFrames, so it can be rendered in
any format later (``report.render_*``).

The history holds at most ``max_entries`` reports; a new one pushes the oldest out (FIFO).
Saving the same result again (same ``id``: the run's final state key) does not add another
entry: it records the new action on the one already kept.

Thread-safe: the app shares one history between sessions, like the dataset library.
"""

import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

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
        self._entries: deque[SavedReport] = deque(maxlen=max_entries)
        self._lock = threading.Lock()

    def save(self, report: SavedReport) -> None:
        """Keep ``report``; the oldest goes when the history is full.

        A report with the id of one kept adds its actions to it and keeps its place.
        """
        with self._lock:
            for i, kept in enumerate(self._entries):
                if kept.id == report.id:
                    actions = kept.actions + tuple(
                        a for a in report.actions if a not in kept.actions
                    )
                    self._entries[i] = replace(kept, actions=actions)
                    return
            self._entries.append(report)

    def entries(self) -> tuple[SavedReport, ...]:
        """Saved reports, newest first."""
        with self._lock:
            return tuple(reversed(self._entries))

    def get(self, report_id: str) -> SavedReport | None:
        with self._lock:
            return next((r for r in self._entries if r.id == report_id), None)

    def remove(self, report_id: str) -> bool:
        """Forget one report. Return False if it was not kept."""
        with self._lock:
            for kept in self._entries:
                if kept.id == report_id:
                    self._entries.remove(kept)
                    return True
            return False

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
