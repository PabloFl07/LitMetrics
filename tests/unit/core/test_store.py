"""Unit tests of ``core/store.py``: the bounded store behind everything the app keeps.

The order of use and the limit are tested through ``DatasetLibrary`` (least recently used) and
``ReportHistory`` (oldest first); here, what only the store can show.
"""

import threading

from litmetrics.core.store import BoundedStore


def test_updates_from_several_threads_are_not_lost():
    """``update`` reads and replaces a value in one step.

    Case: two sessions save a report of the same result at once and one action is lost, as
    with a ``get`` followed by a ``put``.
    Affects: core/store.py (update), core/clean/history.py (save)
    How: eight threads add one to the same value a thousand times each.
    """
    store: BoundedStore[str, int] = BoundedStore(2)

    def add() -> None:
        for _ in range(1_000):
            store.update("n", lambda value: (value or 0) + 1)

    threads = [threading.Thread(target=add) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert store.get("n") == 8_000
