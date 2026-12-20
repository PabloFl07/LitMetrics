"""``BoundedStore``: the last few things kept in memory, the oldest dropped first.

One class for what the app keeps between reruns and shares between sessions: the datasets read
(``library.py``), the cleaning reports (``clean/history.py``) and the states of a cleaning run
(``clean/checkpoints.py``). It is used from several threads (one per browser session), so every
method takes a lock.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable


class BoundedStore[K, V]:
    """At most ``max_entries`` values by key.

    Args:
        max_entries: Values kept. Adding one more drops the first in line.
        touch: Whether using a value (``get``, ``put``) moves it to the end of the line, so the
            one dropped is the least recently used. False drops the oldest added.

    Raises:
        ValueError: ``max_entries`` is lower than 1.
    """

    def __init__(self, max_entries: int, *, touch: bool = True) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self._max_entries = max_entries
        self._touch = touch
        # First in line to be dropped first.
        self._entries: OrderedDict[K, V] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: K) -> V | None:
        """The value of ``key``, or None if it is not kept."""
        with self._lock:
            if key not in self._entries:
                return None
            if self._touch:
                self._entries.move_to_end(key)
            return self._entries[key]

    def put(self, key: K, value: V) -> None:
        """Keep ``value`` under ``key``, replacing the one it had."""
        self.update(key, lambda _: value)

    def update(self, key: K, change: Callable[[V | None], V]) -> None:
        """Keep ``change(value)`` under ``key``; ``value`` is None when it is not kept. In one
        step: no other thread writes between reading it and replacing it."""
        with self._lock:
            self._entries[key] = change(self._entries.get(key))
            if self._touch:
                self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def values(self) -> tuple[V, ...]:
        """Every value, the last to be dropped first."""
        with self._lock:
            return tuple(reversed(self._entries.values()))

    def remove(self, key: K) -> bool:
        """Forget ``key``. Return whether it was kept."""
        with self._lock:
            return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        """Forget everything."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
