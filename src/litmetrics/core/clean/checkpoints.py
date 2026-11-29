"""Where the engine keeps the states of a dataset between steps: memory and, optionally, disk.

A state is the dataset after some steps, with its ``StatsBook``, under a chained key: the key
of a step is the hash of the previous key and of the operation applied (``Op.digest``), and
the first key is the dataset's own id. Two runs that applied the same operations in the same
order reach the same key, so a state is reused whatever decision led to it, and a key never
needs invalidating: a different history is a different key.

``MemoryStore`` keeps every state of the recent runs (LRU, a bounded number). Thanks to
copy-on-write a state shares the columns it did not change with the one before it, so a
checkpoint per step costs about the columns that step changed.

``DiskStore`` adds the state at the end of each stage (Parquet) and the detector results
(pickle) to a folder, so a run cut halfway resumes from the last finished stage.
"""

import hashlib
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from litmetrics.core.clean.stats import StatsBook


def chain_key(previous: str, digest: str) -> str:
    """The key of the state after applying the operation with ``digest`` to ``previous``."""
    return hashlib.sha256(f"{previous}\n{digest}".encode()).hexdigest()


class Store(Protocol):
    """States by key, and detector results by (state key, detector key)."""

    # Whether ``persist`` keeps states after the process ends (worth computing them for).
    durable: bool

    def get(self, key: str) -> tuple[pd.DataFrame, StatsBook] | None: ...

    def put(self, key: str, df: pd.DataFrame, stats: StatsBook) -> None: ...

    def persist(self, key: str | None) -> None:
        """Make the detector results, and the state ``key`` (already ``put``; None for none),
        survive the process. A no-op in memory."""
        ...

    def findings(self, key: tuple[str, str]) -> Any | None: ...

    def put_findings(self, key: tuple[str, str], findings: Any) -> None: ...


class MemoryStore:
    """States and detector results in memory, the least recently used dropped first.

    Args:
        max_states: States kept. A run of the full plan makes one per applied operation.
        max_findings: Detector results kept (small: lists of findings).
    """

    durable = False

    def __init__(self, max_states: int = 256, max_findings: int = 4096) -> None:
        self._states: OrderedDict[str, tuple[pd.DataFrame, StatsBook]] = OrderedDict()
        self._findings: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._max_states, self._max_findings = max_states, max_findings

    def get(self, key: str) -> tuple[pd.DataFrame, StatsBook] | None:
        state = self._states.get(key)
        if state is not None:
            self._states.move_to_end(key)
        return state

    def put(self, key: str, df: pd.DataFrame, stats: StatsBook) -> None:
        self._states[key] = (df, stats)
        self._states.move_to_end(key)
        while len(self._states) > self._max_states:
            self._states.popitem(last=False)

    def persist(self, key: str | None) -> None:
        return None

    def findings(self, key: tuple[str, str]) -> Any | None:
        return self._findings.get(key)

    def put_findings(self, key: tuple[str, str], findings: Any) -> None:
        self._findings[key] = findings
        while len(self._findings) > self._max_findings:
            self._findings.popitem(last=False)


class DiskStore(MemoryStore):
    """A ``MemoryStore`` that also writes stage-end states and detector results to ``folder``.

    Files: ``<key>.parquet`` (a state) and ``<key>.stats.pkl`` (its statistics), and
    ``findings.pkl`` (every detector result). The folder is a cache of this machine: pickle is
    only read from it, never from a file someone sent.
    """

    durable = True

    def __init__(self, folder: Path, max_states: int = 256) -> None:
        super().__init__(max_states)
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / "findings.pkl"
        if saved.exists():
            self._findings.update(
                pickle.loads(saved.read_bytes())
            )  # own cache, see the class docstring

    def get(self, key: str) -> tuple[pd.DataFrame, StatsBook] | None:
        state = super().get(key)
        if state is not None:
            return state
        frame, stats = self.folder / f"{key}.parquet", self.folder / f"{key}.stats.pkl"
        if not (frame.exists() and stats.exists()):
            return None
        state = (
            pd.read_parquet(frame),
            pickle.loads(stats.read_bytes()),
        )  # own cache, see the class docstring
        super().put(key, *state)
        return state

    def persist(self, key: str | None) -> None:
        # Files are written under a temporary name and renamed: a run cut while writing leaves
        # no half file behind.
        _write(self.folder / "findings.pkl", pickle.dumps(dict(self._findings)))
        state = super().get(key) if key is not None else None
        target = self.folder / f"{key}.parquet"
        if state is None or target.exists():
            return
        df, stats = state
        (self.folder / f"{key}.stats.pkl").write_bytes(pickle.dumps(stats))
        partial = target.with_suffix(".tmp")
        df.to_parquet(partial, index=False)
        partial.replace(target)


def _write(path: Path, data: bytes) -> None:
    partial = path.with_suffix(".tmp")
    partial.write_bytes(data)
    partial.replace(path)
