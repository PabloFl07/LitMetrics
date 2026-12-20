"""Where the engine keeps the states of a dataset between steps, in memory.

A state is the dataset after some steps, with its ``StatsBook``, under a chained key: the key
of a step is the hash of the previous key and of the operation applied (``Op.digest``), and
the first key is the dataset's own id. Two runs that applied the same operations in the same
order reach the same key, so a state is reused whatever decision led to it, and a key never
needs invalidating: a different history is a different key.

``Checkpoints`` keeps the states of the recent runs (LRU, a bounded number: any of them can be
gone, and is then computed again). The dataset as loaded is not one of them: the engine keeps it
(``engine.Cleaner``), since every other state can be rebuilt from it. Thanks to
copy-on-write a state shares the columns it did not change with the one before it, so a
checkpoint per step costs about the columns that step changed.
"""

import hashlib

import pandas as pd

from litmetrics.core.clean.stats import StatsBook
from litmetrics.core.store import BoundedStore


def chain_key(previous: str, digest: str) -> str:
    """The key of the state after applying the operation with ``digest`` to ``previous``."""
    return hashlib.sha256(f"{previous}\n{digest}".encode()).hexdigest()


class Checkpoints:
    """States by key, and detector results by (state key, detector key), both bounded.

    Attributes:
        states: The dataset and its statistics after each chain of operations.
        findings: What each detector found on each state.

    Args:
        max_states: States kept. A run of the full plan makes one per applied operation.
        max_findings: Detector results kept (small: lists of findings).
    """

    def __init__(self, max_states: int = 256, max_findings: int = 4096) -> None:
        self.states: BoundedStore[str, tuple[pd.DataFrame, StatsBook]] = BoundedStore(max_states)
        self.findings: BoundedStore[tuple[str, str], object] = BoundedStore(max_findings)
