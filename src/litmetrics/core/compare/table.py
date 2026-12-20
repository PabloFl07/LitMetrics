"""Every common column: its distance, its verdict and how much its key measures changed."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from litmetrics.core.compare.distances import ks_distance, shared_values, tvd
from litmetrics.core.compare.side import Side
from litmetrics.core.compare.structure import Method, method_of
from litmetrics.core.parallel import map_columns
from litmetrics.core.schema import SemanticType

type Verdict = Literal["Same", "Small change", "Large change"]

# Measures whose change is listed for every numeric column (the Matrix view): key of
# ``columns.numeric_stats`` -> label.
CHANGE_MEASURES: dict[str, str] = {
    "mean": "Mean",
    "median": "Median",
    "std": "Std. dev.",
    "p95": "p95",
}


@dataclass(frozen=True)
class Thresholds:
    """Distances that separate the verdicts.

    Attributes:
        same_below: Below this, "Same".
        large_above: Above this, "Large change"; between both, "Small change".
    """

    same_below: float
    large_above: float

    def verdict(self, distance: float) -> Verdict:
        if distance < self.same_below:
            return "Same"
        return "Large change" if distance > self.large_above else "Small change"


@dataclass(frozen=True)
class ColumnChange:
    """How much one common column changed.

    Attributes:
        name: The column.
        semantic_type: Its type in A.
        method: How it was compared, from its type in both sides.
        distance: From 0 (same values) to 1.
        verdict: What the distance means.
        changes: Change of B relative to A of each of ``CHANGE_MEASURES`` (NaN where A is 0).
            Empty when the column is not compared as numbers.
    """

    name: str
    semantic_type: SemanticType
    method: Method
    distance: float
    verdict: Verdict
    changes: Mapping[str, float] = field(default_factory=dict)


def compare_columns(
    a: Side, b: Side, names: Sequence[str], thresholds: Thresholds, workers: int = 1
) -> tuple[ColumnChange, ...]:
    """Each column of ``names`` (``Structure.common``) compared, the most changed first.

    Args:
        workers: Threads, one column each (R-P8). Same result.
    """

    def compared(name: str) -> ColumnChange:
        method = method_of(name, a.schema, b.schema)
        distance = _distance(a, b, name, method)
        return ColumnChange(
            name,
            a.schema.type_of(name),
            method,
            distance,
            thresholds.verdict(distance),
            _changes(a, b, name) if method is Method.NUMBERS else {},
        )

    # Stable: equal distances keep the order of A.
    return tuple(sorted(map_columns(compared, names, workers), key=lambda c: -c.distance))


def _distance(a: Side, b: Side, name: str, method: Method) -> float:
    if method.value_kind is not None:
        return ks_distance(
            a.values(name, method.value_kind), b.values(name, method.value_kind)
        ).distance
    if method is Method.IDENTIFIERS:
        return shared_values(a.df[name], b.df[name]).distance
    return tvd(a.counts(name), b.counts(name))


def _changes(a: Side, b: Side, name: str) -> dict[str, float]:
    stats_a, stats_b = a.stats_of(name), b.stats_of(name)
    return {key: relative_change(stats_a[key], stats_b[key]) for key in CHANGE_MEASURES}


def relative_change(a: float, b: float) -> float:
    """``(b - a) / |a|``: how much B moved, as a share of A. NaN when A is 0 or undefined."""
    if math.isnan(a) or math.isnan(b) or a == 0:
        return float("nan")
    return float((b - a) / abs(a))
