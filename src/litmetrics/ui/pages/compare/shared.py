"""What every part of the Compare page shares: the pair of datasets (``pair``), how each verdict
is drawn and how values are written for the user.
"""

import dataclasses
import math
from datetime import UTC, datetime

from litmetrics.config import CompareConfig
from litmetrics.core import compare
from litmetrics.core.compare import ValueKind, Verdict
from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.library import LibraryEntry
from litmetrics.ui import cache, opened, state, text
from litmetrics.ui.opened import OpenDataset

# Streamlit color of each verdict: the dot of the list, the badge of the detail.
VERDICT_COLORS: dict[Verdict, str] = {
    "Same": "green",
    "Small change": "yellow",
    "Large change": "red",
}
# What each verdict means, under the header of the detail. The thresholds are the shares of the
# verdict itself (``CompareConfig``).
VERDICT_TEXT: dict[Verdict, str] = {
    "Same": f"Less than {CompareConfig.same_below:.0%} of the values moved: B looks like A in "
    "this column.",
    "Small change": f"Between {CompareConfig.same_below:.0%} and {CompareConfig.large_above:.0%} "
    "of the values moved: B leans one way, worth a look.",
    "Large change": f"More than {CompareConfig.large_above:.0%} of the values moved: this column "
    "is not the same data in B.",
}
# Seconds in a day, to write differences between dates.
_DAY = 86_400
# Typographic minus and multiplication sign, as escapes: a minus as wide as a digit keeps signed
# numbers aligned, and ruff flags both characters as look-alikes of "-" and "x".
MINUS = "\u2212"
TIMES = "\u00d7"


@dataclasses.dataclass(frozen=True, eq=False)
class Side(OpenDataset):
    """One dataset of the pair, whole: skipped columns are compared too.

    Attributes:
        label: Name shown to the user (``LibraryEntry.label``).
        active: Whether it is the active dataset of the session.
    """

    label: str
    active: bool

    @property
    def measured(self) -> compare.Side:
        """This side for ``core/compare``, with the results kept of its dataset."""
        return cache.compare_side(self.dataset_id, self.df, self.schema, self.dataset.unparsed)


@dataclasses.dataclass(frozen=True, eq=False)
class Pair:
    """The two datasets compared: ``a`` is the reference, ``b`` is compared with it."""

    a: Side
    b: Side


def active_side() -> Side:
    """The active dataset as a side of the pair."""
    whole = opened.active()
    entry = cache.cached_dataset(whole.dataset_id)
    label = entry.label if entry is not None else whole.dataset.name
    return Side(whole.dataset_id, whole.dataset, whole.schema, label, active=True)


def other_side(entry: LibraryEntry) -> Side:
    """A dataset kept in memory as a side of the pair."""
    return Side(entry.dataset_id, entry.dataset, entry.schema, entry.label, active=False)


def pair(active: Side, other: Side) -> Pair:
    """A and B in the order the user chose: the active dataset is A unless swapped."""
    return Pair(other, active) if state.is_compare_swapped() else Pair(active, other)


def size(dataset: LoadedDataset) -> str:
    """Rows and columns of a dataset, as "19,184 rows x 10 columns" (with a times sign)."""
    return f"{dataset.n_rows:,} rows {TIMES} {dataset.n_cols:,} columns"


# Values


def value(v: float, kind: ValueKind | None = "number") -> str:
    """A value of a column, in its unit: a number, a date (seconds) or a length."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if kind == "date":
        return datetime.fromtimestamp(v, UTC).strftime("%Y-%m-%d")
    return text.number(v)


def spread(v: float, kind: ValueKind | None) -> str:
    """A width of values (std. dev.): days for dates, the unit of the column for the rest."""
    if kind == "date" and not math.isnan(v):
        return f"{v / _DAY:,.1f} days"
    return value(v)


def difference(v: float, kind: ValueKind | None) -> str:
    """B - A with its sign: "+34,080", "-1.5 days" (typographic minus), "±0"."""
    if math.isnan(v):
        return "—"
    if v == 0:
        return "±0"
    sign = "+" if v > 0 else MINUS
    if kind == "date":
        return f"{sign}{abs(v) / _DAY:,.1f} days"
    return sign + text.number(abs(v))


def change(v: float) -> str:
    """Relative change with its sign: "+17.7%", "±0.0%", or a dash when undefined."""
    if math.isnan(v):
        return "—"
    if round(v * 100, 1) == 0:
        return "±0.0%"
    return f"{v * 100:+.1f}%".replace("-", MINUS)
