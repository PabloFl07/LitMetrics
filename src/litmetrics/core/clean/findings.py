"""What a detector returns (``Finding``) and the ways to solve it (``Choice``).

A finding says what is wrong (with numbers and examples), the ways to solve it (``choices``,
each an action with its operation) and the action taken when nobody decides (``default``). Who
decides among the choices is the engine's job (``engine.resolve``): the user, then the ruleset
rules, then this default.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.stats import ColumnStats, StatsBook
from litmetrics.core.clean.vocabulary import Action, Kind

# Examples shown per finding.
EXAMPLES = 5


@dataclass(frozen=True)
class Choice:
    """One way to solve a finding.

    Attributes:
        action: Its id.
        label: For the user.
        op: The operation.
        affected: How many of the finding's ``unit`` it changes, when not as many as
            ``Finding.affected`` (a letter case rewrites the whole column).
    """

    action: Action
    label: str
    op: ops.Op | None
    affected: int | None = None


@dataclass(frozen=True)
class Respelling:
    """One value of a column with spelling variants, and what each choice writes instead.

    Attributes:
        written: The value as it is.
        rows: Rows that hold it.
        variant: Whether it is one of several spellings of one value.
        becomes: The value each of ``Finding.choices`` writes, in their order.
    """

    written: str
    rows: int
    variant: bool
    becomes: tuple[str, ...]


@dataclass(frozen=True)
class Finding:
    """A problem found in one state of the dataset, and how it can be solved.

    Attributes:
        kind: The detector that found it ("outliers"): what ruleset rules name in ``finding``.
        column: The column it is about, or None for the whole dataset (duplicate rows).
        title: Short, for a list.
        reason: Why the detector thinks it is a problem, with its evidence.
        affected: How many ``unit`` it changes.
        unit: "cells" (values changed or made missing: what ``max_cells_changed`` counts),
            "values" (values kept but converted to another type), "rows" or "columns".
        examples: A few values or changes as text.
        choices: The ways to solve it. ``Action.SKIP`` is always possible and is not listed.
        default: Action id taken when neither the user nor a rule decides.
        subject: What tells two findings of one kind and column apart (a domain rule).
        emphasis: Parts of ``reason`` shown in bold where it is drawn as Markdown (the limits
            of the range of an outlier finding and its threshold, the value of a constant
            column). Each one appears in ``reason`` as written, as a whole word or number.
        respellings: For spelling variants, every value some choice would change or that has
            variants: those with variants first, the spellings of one value together.
        reads: The columns the finding depends on, when they are not just ``column``: a column
            rule between two columns reads both. Empty: ``column``, or every column when
            ``column`` is None. What tells the engine which earlier steps may have changed it.
    """

    kind: Kind
    column: str | None
    title: str
    reason: str
    affected: int
    unit: str
    examples: tuple[str, ...] = ()
    choices: tuple[Choice, ...] = ()
    default: str = Action.SKIP
    subject: str = ""
    emphasis: tuple[str, ...] = ()
    respellings: tuple[Respelling, ...] = ()
    reads: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        """Stable id of the finding ("outliers/edad"): the user's decision is stored by it."""
        parts = [self.kind, self.column, self.subject]
        return "/".join(p for p in parts if p)

    @property
    def actions(self) -> tuple[str, ...]:
        return (*(c.action for c in self.choices), Action.SKIP)

    @property
    def unchecked(self) -> bool:
        """Whether it only says that a column rule could not be checked."""
        return not self.choices and not self.affected

    def choice(self, action: str) -> Choice | None:
        return next((c for c in self.choices if c.action == action), None)


@dataclass(frozen=True, eq=False)
class Context:
    """What detectors need besides the data.

    Attributes:
        today: Dates after it are in the future.
        domain: The domain rules of this dataset (checked in the "domain" stage).
    """

    today: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.today().normalize())
    domain: tuple[ops.Check, ...] = ()


type DetectFn = Callable[[pd.DataFrame, StatsBook, Context], list[Finding]]


@dataclass(frozen=True)
class Detector:
    """A detector and what its result depends on besides the state of the dataset.

    Attributes:
        kind: The kind of its findings.
        fn: The function.
        actions: Actions its findings may offer (besides ``Action.SKIP``).
        uses: Fields of ``Context`` it reads: they are part of its cache key.
    """

    kind: Kind
    fn: DetectFn
    actions: tuple[Action, ...]
    uses: tuple[str, ...] = ()

    def cache_key(self, ctx: Context) -> str:
        return self.kind + "".join(f"|{name}={getattr(ctx, name)!r}" for name in self.uses)


def quoted(value: object) -> str:
    """A value quoted for a message: text in quotes, whole floats without ".0", ISO dates."""
    if isinstance(value, str):
        return f"'{value}'"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def counted(counts: pd.Series) -> tuple[str, ...]:
    """The most frequent values of a ``value -> count`` Series: "'Vigo ' (12)"."""
    top = counts.sort_values(ascending=False).head(EXAMPLES)
    return tuple(f"{quoted(v)} ({n:,})" for v, n in top.items())


def text_columns(stats: StatsBook) -> list[ColumnStats]:
    return [s for s in stats.values() if s.kind in ("text", "category") and s.counts is not None]
