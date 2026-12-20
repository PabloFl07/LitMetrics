"""What a ruleset is, and which of its rules decides a finding."""

import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from litmetrics.core.clean.detectors import ACTIONS
from litmetrics.core.clean.findings import Finding
from litmetrics.core.clean.ops import CHECK_OPS, COMPARISONS, Check, Scalar
from litmetrics.core.clean.stats import FLAG_METRICS, METRICS, ColumnStats
from litmetrics.core.clean.vocabulary import Action, Kind
from litmetrics.core.values import KINDS

# Kinds of finding a general rule can decide, with the actions each one offers (besides
# ``Action.SKIP``). Every other finding takes its detector's default.
SUBJECTS: Mapping[Kind, tuple[Action, ...]] = {
    kind: ACTIONS[kind]
    for kind in (
        Kind.MISSING,
        Kind.OUTLIERS,
        Kind.NEGATIVES,
        Kind.DUPLICATES,
        Kind.INFREQUENT,
    )
}
# Scope of a rule that applies to columns of any kind (and to findings about whole rows).
ALL = "all"
# Kinds of column a rule can apply to.
SCOPES = (ALL, *KINDS)
# The measure of a condition on each value of the finding.
VALUE = "value"
# Subjects whose findings are values of one column: the only ones a condition on ``value``
# can narrow.
VALUE_SUBJECTS = frozenset({Kind.OUTLIERS, Kind.NEGATIVES, Kind.INFREQUENT})
# Measures a condition can test, with what they mean (the editor's help).
MEASURES: Mapping[str, str] = {
    VALUE: "each value of the finding (outliers, negatives, infrequent): only those that meet "
    "the condition get the action",
    "column_share": "cells (or rows) the finding affects / rows (0-1)",
    "total_share": "cells the finding affects / cells of the dataset; rows / rows for "
    "duplicates (0-1)",
    **METRICS,
}
# Operators of a condition on a number measured on the column or the finding.
NUMBER_OPS = (*COMPARISONS, "between")
# Operators of a condition on a true/false measure (``FLAG_METRICS``).
FLAG_OPS = ("==", "!=")
# Comparisons and their functions, for conditions on a measure.
_COMPARE: Mapping[str, Callable[[Any, Any], bool]] = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
    "==": operator.eq, "!=": operator.ne,
}  # fmt: skip


def operators(measure: str) -> tuple[str, ...]:
    """The operators a condition on ``measure`` may use."""
    if measure == VALUE:
        return CHECK_OPS
    return FLAG_OPS if measure in FLAG_METRICS else NUMBER_OPS


@dataclass(frozen=True)
class Totals:
    """Size of the dataset as loaded: what ``total_share`` divides by.

    Attributes:
        rows: Rows.
        cells: Rows x columns.
    """

    rows: int = 0
    cells: int = 0


# Totals of an unknown dataset: ``total_share`` never matches.
NO_TOTALS = Totals()


@dataclass(frozen=True)
class Condition:
    """``measure op value``: ``column_share < 0.05``, ``value > 1000``.

    Attributes:
        measure: One of ``MEASURES``.
        op: One of ``operators(measure)``.
        value: A number or true/false; a (low, high) pair for ``between``; for ``value``,
            what a column rule takes (a tuple for ``in``, a regular expression for
            ``pattern``).
    """

    measure: str
    op: str
    value: Scalar | tuple[Scalar, ...]

    @property
    def per_value(self) -> bool:
        """Whether it tests each value (``value``) instead of the whole finding."""
        return self.measure == VALUE

    @property
    def text(self) -> str:
        """The condition as written in the editor: ``column_share between 0, 0.1``."""
        return f"{self.measure} {self.op} {shown(self.value)}"

    def check(self, column: str) -> Check:
        """The condition on each value of ``column``, as a column rule (``per_value`` only)."""
        return Check(column, self.op, self.value)

    def holds(self, finding: Finding, stats: ColumnStats | None, totals: Totals) -> bool:
        """Whether the measure of ``finding`` meets it. Always true on ``value``: that one is
        tested on each value when the action is applied. False when the measure does not
        apply (a skew of a text column)."""
        if self.per_value:
            return True
        measured = _measure(self.measure, finding, stats, totals)
        if measured is None:
            return False
        if self.op == "between":
            low, high = self.value  # type: ignore[misc]
            return low <= measured <= high
        return _COMPARE[self.op](measured, self.value)


def _measure(
    measure: str, finding: Finding, stats: ColumnStats | None, totals: Totals
) -> float | bool | None:
    rows = stats.rows if stats is not None else totals.rows
    match measure:
        case "column_share":
            return finding.affected / rows if rows else None
        case "total_share":
            whole = totals.rows if finding.unit == "rows" else totals.cells
            if finding.unit == "columns" and totals.rows:
                whole = totals.cells // totals.rows
            return finding.affected / whole if whole else None
        case _:
            return stats.metric(measure) if stats is not None else None


def shown(value: object) -> str:
    """A condition value as typed in the editor: "0, 120", "true", "1000"."""
    if isinstance(value, tuple | list):
        return ", ".join(shown(v) for v in value)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return "" if value is None else str(value)


@dataclass(frozen=True)
class Rule:
    """One general rule of a ruleset. See the module docstring for its JSON form.

    Attributes:
        subject: The kind of finding it decides (one of ``SUBJECTS``).
        action: The action it picks (one of ``SUBJECTS[subject]`` or ``Action.SKIP``).
        scope: Kind of column it applies to (``SCOPES``); ``ALL`` = any.
        when: The condition that must hold, or None (always).
        why: The reason, for the report.
    """

    subject: Kind
    action: Action
    scope: str = ALL
    when: Condition | None = None
    why: str = ""

    @property
    def text(self) -> str:
        """The rule as a sentence: "outliers whose value > 1000: drop_rows (number)"."""
        when = f" whose {self.when.text}" if self.when is not None else ""
        scope = f" in {self.scope} columns" if self.scope != ALL else ""
        return f"{self.subject}{when}: {self.action}{scope}"

    def matches(self, finding: Finding, stats: ColumnStats | None, totals: Totals) -> bool:
        """Whether this rule decides ``finding`` (whose column has ``stats``, if any)."""
        if finding.kind != self.subject or self.action not in finding.actions:
            return False
        if self.scope != ALL and (stats is None or stats.kind != self.scope):
            return False
        return self.when is None or self.when.holds(finding, stats, totals)

    def narrowed(self, finding: Finding) -> Check | None:
        """The check each value of ``finding`` must meet to get the action, or None when the
        rule decides the whole finding."""
        if self.when is None or not self.when.per_value or finding.column is None:
            return None
        return self.when.check(finding.column)


@dataclass(frozen=True)
class Limits:
    """How much the rules and defaults may change, all together, as shares (0-1).

    Decisions the user made count towards them but are never blocked.
    """

    max_rows_dropped: float = 1.0
    max_cells_changed: float = 1.0


@dataclass(frozen=True)
class Ruleset:
    """A parsed ruleset: general rules in order, limits and column rules.

    The engine reads ``rules`` and ``limits``; ``column_rules`` are checked on a dataset only
    after ``domain.applicable`` keeps those it can use.

    ``rules_off`` and ``checks_off`` are the general and the column rules turned off, by their
    text (``Rule.text``, ``Check.text``): rules written the same go together, otherwise the
    next one would do just what the one turned off did. They say how a run uses the ruleset
    and are not part of its file.
    """

    name: str
    rules: tuple[Rule, ...] = ()
    limits: Limits = field(default_factory=Limits)
    description: str = ""
    column_rules: tuple[Check, ...] = ()
    rules_off: frozenset[str] = frozenset()
    checks_off: frozenset[str] = frozenset()

    def decide(
        self, finding: Finding, stats: ColumnStats | None, totals: Totals = NO_TOTALS
    ) -> Rule | None:
        """The first rule that decides ``finding``, or None when none matches. Rules turned
        off decide nothing."""
        return next(
            (
                r
                for r in self.rules
                if r.text not in self.rules_off and r.matches(finding, stats, totals)
            ),
            None,
        )

    def if_on(
        self, finding: Finding, stats: ColumnStats | None, totals: Totals = NO_TOTALS
    ) -> tuple[Rule, ...]:
        """The rules turned off that would decide ``finding``, each if only it were turned
        on: those that match before the first rule in use that does."""
        found: dict[str, Rule] = {}
        for rule in self.rules:
            if not rule.matches(finding, stats, totals):
                continue
            if rule.text not in self.rules_off:
                break
            found.setdefault(rule.text, rule)
        return tuple(found.values())
