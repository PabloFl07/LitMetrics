"""The cleaning engine: runs the detectors stage by stage and applies what is decided.

    dataset ─► text ─► types ─► invalid ─► domain ─► outliers ─► duplicates ─► columns
            ─► missing ─► names ─► clean dataset + the operations applied + a report

The stages always run in this order (``detectors.STAGES``), whatever the ruleset says:
- Text before types and duplicates: " Vigo" and "VIGO" hide repeated rows and categories.
- Invalid values and domain rules before outliers: a 999 widens the spread and hides them.
- Columns after values: a column is only constant once its spellings are unified.
- Missing values after all of those: each of them can make more.
- Column names last: column rules and every other stage name columns as the dataset was
  loaded, so a rename never leaves a rule without its column.

Each detector looks at the dataset as the steps before it left it. Each finding is decided
(``resolve``) by the user, else by the first ruleset rule that matches, else by the detector's
default; the ruleset's limits can then block what rules and defaults would change. A rule with
a condition on each value (``value > 1000``) applies its action only to the values that meet
it (``ops.Where``): only then is the data read to count them.

Incremental: every state has a chained key (``checkpoints.chain_key``), and both states and
detector results are kept in a ``Store`` under it. A new run with one decision changed reuses
every detector result before that decision, and only computes the states it does not have:
the data is only touched when a detector or the final result needs it (``_Chain``).
"""

import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.checkpoints import MemoryStore, Store, chain_key
from litmetrics.core.clean.detectors import SKIP, STAGES, Context, Detector, Finding
from litmetrics.core.clean.ruleset import (
    NO_TOTALS,
    Limits,
    Rule,
    Ruleset,
    Totals,
    shown,
    standard_ruleset,
)
from litmetrics.core.clean.stats import ColumnStats, StatsBook

# Who decided a step (``Step.decided_by``).
BY_USER, BY_RULE, BY_DEFAULT, BY_LIMIT = "user", "rule", "default", "limit"


@dataclass(frozen=True)
class Decision:
    """What ``resolve`` decided for one finding.

    Attributes:
        action: The action id.
        by: ``BY_USER``, ``BY_RULE`` or ``BY_DEFAULT``.
        rule: The rule that decided, as a sentence, or "".
        why: The rule's reason, or "".
        only: For a rule on each value, the check a value must meet to get the action.
    """

    action: str
    by: str
    rule: str = ""
    why: str = ""
    only: ops.Check | None = None


@dataclass(frozen=True)
class Step:
    """One finding of a run and what was done about it.

    Attributes:
        stage: Id of its stage.
        finding: What was found.
        action: The action taken (``SKIP`` when nothing was applied).
        decided_by: ``BY_USER``, ``BY_RULE``, ``BY_DEFAULT`` or ``BY_LIMIT``.
        rule: The ruleset rule that decided, as a sentence (``Rule.text``), or "".
        why: Why that action: the rule's reason, the limit passed, or "".
        key: Key of the state after the step (the one before it when nothing was applied).
    """

    stage: str
    finding: Finding
    action: str
    decided_by: str
    rule: str = ""
    why: str = ""
    key: str = ""

    @property
    def applied(self) -> bool:
        return self.action != SKIP


@dataclass(frozen=True, eq=False)
class CleanRun:
    """Result of ``Cleaner.run``.

    Attributes:
        dataset_id: Id of the dataset cleaned.
        ruleset: Name of the ruleset used.
        limits: Its limits.
        steps: Every finding, in the order found.
        df: The clean dataset (a new frame; the input is not changed).
        ops: The operations applied, in order: replaying them gives ``df`` (``replay``).
        before, after: Statistics of every column of the input and of ``df``.
        rows_dropped, cells_changed: What the applied steps changed, by their findings.
        timings: Seconds spent in each stage (detecting and applying), plus "total".
        detections_run, detections_reused: Detector calls computed and taken from the store.
    """

    dataset_id: str
    ruleset: str
    limits: Limits
    steps: tuple[Step, ...]
    df: pd.DataFrame
    ops: tuple[ops.Op, ...]
    before: StatsBook
    after: StatsBook
    rows_dropped: int
    cells_changed: int
    timings: Mapping[str, float] = field(default_factory=dict)
    detections_run: int = 0
    detections_reused: int = 0

    @property
    def key(self) -> str:
        """Key of the final state: equal for runs that applied the same operations."""
        return self.steps[-1].key if self.steps else self.dataset_id


def resolve(
    finding: Finding,
    stats: Mapping[str, ColumnStats],
    ruleset: Ruleset,
    decisions: Mapping[str, str],
    totals: Totals = NO_TOTALS,
) -> Decision:
    """Who decides ``finding`` and what: the user, else the first rule, else the default.

    A decision for an action the finding no longer offers (the data changed) is ignored.
    ``stats`` are those of the state the finding was detected on; ``totals`` the size of the
    dataset as loaded.
    """
    chosen = decisions.get(finding.key)
    if chosen is not None and chosen in finding.actions:
        return Decision(chosen, BY_USER)
    column = stats.get(finding.column) if finding.column else None
    rule = ruleset.decide(finding, column, totals)
    if rule is not None:
        return Decision(rule.action, BY_RULE, rule.text, rule.why, rule.narrowed(finding))
    return Decision(finding.default, BY_DEFAULT)


class _Chain:
    """The states of one run, from the input: computed only when something reads them."""

    def __init__(self, store: Store, root: str, workers: int) -> None:
        self.store, self.workers = store, workers
        self.keys: list[str] = [root]
        self.ops: list[ops.Op] = []

    @property
    def key(self) -> str:
        return self.keys[-1]

    def add(self, op: ops.Op) -> str:
        self.ops.append(op)
        self.keys.append(chain_key(self.key, op.digest()))
        return self.key

    def state(self) -> tuple[pd.DataFrame, StatsBook]:
        """The current state: from the store, or from the nearest stored one by replaying."""
        start = len(self.keys) - 1
        while (found := self.store.get(self.keys[start])) is None:
            start -= 1  # the root is always stored, so this stops
        df, stats = found
        for i in range(start, len(self.ops)):
            op = self.ops[i]
            df = op.apply(df)
            stats = stats.updated(df, op, self.workers)
            self.store.put(self.keys[i + 1], df, stats)
        return df, stats


class Cleaner:
    """Cleans one dataset, run after run, reusing what earlier runs computed.

    Keep one per dataset (in the app, a cached resource by ``dataset_id``): its store holds
    the states and detector results of every run.

    Args:
        df: The dataset as loaded. Never changed.
        dataset_id: Its id (``compute_dataset_id``): the key of the first state.
        store: Where states are kept; a ``MemoryStore`` by default, a ``DiskStore`` to resume
            after the process ends.
        workers: Threads computing column statistics (R-P8).

    Thread-safe: one run at a time (a lock), since the app shares one cleaner per dataset
    between sessions and its store is not safe to change from two threads.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        store: Store | None = None,
        workers: int = 1,
    ) -> None:
        self.dataset_id = dataset_id
        self.store = store if store is not None else MemoryStore()
        self.workers = workers
        self._lock = threading.Lock()
        if self.store.get(dataset_id) is None:
            self.store.put(dataset_id, df, StatsBook.of(df, workers))

    def run(
        self,
        ruleset: Ruleset | None = None,
        domain: tuple[ops.Check, ...] = (),
        decisions: Mapping[str, str] | None = None,
        today: pd.Timestamp | None = None,
    ) -> CleanRun:
        """Clean the dataset: detect, decide and apply, stage by stage. See ``_run``.

        Args:
            ruleset: Rules and limits; the standard ruleset by default.
            domain: Domain rules of this dataset, checked in the "domain" stage.
            decisions: The user's decisions: finding key -> action id (``SKIP`` included).
            today: Dates after it are in the future. Today by default.
        """
        with self._lock:
            return self._run(ruleset, domain, decisions, today)

    def _run(
        self,
        ruleset: Ruleset | None,
        domain: tuple[ops.Check, ...],
        decisions: Mapping[str, str] | None,
        today: pd.Timestamp | None,
    ) -> CleanRun:
        started = time.perf_counter()
        ruleset = ruleset or standard_ruleset()
        decisions = decisions or {}
        ctx = Context(today or pd.Timestamp.today().normalize(), tuple(domain))
        chain = _Chain(self.store, self.dataset_id, self.workers)
        _, before = chain.state()
        rows = before[next(iter(before))].rows if before else 0
        cells = rows * len(before)
        totals = Totals(rows, cells)
        steps: list[Step] = []
        dropped = changed = run = reused = 0
        timings: dict[str, float] = {}
        for stage, detectors in STAGES:
            stage_start = time.perf_counter()
            for detector in detectors:
                findings, measured, computed = self._detect(chain, detector, ctx)
                run, reused = run + computed, reused + (not computed)
                for finding in findings:
                    decision = resolve(finding, measured, ruleset, decisions, totals)
                    action, by, rule, why = (
                        decision.action,
                        decision.by,
                        decision.rule,
                        decision.why,
                    )
                    choice = finding.choice(action)
                    op = choice.op if choice is not None else None
                    if op is not None and decision.only is not None:
                        op = ops.Where(op, decision.only)
                        df, _ = chain.state()
                        narrowed = int(op.rows(df).sum())
                        if not narrowed:
                            why = f"No value is {decision.only.op} {shown(decision.only.value)}."
                            steps.append(Step(stage, finding, SKIP, by, rule, why, chain.key))
                            continue
                        finding = replace(finding, affected=narrowed)
                    if op is not None:
                        rows_cost, cells_cost = _cost(finding, op)
                        over = _over_limit(
                            ruleset.limits, rows, cells, dropped + rows_cost, changed + cells_cost
                        )
                        if over and by != BY_USER:
                            steps.append(
                                Step(stage, finding, SKIP, BY_LIMIT, rule, over, chain.key)
                            )
                            continue
                        dropped, changed = dropped + rows_cost, changed + cells_cost
                        chain.add(op)
                    elif action != SKIP:
                        action = SKIP  # a choice with nothing to apply
                    steps.append(Step(stage, finding, action, by, rule, why, chain.key))
            # The end of a stage is a checkpoint that survives the process (with a DiskStore).
            # The input itself is never written: the caller always has it.
            if self.store.durable:
                if len(chain.keys) > 1:
                    chain.state()
                self.store.persist(chain.key if len(chain.keys) > 1 else None)
            timings[stage] = time.perf_counter() - stage_start
        df, after = chain.state()
        timings["total"] = time.perf_counter() - started
        return CleanRun(
            self.dataset_id, ruleset.name, ruleset.limits, tuple(steps), df, tuple(chain.ops),
            before, after, dropped, changed, timings, run, reused,
        )  # fmt: skip

    def _detect(
        self, chain: _Chain, detector: Detector, ctx: Context
    ) -> tuple[list[Finding], dict[str, ColumnStats], bool]:
        """The findings of ``detector`` on the current state, the statistics of their columns
        (what ruleset conditions read) and whether they were computed now.

        The statistics are kept with the findings, without their value counts: deciding a
        cached finding then never needs the data.
        """
        key = (chain.key, detector.cache_key(ctx))
        cached = self.store.findings(key)
        if cached is not None:
            return *cached, False
        df, stats = chain.state()
        findings = detector.fn(df, stats, ctx)
        measured = {f.column: stats[f.column].light() for f in findings if f.column in stats}
        self.store.put_findings(key, (findings, measured))
        return findings, measured, True


def _cost(finding: Finding, op: ops.Op) -> tuple[int, int]:
    """(rows dropped, cells changed) by applying ``op`` for ``finding``.

    A type conversion ("values") changes no meaning, so it does not count as cells changed:
    otherwise turning one yes/no column into booleans would use up the limit of a narrow table.
    """
    if op.drops_rows:
        return finding.affected, 0
    if finding.unit == "cells":
        return 0, finding.affected
    return 0, 0


def _over_limit(limits: Limits, rows: int, cells: int, dropped: int, changed: int) -> str:
    """Why these totals pass a limit, or "" when they do not."""
    if rows and dropped > limits.max_rows_dropped * rows:
        return (
            f"Would drop {dropped:,} rows in all, over the ruleset's limit of "
            f"{limits.max_rows_dropped:.0%} ({int(limits.max_rows_dropped * rows):,})."
        )
    if cells and changed > limits.max_cells_changed * cells:
        return (
            f"Would change {changed:,} cells in all, over the ruleset's limit of "
            f"{limits.max_cells_changed:.0%} ({int(limits.max_cells_changed * cells):,})."
        )
    return ""


def steps_by_rule(
    ruleset: Ruleset, steps: tuple[Step, ...]
) -> tuple[tuple[Rule, tuple[Step, ...]], ...]:
    """Each rule of ``ruleset``, in order, with the steps it decided (applied, or blocked by a
    limit). A rule that matched nothing has no steps; of two rules written the same, only the
    first can match, so the second has none."""
    first: dict[str, int] = {}
    for number, rule in enumerate(ruleset.rules):
        first.setdefault(rule.text, number)
    decided: list[list[Step]] = [[] for _ in ruleset.rules]
    for step in steps:
        number = first.get(step.rule) if step.rule else None
        if number is not None and step.decided_by in (BY_RULE, BY_LIMIT):
            decided[number].append(step)
    return tuple((rule, tuple(found)) for rule, found in zip(ruleset.rules, decided, strict=True))


def steps_by_check(
    checks: tuple[ops.Check, ...], steps: tuple[Step, ...]
) -> tuple[tuple[ops.Check, Step | None], ...]:
    """Each column rule of ``checks``, in order, with its step, or None when no value breaks
    it. A rule written twice is listed once: its findings share one key."""
    found = {s.finding.subject: s for s in steps if s.stage == "domain"}
    unique = {check.text: check for check in checks}
    return tuple((check, found.get(text)) for text, check in unique.items())


def replay(df: pd.DataFrame, applied: tuple[ops.Op, ...]) -> pd.DataFrame:
    """``df`` with the operations of a run applied in order: the same clean dataset."""
    for op in applied:
        df = op.apply(df)
    return df
