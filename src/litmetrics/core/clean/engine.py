"""The cleaning engine: runs the detectors stage by stage and applies what is decided.

    dataset ─► text ─► types ─► invalid ─► domain ─► outliers ─► columns ─► missing
            ─► duplicates ─► names ─► clean dataset + the operations applied + a report

The stages always run in this order (``detectors.STAGES``), whatever the ruleset says:
- Text before types and duplicates: " Vigo" and "VIGO" hide repeated rows and categories.
- Invalid values and domain rules before outliers: wrong values widen the spread and hide them.
- Columns after values: a column is only constant once its spellings are unified.
- Missing values after all of those: each of them can make more.
- Duplicate rows after missing values: two rows apart only by a missing value may be equal
  once it is filled. The price: the mean, median or mode used to fill, and the limits of
  outliers, are computed with the duplicate rows still in, so many duplicates bias them.
  Missing a duplicate is worse than a fill value slightly off.
- Column names last: column rules and every other stage name columns as the dataset was
  loaded, so a rename never leaves a rule without its column.

Each detector looks at the dataset as the steps before it left it, also within one detector:
when a step applied for one finding changes what another finding of the same detector read
(dropping rows changes every column; two column rules may share a column), the detector runs
again on the new state and the findings not yet decided are taken from that run, so their
numbers, examples and fill values are never those of a state that no longer exists.

Each step records the earlier applied steps that changed its result (``Step.after``), what the
page shows as "affected by". Touching the same column is not enough: the finding is detected
and decided again on the states before and after each step that may matter (``affects``), and
the step counts only when the two results differ (``Outcome``).

Each finding is decided
(``resolve``) by the user, else by the first ruleset rule that matches (also when it does
just what the user chose: the step is then the rule's), else by the detector's
default; the ruleset's limits can then block what rules and defaults would change. A rule with
a condition on each value (``value > 1000``) applies its action only to the values that meet
it (``ops.Where``): only then is the data read to count them.

A rule turned off (``Ruleset.rules_off``, ``checks_off``) changes nothing, but what it affects
is still known: each step says which general rules would decide it if turned on
(``Step.if_on``), and a column rule keeps its step, never applied (``Step.off``).

Incremental: every state has a chained key (``checkpoints.chain_key``), and both states and
detector results are kept in ``Checkpoints`` under it. A new run with one decision changed reuses
every detector result before that decision, and only computes the states it does not have:
the data is only touched when a detector or the final result needs it (``_Chain``).

``Cleaner`` keeps what outlives a run, ``_Run`` is one run in progress (what it was given and
what it has done so far) and ``_Chain`` the states of that run.
"""

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.checkpoints import Checkpoints, chain_key
from litmetrics.core.clean.detectors import STAGES
from litmetrics.core.clean.findings import Context, Detector, Finding
from litmetrics.core.clean.ruleset import (
    NO_TOTALS,
    Limits,
    Rule,
    Ruleset,
    Totals,
    built_in_ruleset,
    shown,
)
from litmetrics.core.clean.stats import ColumnStats, StatsBook
from litmetrics.core.clean.steps import Decision, Influence, Outcome, Step
from litmetrics.core.clean.vocabulary import Action, DecidedBy, Kind, Stage

# Kinds of finding whose operation changes how values are written, not what they mean: they
# do not count towards the ruleset's limit of cells changed (``_cost``).
_FORM_ONLY = frozenset({Kind.SPACES})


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

    @property
    def key(self) -> str:
        """Key of the final state: equal for runs that applied the same operations."""
        return self.steps[-1].key if self.steps else self.dataset_id


class Cleaner:
    """Cleans one dataset, run after run, reusing what earlier runs computed.

    Keep one per dataset (in the app, a cached resource by ``dataset_id``): its store holds
    the states and detector results of every run.

    Args:
        df: The dataset as loaded. Never changed.
        dataset_id: Its id (``compute_dataset_id``): the key of the first state.
        store: Where states and detector results are kept; a new ``Checkpoints`` by default.
        workers: Threads computing column statistics (R-P8).

    Thread-safe: one run at a time (a lock), since the app shares one cleaner per dataset
    between sessions: two runs at once would compute the same states twice.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        store: Checkpoints | None = None,
        workers: int = 1,
    ) -> None:
        self.dataset_id = dataset_id
        self.store = store if store is not None else Checkpoints()
        self.workers = workers
        self._lock = threading.Lock()
        # Not in the store, which drops its oldest states: every run starts from this one.
        self._loaded = df, StatsBook.of(df, workers)

    def run(
        self,
        ruleset: Ruleset | None = None,
        domain: tuple[ops.Check, ...] = (),
        decisions: Mapping[str, str] | None = None,
        today: pd.Timestamp | None = None,
    ) -> CleanRun:
        """Clean the dataset: detect, decide and apply, stage by stage.

        Args:
            ruleset: Rules and limits; the built-in "litmetrics-1" by default.
            domain: Domain rules of this dataset, checked in the "domain" stage. Those in
                ``ruleset.checks_off`` are checked but never applied.
            decisions: The user's decisions: finding key -> action id (``Action.SKIP`` included).
            today: Dates after it are in the future. Today by default.
        """
        with self._lock:
            started = time.perf_counter()
            run = self._start(ruleset, decisions, Context(_day(today), tuple(domain)))
            run.stages()
            return run.result(time.perf_counter() - started)

    def rules_frame(
        self,
        ruleset: Ruleset | None = None,
        decisions: Mapping[str, str] | None = None,
        today: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """The dataset as column rules see it, without rows: its columns and their types at
        the start of the "domain" stage, after Types made text numbers or true/false.

        What a column rule must be written for (``domain.check_from_text``,
        ``domain.applicable``). The stages before run as in ``run`` with the same arguments,
        so the run that follows reuses all of it from the store.
        """
        with self._lock:
            run = self._start(ruleset, decisions, Context(_day(today)))
            run.stages(until=Stage.DOMAIN)
            df, _ = run.chain.state()
            return df.iloc[:0]

    def _start(
        self, ruleset: Ruleset | None, decisions: Mapping[str, str] | None, ctx: Context
    ) -> _Run:
        chain = _Chain(self.store, self.dataset_id, self._loaded, self.workers)
        return _Run(chain, ruleset or built_in_ruleset(), decisions or {}, ctx)


def _day(today: pd.Timestamp | None) -> pd.Timestamp:
    return today or pd.Timestamp.today().normalize()


class _Run:
    """One run in progress: what it was given, and what it has found and changed so far.

    Args:
        chain: The states of the run, with only the dataset as loaded.
        ruleset: Rules and limits.
        decisions: The user's: finding key -> action.
        ctx: What detectors need besides the data.
    """

    def __init__(
        self, chain: _Chain, ruleset: Ruleset, decisions: Mapping[str, str], ctx: Context
    ) -> None:
        self.chain, self.ruleset, self.decisions, self.ctx = chain, ruleset, decisions, ctx
        _, self.before = chain.state()
        rows = self.before[next(iter(self.before))].rows if self.before else 0
        self.totals = Totals(rows, rows * len(self.before))
        self.steps: list[Step] = []
        # What the applied steps have changed, against the limits of the ruleset.
        self.rows_dropped = self.cells_changed = 0
        self.timings: dict[str, float] = {}

    def result(self, seconds: float) -> CleanRun:
        df, after = self.chain.state()
        return CleanRun(
            self.chain.root, self.ruleset.name, self.ruleset.limits, tuple(self.steps), df,
            tuple(self.chain.ops), self.before, after, self.rows_dropped, self.cells_changed,
            {**self.timings, "total": seconds},
        )  # fmt: skip

    def stages(self, until: Stage | None = None) -> None:
        """Run the stages in order, up to ``until`` (not included) or all of them."""
        for stage, detectors in STAGES.items():
            if stage is until:
                return
            started = time.perf_counter()
            for detector in detectors:
                self._solve(stage, detector)
            self.timings[stage] = time.perf_counter() - started

    def _solve(self, stage: Stage, detector: Detector) -> None:
        """Detect with ``detector`` and decide and apply each finding, in order.

        When an applied step affects a finding not decided yet, the detector runs again on the
        new state and those findings are taken from it. Each finding (by key) is decided once,
        so this ends: at worst one run per finding.
        """
        done: set[str] = set()
        again = True
        while again:
            again = False
            findings, measured = self._detect(detector)
            pending = [f for f in findings if f.key not in done]
            for i, finding in enumerate(pending):
                done.add(finding.key)
                step = self._settle(stage, detector, finding, measured)
                self.steps.append(step)
                if (op := step.op) is not None and any(affects(op, f) for f in pending[i + 1 :]):
                    again = True
                    break

    def _settle(
        self,
        stage: Stage,
        detector: Detector,
        detected: Finding,
        measured: Mapping[str, ColumnStats],
    ) -> Step:
        """Decide ``detected`` and apply its operation, unless a limit blocks it or its column
        rule is turned off. Its step: ``Step.op`` is what was applied, if anything."""

        def outcome(at: int) -> Outcome | None:
            found, stats = self._detect_again(detector, detected, at)
            return None if found is None else _outcome(*self._decided(found, stats, at))

        finding, decision, op = self._decided(detected, measured, len(self.chain.ops))
        step = Step(
            stage, finding, Action.SKIP, decision.by, decision.rule, decision.why, self.chain.key,
            after=_influences(detected, _outcome(finding, decision, op), self.steps, outcome),
            chosen=decision.action, confirmed=decision.confirmed,
            off=stage is Stage.DOMAIN and finding.subject in self.ruleset.checks_off,
            if_on=self._if_on(detected, measured),
        )  # fmt: skip
        if op is None or step.off:
            # SKIP, a choice with nothing to apply, or a column rule turned off.
            return step
        rows, cells = _cost(detected, finding, op)
        if over := self._over_limit(rows, cells):
            if step.confirmed:
                # The limit would block the rule: it is applied because the user chose it.
                step = replace(step, decided_by=DecidedBy.USER, rule="", why="", confirmed=False)
            elif step.decided_by is not DecidedBy.USER:
                return replace(step, decided_by=DecidedBy.LIMIT, why=over)
        self.rows_dropped += rows
        self.cells_changed += cells
        self.chain.add(op)
        return replace(step, action=step.chosen, key=self.chain.key, op=op)

    # Deciding

    def _decided(
        self, finding: Finding, stats: Mapping[str, ColumnStats], at: int
    ) -> tuple[Finding, Decision, ops.Op | None]:
        """What is done about ``finding`` after the first ``at`` operations (``_narrow``)."""
        decision = resolve(finding, stats, self.ruleset, self.decisions, self.totals)
        return self._narrow(finding, decision, at)

    def _narrow(
        self, finding: Finding, decision: Decision, at: int
    ) -> tuple[Finding, Decision, ops.Op | None]:
        """What ``decision`` does to ``finding`` after the first ``at`` operations: the finding
        with what it touches, the decision and its operation, or None when nothing is applied.

        A rule on each value only touches the values that meet it: the data is read to count them.
        If the user chose its action and some value does not meet it, the decision is the user's,
        on every value.
        """
        choice = finding.choice(decision.action)
        op = choice.op if choice is not None else None
        if choice is not None and choice.affected is not None:
            finding = replace(finding, affected=choice.affected)
        if op is None or decision.only is None:
            return finding, decision, op
        op = ops.Where(op, decision.only)
        df, _ = self.chain.state(at)
        narrowed = int(op.rows(df).sum())
        if decision.confirmed and narrowed != finding.affected:
            return finding, Decision(decision.action, DecidedBy.USER), op.inner
        if not narrowed:
            why = f"No value is {decision.only.op} {shown(decision.only.value)}."
            return finding, replace(decision, why=why), None
        return replace(finding, affected=narrowed), decision, op

    def _if_on(
        self, finding: Finding, stats: Mapping[str, ColumnStats]
    ) -> tuple[tuple[str, Finding], ...]:
        """``Step.if_on`` of ``finding`` on the current state. A rule the user's choice would
        win over is left out, as it is for a rule in use. Limits are not looked at."""
        column = stats.get(finding.column) if finding.column else None
        found = []
        for rule in self.ruleset.if_on(finding, column, self.totals):
            decision = _decide(finding, rule, self.decisions)
            touched, decision, _ = self._narrow(finding, decision, len(self.chain.ops))
            if decision.by is DecidedBy.RULE:
                found.append((rule.text, touched))
        return tuple(found)

    def _over_limit(self, rows: int, cells: int) -> str:
        """Why dropping ``rows`` and changing ``cells`` more passes a limit, or ""."""
        limits, totals = self.ruleset.limits, self.totals
        dropped, changed = self.rows_dropped + rows, self.cells_changed + cells
        if totals.rows and dropped > limits.max_rows_dropped * totals.rows:
            return (
                f"Would drop {dropped:,} rows in all, over the ruleset's limit of "
                f"{limits.max_rows_dropped:.0%} ({int(limits.max_rows_dropped * totals.rows):,})."
            )
        if totals.cells and changed > limits.max_cells_changed * totals.cells:
            return (
                f"Would change {changed:,} cells in all, over the ruleset's limit of "
                f"{limits.max_cells_changed:.0%} "
                f"({int(limits.max_cells_changed * totals.cells):,})."
            )
        return ""

    # Detecting

    def _detect(self, detector: Detector) -> tuple[list[Finding], dict[str, ColumnStats]]:
        """The findings of ``detector`` on the current state, and the statistics of their
        columns (what ruleset conditions read).

        The statistics are kept with the findings, without their value counts: deciding a
        cached finding then never needs the data.
        """
        key = (self.chain.key, detector.cache_key(self.ctx))
        cached = self.chain.store.findings.get(key)
        if cached is not None:
            return cached
        df, stats = self.chain.state()
        findings = detector.fn(df, stats, self.ctx)
        measured = {f.column: stats[f.column].light() for f in findings if f.column in stats}
        self.chain.store.findings.put(key, (findings, measured))
        return findings, measured

    def _detect_again(
        self, detector: Detector, finding: Finding, at: int
    ) -> tuple[Finding | None, dict[str, ColumnStats]]:
        """``finding`` (by key) as ``detector`` finds it after the first ``at`` operations, or
        None, and the statistics of its column there.

        Only the columns it reads are looked at, and only its own rule for a column rule. Kept
        in the store as any detection, so drawing the page again costs nothing.
        """
        ctx = self.ctx
        if finding.subject:
            own = tuple(check for check in ctx.domain if check.text == finding.subject)
            ctx = replace(ctx, domain=own)
        names = _reads(finding)
        key = (self.chain.keys[at], f"{detector.cache_key(ctx)}|only={names!r}")
        cached = self.chain.store.findings.get(key)
        if cached is None:
            df, stats = self.chain.state(at)
            # A column rule that was not checked may name a column the dataset does not have.
            present = [name for name in names if name in stats]
            if names:
                df = df[present]
                stats = StatsBook({name: stats[name] for name in present})
            findings = detector.fn(df, stats, ctx)
            found = next((f for f in findings if f.key == finding.key), None)
            cached = found, {name: stats[name].light() for name in present}
            self.chain.store.findings.put(key, cached)
        return cached


class _Chain:
    """The states of one run, from the input: computed only when something reads them.

    Args:
        store: Where the states after each operation are kept. It may drop any of them.
        root: The key of the input (the dataset's id).
        loaded: The input: the dataset as loaded, with its statistics.
        workers: Threads computing column statistics.
    """

    def __init__(
        self, store: Checkpoints, root: str, loaded: tuple[pd.DataFrame, StatsBook], workers: int
    ) -> None:
        self.store, self.workers = store, workers
        self.root, self.loaded = root, loaded
        self.keys: list[str] = [root]
        self.ops: list[ops.Op] = []

    @property
    def key(self) -> str:
        return self.keys[-1]

    def add(self, op: ops.Op) -> str:
        self.ops.append(op)
        self.keys.append(chain_key(self.key, op.digest()))
        return self.key

    def state(self, at: int | None = None) -> tuple[pd.DataFrame, StatsBook]:
        """The state after the first ``at`` operations (the current one by default): from the
        store, or by replaying from the nearest stored one, or from the input if none is."""
        end = len(self.ops) if at is None else at
        start = end
        found = None
        while start > 0 and (found := self.store.states.get(self.keys[start])) is None:
            start -= 1
        df, stats = self.loaded if found is None else found
        for i in range(start, end):
            op = self.ops[i]
            df = op.apply(df)
            stats = stats.updated(df, op, self.workers)
            self.store.states.put(self.keys[i + 1], (df, stats))
        return df, stats


def resolve(
    finding: Finding,
    stats: Mapping[str, ColumnStats],
    ruleset: Ruleset,
    decisions: Mapping[str, str],
    totals: Totals = NO_TOTALS,
) -> Decision:
    """Who decides ``finding`` and what: the user, else the first rule, else the default.
    When the rule has the action the user chose, it is the rule that decides (``confirmed``).

    A decision for an action the finding no longer offers (the data changed) is ignored.
    ``stats`` are those of the state the finding was detected on; ``totals`` the size of the
    dataset as loaded.
    """
    column = stats.get(finding.column) if finding.column else None
    return _decide(finding, ruleset.decide(finding, column, totals), decisions)


def _decide(finding: Finding, rule: Rule | None, decisions: Mapping[str, str]) -> Decision:
    """Who decides ``finding`` and what, when ``rule`` is the one that matches it, if any."""
    chosen = decisions.get(finding.key)
    by_user = chosen is not None and chosen in finding.actions
    if by_user and (rule is None or rule.action != chosen):
        return Decision(Action(chosen), DecidedBy.USER)
    if rule is not None:
        only = rule.narrowed(finding)
        return Decision(rule.action, DecidedBy.RULE, rule.text, rule.why, only, confirmed=by_user)
    return Decision(finding.default, DecidedBy.DEFAULT)


def _outcome(finding: Finding, decision: Decision, op: ops.Op | None) -> Outcome:
    choice = finding.choice(decision.action) if op is not None else None
    label = choice.label if choice is not None else ""
    return Outcome(finding.affected, _content(op), label, finding.unchecked)


def _content(op: ops.Op | None) -> object:
    """What ``op`` does, to compare: the order of the values it maps changes nothing."""
    if isinstance(op, ops.Where):
        return _content(op.inner), op.check
    if isinstance(op, ops.MapValues):
        return op.column, frozenset(op.pairs)
    return op


def _influences(
    finding: Finding,
    now: Outcome,
    steps: list[Step],
    outcome: Callable[[int], Outcome | None],
) -> tuple[Influence, ...]:
    """The applied steps of ``steps`` that changed the result of ``finding``.

    ``now`` is its result on the current state and ``outcome(n)`` the one after the first
    ``n`` operations. Only the states around the steps that may matter (``affects``) are
    compared: the others cannot change it.

    A finding on one or two columns is compared around every one of them. One on the whole
    dataset (duplicate rows) may have many and is slow to detect (R-P4): a run of steps with
    the same result before and after is taken as changing nothing, and any other is split in
    half, so without changes it is detected once more. Steps that cancel out are not listed.
    """
    applied = [i for i, step in enumerate(steps) if step.op is not None]
    # (operations applied before it, position of its step), in order.
    maybe = [
        (n, i)
        for n, i in enumerate(applied)
        if (op := steps[i].op) is not None and affects(op, finding)
    ]
    if not maybe:
        return ()
    # Results around the steps: the one after a step is also the one before the next.
    known: dict[int, Outcome | None] = {len(maybe): now}

    def result(point: int) -> Outcome | None:
        if point not in known:
            known[point] = outcome(maybe[0][0] if point == 0 else maybe[point - 1][0] + 1)
        return known[point]

    def changed(low: int, high: int) -> list[Influence]:
        if high - low == 1:
            before, after = result(low), result(high)
            return [] if before == after else [Influence(maybe[low][1], before, after)]
        if not _reads(finding) and result(low) == result(high):
            return []
        middle = (low + high) // 2
        return changed(low, middle) + changed(middle, high)

    return tuple(changed(0, len(maybe)))


def _reads(finding: Finding) -> tuple[str, ...]:
    """The columns ``finding`` depends on; () for the whole dataset."""
    return finding.reads or ((finding.column,) if finding.column is not None else ())


def affects(op: ops.Op, finding: Finding) -> bool:
    """Whether applying ``op`` may change ``finding``: it changes something the finding reads.

    Dropping rows changes every column; any other operation, its own (``Op.columns``). A
    finding reads its columns (``_reads``), or every one (duplicate rows, which dropping the
    column that told them apart changes too). The column names finding reads the list of
    columns, not their values: only dropping a column changes it.
    Whether it did change it is ``Step.after``.
    """
    if finding.kind is Kind.NAMES:
        return isinstance(op, ops.DropColumns)
    if op.drops_rows:
        return True
    changed = set(op.columns())
    names = _reads(finding)
    if not names:
        return bool(changed) or isinstance(op, ops.DropColumns)
    return bool(changed & set(names))


def _cost(detected: Finding, finding: Finding, op: ops.Op) -> tuple[int, int]:
    """(rows dropped, cells changed) by applying ``op`` for ``finding`` (``detected`` before
    ``_narrow``).

    Only changes of meaning count as cells changed, so that changes of form never use up the
    limit before the defaults that come later (markers, negatives, column rules): a type
    conversion ("values") or extra spaces count nothing, and a spelling choice counts the
    variants it merges, not the letter case it gives the rest of the column.
    """
    if op.drops_rows:
        return finding.affected, 0
    if finding.kind in _FORM_ONLY or finding.unit != "cells":
        return 0, 0
    if finding.kind is Kind.SPELLING:
        return 0, detected.affected
    return 0, finding.affected


def replay(df: pd.DataFrame, applied: tuple[ops.Op, ...]) -> pd.DataFrame:
    """``df`` with the operations of a run applied in order: the same clean dataset."""
    for op in applied:
        df = op.apply(df)
    return df
