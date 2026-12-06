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
detector results are kept in a ``Store`` under it. A new run with one decision changed reuses
every detector result before that decision, and only computes the states it does not have:
the data is only touched when a detector or the final result needs it (``_Chain``).
"""

import threading
import time
from collections.abc import Callable, Mapping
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
    built_in_ruleset,
    shown,
)
from litmetrics.core.clean.stats import ColumnStats, StatsBook

# Kinds of finding whose operation changes how values are written, not what they mean: they
# do not count towards the ruleset's limit of cells changed (``_cost``).
_FORM_ONLY = frozenset({"spaces"})
# Stage of the column rules (``detectors.domain``).
_RULES_STAGE = "domain"
# What became of a step (``Step.status``).
APPLIED = "applied"  # its operation was applied
LEFT = "left"  # the user or a rule chose to leave it as it is
PENDING = "pending"  # nobody decided, and its default is to leave it: the user may decide
NOT_APPLIED = "not_applied"  # an action was chosen, but a limit blocked it or nothing met it
OFF = "off"  # a column rule turned off: what it would do is not applied
UNCHECKED = "unchecked"  # a column rule that could not be checked: nothing to decide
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
        confirmed: For a rule, whether the user chose the same action. If the rule would do
            less than the user chose, the decision is the user's (``_narrow``, ``_settle``).
    """

    action: str
    by: str
    rule: str = ""
    why: str = ""
    only: ops.Check | None = None
    confirmed: bool = False


@dataclass(frozen=True)
class Outcome:
    """The result of a finding on one state: what makes two of them the same or not.

    The texts (title, reason, examples) and the choices not taken are left out: they may
    change without changing the result. So are the limits of the ruleset.

    Attributes:
        affected: How many of its unit it touches.
        change: What its operation does (``_content``), or None when nothing is applied.
        label: The label of the action taken, or "" (for the user: not compared).
        unchecked: ``Finding.unchecked``.
    """

    affected: int
    change: object = None
    label: str = field(default="", compare=False)
    unchecked: bool = False


@dataclass(frozen=True)
class Influence:
    """An earlier applied step that changed the result of a finding.

    Attributes:
        step: Its position in ``CleanRun.steps``.
        before, after: The result of the finding just before and just after that step, or
            None where it was not found.
    """

    step: int
    before: Outcome | None
    after: Outcome | None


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
        after: The earlier applied steps that changed the result of its finding, in order.
        op: The operation applied, or None when nothing was.
        chosen: The action decided, before a limit or a rule's condition on each value could
            leave it unapplied (``action`` is then ``SKIP``).
        confirmed: For a step decided by a rule, whether the user chose the same action. That
            choice is kept: it decides again if the rule stops doing so.
        off: Whether it is of a column rule turned off: ``chosen`` is what it would do.
        if_on: The general rules turned off that would decide it, each if only it were on:
            (``Rule.text``, the finding with what the rule would touch).
    """

    stage: str
    finding: Finding
    action: str
    decided_by: str
    rule: str = ""
    why: str = ""
    key: str = ""
    after: tuple[Influence, ...] = ()
    op: ops.Op | None = None
    chosen: str = ""
    confirmed: bool = False
    off: bool = False
    if_on: tuple[tuple[str, Finding], ...] = ()

    @property
    def chosen_by_user(self) -> bool:
        """Whether a choice of the user is kept here: it decided (or would, for a column rule
        turned off), or agrees with the rule that did."""
        return self.decided_by == BY_USER or self.confirmed

    @property
    def applied(self) -> bool:
        return self.action != SKIP

    @property
    def affected_before(self) -> int | None:
        """How many its finding touched before the first step that changed its result (0 when
        it was not found), or None when that is as many as now or it cannot be compared: a
        column rule not checked, then or now, touches no known number."""
        if not self.after or self.finding.unchecked:
            return None
        first = self.after[0].before
        if first is not None and first.unchecked:
            return None
        before = first.affected if first is not None else 0
        return before if before != self.finding.affected else None

    @property
    def status(self) -> str:
        """What became of it: ``APPLIED``, ``LEFT``, ``PENDING``, ``NOT_APPLIED``, ``OFF``
        or ``UNCHECKED``. Leaving a finding as it is because nobody decided (``PENDING``) is
        not the same as deciding so (``LEFT``)."""
        if self.off:
            return OFF
        if self.finding.unchecked:
            return UNCHECKED
        if self.applied:
            return APPLIED
        if self.decided_by == BY_LIMIT or self.chosen != SKIP:
            return NOT_APPLIED
        return PENDING if self.decided_by == BY_DEFAULT else LEFT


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
        return Decision(chosen, BY_USER)
    if rule is not None:
        only = rule.narrowed(finding)
        return Decision(rule.action, BY_RULE, rule.text, rule.why, only, confirmed=by_user)
    return Decision(finding.default, BY_DEFAULT)


@dataclass
class _Tally:
    """What a run has counted so far: changes made, and detector calls run and reused."""

    dropped: int = 0
    changed: int = 0
    run: int = 0
    reused: int = 0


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

    def state(self, at: int | None = None) -> tuple[pd.DataFrame, StatsBook]:
        """The state after the first ``at`` operations (the current one by default): from the
        store, or from the nearest stored one by replaying."""
        end = len(self.ops) if at is None else at
        start = end
        while (found := self.store.get(self.keys[start])) is None:
            start -= 1  # the root is always stored, so this stops
        df, stats = found
        for i in range(start, end):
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
            ruleset: Rules and limits; the built-in "litmetrics-1" by default.
            domain: Domain rules of this dataset, checked in the "domain" stage. Those in
                ``ruleset.checks_off`` are checked but never applied.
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
        ruleset = ruleset or built_in_ruleset()
        decisions = decisions or {}
        ctx = Context(today or pd.Timestamp.today().normalize(), tuple(domain))
        chain = _Chain(self.store, self.dataset_id, self.workers)
        _, before = chain.state()
        rows = before[next(iter(before))].rows if before else 0
        cells = rows * len(before)
        totals = Totals(rows, cells)
        steps: list[Step] = []
        tally = _Tally()
        timings: dict[str, float] = {}
        self._stages(chain, ctx, ruleset, decisions, totals, steps, tally, timings)
        df, after = chain.state()
        timings["total"] = time.perf_counter() - started
        return CleanRun(
            self.dataset_id, ruleset.name, ruleset.limits, tuple(steps), df, tuple(chain.ops),
            before, after, tally.dropped, tally.changed, timings, tally.run, tally.reused,
        )  # fmt: skip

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
            ruleset = ruleset or built_in_ruleset()
            ctx = Context(today or pd.Timestamp.today().normalize())
            chain = _Chain(self.store, self.dataset_id, self.workers)
            _, before = chain.state()
            rows = before[next(iter(before))].rows if before else 0
            self._stages(
                chain, ctx, ruleset, decisions or {}, Totals(rows, rows * len(before)),
                [], _Tally(), {}, stop=_RULES_STAGE,
            )  # fmt: skip
            df, _ = chain.state()
            return df.iloc[:0]

    def _stages(
        self,
        chain: _Chain,
        ctx: Context,
        ruleset: Ruleset,
        decisions: Mapping[str, str],
        totals: Totals,
        steps: list[Step],
        tally: _Tally,
        timings: dict[str, float],
        stop: str | None = None,
    ) -> None:
        """Run the stages in order, up to ``stop`` (not included) or all of them."""
        for stage, detectors in STAGES:
            if stage == stop:
                return
            stage_start = time.perf_counter()
            for detector in detectors:
                self._stage_detector(
                    chain, detector, ctx, stage, ruleset, decisions, totals, steps, tally
                )
            # The end of a stage is a checkpoint that survives the process (with a DiskStore).
            # The input itself is never written: the caller always has it.
            if self.store.durable:
                if len(chain.keys) > 1:
                    chain.state()
                self.store.persist(chain.key if len(chain.keys) > 1 else None)
            timings[stage] = time.perf_counter() - stage_start

    def _stage_detector(
        self,
        chain: _Chain,
        detector: Detector,
        ctx: Context,
        stage: str,
        ruleset: Ruleset,
        decisions: Mapping[str, str],
        totals: Totals,
        steps: list[Step],
        tally: _Tally,
    ) -> None:
        """Detect with ``detector`` and decide and apply each finding, in order.

        When an applied step affects a finding not decided yet, the detector runs again on the
        new state and those findings are taken from it. Each finding (by key) is decided once,
        so this ends: at worst one run per finding.
        """
        done: set[str] = set()
        while True:
            findings, measured, computed = self._detect(chain, detector, ctx)
            tally.run, tally.reused = tally.run + computed, tally.reused + (not computed)
            pending = [f for f in findings if f.key not in done]
            again = False
            for i, finding in enumerate(pending):
                done.add(finding.key)
                step, op = self._settle(
                    chain, detector, ctx, stage, finding, measured, ruleset, decisions, totals,
                    steps, tally,
                )  # fmt: skip
                steps.append(step)
                if op is not None and any(affects(op, f) for f in pending[i + 1 :]):
                    again = True
                    break
            if not again:
                return

    def _settle(
        self,
        chain: _Chain,
        detector: Detector,
        ctx: Context,
        stage: str,
        finding: Finding,
        measured: Mapping[str, ColumnStats],
        ruleset: Ruleset,
        decisions: Mapping[str, str],
        totals: Totals,
        steps: list[Step],
        tally: _Tally,
    ) -> tuple[Step, ops.Op | None]:
        """Decide ``finding``, apply its operation unless a limit blocks it or its column rule
        is turned off, and return its step and the operation applied (None when nothing was)."""

        def decide(
            found: Finding, stats: Mapping[str, ColumnStats], at: int
        ) -> tuple[Finding, Decision, ops.Op | None]:
            decision = resolve(found, stats, ruleset, decisions, totals)
            return _narrow(chain, found, decision, at)

        def outcome(at: int) -> Outcome | None:
            found, stats = self._detect_again(chain, at, detector, ctx, finding)
            return None if found is None else _outcome(*decide(found, stats, at))

        original = finding
        finding, decision, op = decide(original, measured, len(chain.ops))
        after = _influences(original, _outcome(finding, decision, op), steps, outcome)
        step = Step(
            stage, finding, SKIP, decision.by, decision.rule, decision.why, chain.key, after,
            chosen=decision.action, confirmed=decision.confirmed,
            off=stage == _RULES_STAGE and finding.subject in ruleset.checks_off,
            if_on=_if_on(chain, original, measured, ruleset, decisions, totals),
        )  # fmt: skip
        if op is None or step.off:
            # SKIP, a choice with nothing to apply, or a column rule turned off.
            return step, None
        rows_cost, cells_cost = _cost(original, finding, op)
        over = _over_limit(
            ruleset.limits, totals.rows, totals.cells,
            tally.dropped + rows_cost, tally.changed + cells_cost,
        )  # fmt: skip
        if over and step.confirmed:
            # The limit would block the rule: it is applied because the user chose it.
            step = replace(step, decided_by=BY_USER, rule="", why="", confirmed=False)
        elif over and step.decided_by != BY_USER:
            return replace(step, decided_by=BY_LIMIT, why=over), None
        tally.dropped, tally.changed = tally.dropped + rows_cost, tally.changed + cells_cost
        chain.add(op)
        return replace(step, action=step.chosen, key=chain.key, op=op), op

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

    def _detect_again(
        self, chain: _Chain, at: int, detector: Detector, ctx: Context, finding: Finding
    ) -> tuple[Finding | None, dict[str, ColumnStats]]:
        """``finding`` (by key) as ``detector`` finds it after the first ``at`` operations, or
        None, and the statistics of its column there.

        Only the columns it reads are looked at, and only its own rule for a column rule. Kept
        in the store as any detection, so drawing the page again costs nothing.
        """
        if finding.subject:
            own = tuple(check for check in ctx.domain if check.text == finding.subject)
            ctx = replace(ctx, domain=own)
        names = _reads(finding)
        key = (chain.keys[at], f"{detector.cache_key(ctx)}|only={names!r}")
        cached = self.store.findings(key)
        if cached is None:
            df, stats = chain.state(at)
            # A column rule that was not checked may name a column the dataset does not have.
            present = [name for name in names if name in stats]
            if names:
                df = df[present]
                stats = StatsBook({name: stats[name] for name in present})
            findings = detector.fn(df, stats, ctx)
            found = next((f for f in findings if f.key == finding.key), None)
            cached = found, {name: stats[name].light() for name in present}
            self.store.put_findings(key, cached)
        return cached


def _narrow(
    chain: _Chain, finding: Finding, decision: Decision, at: int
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
    df, _ = chain.state(at)
    narrowed = int(op.rows(df).sum())
    if decision.confirmed and narrowed != finding.affected:
        return finding, Decision(decision.action, BY_USER), op.inner
    if not narrowed:
        why = f"No value is {decision.only.op} {shown(decision.only.value)}."
        return finding, replace(decision, why=why), None
    return replace(finding, affected=narrowed), decision, op


def _if_on(
    chain: _Chain,
    finding: Finding,
    stats: Mapping[str, ColumnStats],
    ruleset: Ruleset,
    decisions: Mapping[str, str],
    totals: Totals,
) -> tuple[tuple[str, Finding], ...]:
    """``Step.if_on`` of ``finding`` on the current state. A rule the user's choice would win
    over is left out, as it is for a rule in use. Limits are not looked at."""
    column = stats.get(finding.column) if finding.column else None
    found = []
    for rule in ruleset.if_on(finding, column, totals):
        touched, decision, _ = _narrow(
            chain, finding, _decide(finding, rule, decisions), len(chain.ops)
        )
        if decision.by == BY_RULE:
            found.append((rule.text, touched))
    return tuple(found)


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
    finding reads its columns (``_reads``), or every one (duplicate rows). The column names
    finding reads the list of columns, not their values: only dropping a column changes it.
    Whether it did change it is ``Step.after``.
    """
    if finding.kind == "names":
        return isinstance(op, ops.DropColumns)
    if op.drops_rows:
        return True
    changed = set(op.columns())
    names = _reads(finding)
    return bool(changed & set(names)) if names else bool(changed)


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
    if finding.kind == "spelling":
        return 0, detected.affected
    return 0, finding.affected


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


def found_if_on(rule: Rule, steps: tuple[Step, ...]) -> tuple[Finding, ...]:
    """The findings ``rule``, turned off, would decide if turned on (``Step.if_on``), in
    order, each with what the rule would touch. They are those of this run: once on, what the
    rule applies may change the ones after it."""
    return tuple(found for step in steps for text, found in step.if_on if text == rule.text)


def steps_by_check(
    checks: tuple[ops.Check, ...], steps: tuple[Step, ...]
) -> tuple[tuple[ops.Check, Step | None], ...]:
    """Each column rule of ``checks``, in order, with its step, or None when no value breaks
    it. A rule written twice is listed once: its findings share one key."""
    found = {s.finding.subject: s for s in steps if s.stage == "domain"}
    unique = {check.text: check for check in checks}
    return tuple((check, found.get(text)) for text, check in unique.items())


def split_variants(check: ops.Check, steps: tuple[Step, ...]) -> tuple[str, ...]:
    """The spellings of one value that the column rule ``check`` tells apart: it looks for
    some of them and not for the others ("A Coruña", not "A Coruna"), so what it finds
    depends on how the value is written.

    Returns:
        Every spelling of those values, or () when there is none or a step of ``steps``
        already wrote each value in one way. Spellings that only differ in case are never
        told apart: the rule ignores it.
    """
    texts = check.texts
    step = next(
        (s for s in steps if s.finding.kind == "spelling" and s.finding.column == check.column),
        None,
    )
    if not texts or step is None or step.applied:
        return ()
    # The spellings of one value become the same text, whatever the choice.
    groups: dict[tuple[str, ...], list[str]] = {}
    for respelling in step.finding.respellings:
        if respelling.variant:
            groups.setdefault(respelling.becomes, []).append(respelling.written)
    return tuple(
        written
        for group in groups.values()
        if len({w.casefold() in texts for w in group}) > 1
        for written in group
    )


def replay(df: pd.DataFrame, applied: tuple[ops.Op, ...]) -> pd.DataFrame:
    """``df`` with the operations of a run applied in order: the same clean dataset."""
    for op in applied:
        df = op.apply(df)
    return df
