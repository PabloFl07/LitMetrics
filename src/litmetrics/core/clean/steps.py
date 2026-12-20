"""The result of a run, finding by finding: ``Step``, and questions about a list of them.

A step says what was found, what was done about it, who decided it and which earlier steps
changed it. The engine makes them (``engine.py``); the page and the report read them.
"""

from dataclasses import dataclass, field

from litmetrics.core.clean import ops
from litmetrics.core.clean.findings import Finding
from litmetrics.core.clean.ruleset import Rule, Ruleset
from litmetrics.core.clean.vocabulary import Action, DecidedBy, Kind, Stage, Status


@dataclass(frozen=True)
class Decision:
    """What ``resolve`` decided for one finding.

    Attributes:
        action: The action.
        by: ``DecidedBy.USER``, ``DecidedBy.RULE`` or ``DecidedBy.DEFAULT``.
        rule: The rule that decided, as a sentence, or "".
        why: The rule's reason, or "".
        only: For a rule on each value, the check a value must meet to get the action.
        confirmed: For a rule, whether the user chose the same action. If the rule would do
            less than the user chose, the decision is the user's (``_narrow``, ``_settle``).
    """

    action: Action
    by: DecidedBy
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
        stage: The stage that found it.
        finding: What was found.
        action: The action taken (``Action.SKIP`` when nothing was applied).
        decided_by: Who decided it.
        rule: The ruleset rule that decided, as a sentence (``Rule.text``), or "".
        why: Why that action: the rule's reason, the limit passed, or "".
        key: Key of the state after the step (the one before it when nothing was applied).
        after: The earlier applied steps that changed the result of its finding, in order.
        op: The operation applied, or None when nothing was.
        chosen: The action decided, before a limit or a rule's condition on each value could
            leave it unapplied (``action`` is then ``Action.SKIP``).
        confirmed: For a step decided by a rule, whether the user chose the same action. That
            choice is kept: it decides again if the rule stops doing so.
        off: Whether it is of a column rule turned off: ``chosen`` is what it would do.
        if_on: The general rules turned off that would decide it, each if only it were on:
            (``Rule.text``, the finding with what the rule would touch).
    """

    stage: Stage
    finding: Finding
    action: Action
    decided_by: DecidedBy
    rule: str = ""
    why: str = ""
    key: str = ""
    after: tuple[Influence, ...] = ()
    op: ops.Op | None = None
    chosen: Action = Action.SKIP
    confirmed: bool = False
    off: bool = False
    if_on: tuple[tuple[str, Finding], ...] = ()

    @property
    def chosen_by_user(self) -> bool:
        """Whether a choice of the user is kept here: it decided (or would, for a column rule
        turned off), or agrees with the rule that did."""
        return self.decided_by == DecidedBy.USER or self.confirmed

    @property
    def applied(self) -> bool:
        return self.action != Action.SKIP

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
    def status(self) -> Status:
        """What became of it. Leaving a finding as it is because nobody decided
        (``Status.PENDING``) is not the same as deciding so (``Status.LEFT``)."""
        if self.off:
            return Status.OFF
        if self.finding.unchecked:
            return Status.UNCHECKED
        if self.applied:
            return Status.APPLIED
        if self.decided_by == DecidedBy.LIMIT or self.chosen != Action.SKIP:
            return Status.NOT_APPLIED
        return Status.PENDING if self.decided_by == DecidedBy.DEFAULT else Status.LEFT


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
        if number is not None and step.decided_by in (DecidedBy.RULE, DecidedBy.LIMIT):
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
    found = {s.finding.subject: s for s in steps if s.stage is Stage.DOMAIN}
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
        (s for s in steps if s.finding.kind is Kind.SPELLING and s.finding.column == check.column),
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
