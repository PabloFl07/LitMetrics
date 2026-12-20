"""Tab Steps of the Cleaning page: the rules in use and what each one decided or found, then what
was detected on its own, by stage. Each finding is a ``step_card``.
"""

from collections.abc import Callable, Mapping

import streamlit as st

from litmetrics.core.clean.detectors import STAGE_TITLES, STAGES
from litmetrics.core.clean.engine import CleanRun
from litmetrics.core.clean.findings import Finding
from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import Rule, Ruleset
from litmetrics.core.clean.steps import Step, found_if_on, steps_by_check, steps_by_rule
from litmetrics.core.clean.vocabulary import DecidedBy, Stage, Status
from litmetrics.ui import phrasing, state, text
from litmetrics.ui.pages.clean import column_rules_editor, step_card, step_dialogs

# Filter of the tab: label -> which steps it keeps.
_ALL, _APPLIED, _BY_USER = "All", "Applied", "Decided by you"
_FILTERS: Mapping[str, Callable[[Step], bool]] = {
    _ALL: lambda s: True,
    _APPLIED: lambda s: s.applied,
    _BY_USER: lambda s: s.chosen_by_user,
}


def draw(run: CleanRun, ruleset: Ruleset) -> None:
    """The general rules of ``ruleset`` and what each decided, the column rules and what each
    found, then every other finding by stage, in the order the engine went through them."""
    checks = state.get_clean_domain()
    if not run.steps and not ruleset.rules and not checks:
        st.success("Nothing to clean: no detector found anything.")
        return
    shown = state.kept_widget(
        st.segmented_control, "Show", tuple(_FILTERS), key=state.widget_key("clean_filter"),
        default=_ALL, required=True, label_visibility="collapsed",
    )  # fmt: skip
    keep = _FILTERS[shown or _ALL]
    rules = _rules_shown(ruleset, run, shown)
    # Every column rule, also those that found nothing: the user sees that it is in use.
    checked = [
        (check, step)
        for check, step in steps_by_check(checks, run.steps)
        if (keep(step) if step is not None else shown == _ALL)
    ]
    by_stage = {
        stage: steps
        for stage in STAGES
        if stage is not Stage.DOMAIN
        and (steps := [s for s in run.steps if s.stage is stage and keep(s)])
    }
    if not rules and not checked and not by_stage:
        st.info("No step matches this filter.")
        return
    # Number of each general rule, as listed: what "who decided" names.
    numbers: dict[str, int] = {}
    for n, rule in enumerate(ruleset.rules, 1):
        numbers.setdefault(rule.text, n)
    if rules or checked:
        st.header("Rules", anchor=False)
    if rules:
        st.subheader("General rules", anchor=False)
        for number, rule, decided in rules:
            _rule(number, rule, decided, found_if_on(rule, run.steps))
    if checked:
        st.subheader(STAGE_TITLES[Stage.DOMAIN], anchor=False)
        _column_rules(checked, run, numbers)
    if by_stage:
        st.header("Autodetected", anchor=False)
    for stage, steps in by_stage.items():
        st.subheader(STAGE_TITLES[stage], anchor=False)
        for step in steps:
            step_card.step_card(step, run, numbers)


def _rules_shown(
    ruleset: Ruleset, run: CleanRun, shown: str | None
) -> list[tuple[int, Rule, tuple[Step, ...]]]:
    """The general rules the filter keeps: number, rule and the steps it decided."""
    if shown == _BY_USER:
        return []
    return [
        (n, rule, decided)
        for n, (rule, decided) in enumerate(steps_by_rule(ruleset, run.steps), 1)
        if shown != _APPLIED or any(s.applied for s in decided)
    ]


def _column_rules(
    checked: list[tuple[Check, Step | None]], run: CleanRun, numbers: dict[str, int]
) -> None:
    """The column rules, each with its finding if some value breaks it, under a warning about
    the spelling variants that may change them."""
    off = state.get_clean_checks_off()
    # A rule turned off or not checked finds nothing that variants could change.
    in_use = (
        check for check, step in checked
        if check.text not in off and not (step is not None and step.finding.unchecked)
    )  # fmt: skip
    column_rules_editor.variants_warning(in_use, run.steps)
    for check, step in checked:
        if step is not None:
            step_card.step_card(step, run, numbers, check)
        else:
            _check_without_step(check)


def _rule(number: int, rule: Rule, decided: tuple[Step, ...], if_on: tuple[Finding, ...]) -> None:
    """One general rule as an expander: its sentence and how many findings it applied to in
    the header; inside, its reason and those findings, each with what was done, and the
    checkbox that turns it on or off. Turned off, the findings are those it would decide
    (``if_on``)."""
    on = rule.text not in state.get_clean_rules_off()
    applied = sum(s.applied for s in decided)
    if not on:
        tag = step_card.STATUS_TAG[Status.OFF]
    elif not decided:
        tag = ":gray-badge[No match]"
    elif applied:
        tag = f":green-badge[Applied to {applied}]"
    elif all(s.status is Status.LEFT for s in decided):
        tag = ":gray-badge[Left as is]"
    else:
        tag = ":gray-badge[Not applied]"
    label = (
        f"{step_card.sentence_title(phrasing.rule_sentence(rule))} :blue-badge[Rule {number}] {tag}"
    )
    with st.expander(label, key=state.widget_key(f"clean_rule_step_{number}")):
        about, corner = st.columns(step_card.RULE_LAYOUT)
    with corner, step_card.right():
        step_card.active_box(f"clean_rule_on_{number}", rule.text, on, state.set_clean_rule_on)
    with about:
        if rule.why:
            st.markdown(f":material/info: {text.md(rule.why)}")
        if on:
            lines = [f"{_found(step.finding)}, {_done(step)}" for step in decided]
        else:
            lines = [_found(finding) for finding in if_on]
        if not lines:
            st.markdown("No finding of this dataset matches it.")
            return
        st.markdown("\n".join(f"- {line}" for line in lines))


def _found(finding: Finding) -> str:
    """Markdown of ``finding`` in the list of a rule: its title and how much it touches."""
    return f"{step_dialogs.title_md(finding)}: {text.amount(finding.affected, finding.unit)}"


def _done(step: Step) -> str:
    """What was done about ``step``, in the list of the rule that decided it."""
    if step.decided_by == DecidedBy.LIMIT:
        return "blocked by the ruleset's limits"
    return {Status.APPLIED: "applied", Status.LEFT: "left as it is"}.get(step.status, "not applied")


def _check_without_step(check: Check) -> None:
    """One column rule that no value breaks, as an expander: it has no finding to show."""
    off = check.text in state.get_clean_checks_off()
    tag = step_card.STATUS_TAG[Status.OFF] if off else ":gray-badge[No match]"
    label = f"{step_card.sentence_title(phrasing.check_sentence(check))} {tag}"
    with st.expander(label, key=state.widget_key(f"clean_rule_step_column_{check.text}")):
        about, corner = st.columns(step_card.RULE_LAYOUT)
    with corner, step_card.right():
        step_card.check_active(check)
    about.markdown(
        "No value breaks this rule after the steps before it. Missing values are not checked."
    )
