"""Cleaning page: the entry point, the side panel and the tabs Steps and Report.

Layout: the main column (2/3) holds the tabs; the side panel (1/3, ``.st-key-clean_side``,
kept in view while the page scrolls) holds, from the top, the numbers before and after (2 x 2
and the time), the actions on the clean dataset, the ruleset (``ruleset_panel``) and the column
rules (``column_rules``).

The actions on the clean dataset: use it now (kept in memory as another dataset, so the
original stays), export it as a file (the Export dialog of the sidebar), or forget the user's
decisions. A report is saved in the history (``cache.save_report``,
``CleanConfig.max_reports``, FIFO) when the user uses the clean dataset or downloads it from
the export dialog. The history is shown even without a dataset, so the reports of earlier
work can still be downloaded.
"""

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from litmetrics.config import CleanConfig
from litmetrics.core.clean import phrasing, report
from litmetrics.core.clean.detectors import SKIP, STAGE_TITLES, STAGES, Finding
from litmetrics.core.clean.engine import (
    APPLIED,
    BY_DEFAULT,
    BY_LIMIT,
    BY_RULE,
    BY_USER,
    LEFT,
    NOT_APPLIED,
    OFF,
    PENDING,
    UNCHECKED,
    Cleaner,
    CleanRun,
    Outcome,
    Step,
    found_if_on,
    steps_by_check,
    steps_by_rule,
)
from litmetrics.core.clean.history import EXPORTED, USED, SavedReport
from litmetrics.core.clean.ops import Check, DropColumns
from litmetrics.core.clean.ruleset import Rule, Ruleset
from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.schema import prepare_dataset
from litmetrics.ui import cache, sidebar, state, style, text
from litmetrics.ui.pages.clean import column_rules, ruleset_panel

_CFG = CleanConfig

_STEPS_TAB = ":material/checklist: Steps"
_REPORT_TAB = ":material/description: Report"

# Filter of the Steps tab: label -> which steps it keeps.
_FILTERS = ("All", "Applied", "Decided by you")
# How "who decided" is shown: label and badge color.
_DECIDED_BY = {
    BY_USER: ("You", "violet"),
    BY_RULE: ("Rule", "blue"),
    BY_DEFAULT: ("Default", "gray"),
    BY_LIMIT: ("Ruleset limit", "orange"),
}
# Tag of what became of a step (``Step.status``): always the last one of its header.
_STATUS = {
    APPLIED: ":green-badge[Applied]",
    LEFT: ":gray-badge[Left as is]",
    PENDING: ":gray-badge[Not applied]",
    NOT_APPLIED: ":gray-badge[Not applied]",
    OFF: ":gray-badge[Not applied]",
    UNCHECKED: ":orange-badge[Not checked]",
}
# What the action selector says while it has nothing chosen (``_action``).
_UNDECIDED = "Choose an action"
# Note of a step decided by a rule when the user chose the same (``Step.confirmed``).
_CONFIRMED = "You chose this too. Your choice stays if the rule no longer decides."
# Badge of a finding whose result earlier applied steps changed (``Step.after``). Not
# "primary": too dark to read on a dark background.
_AFFECTED_COLOR = "blue"
# Width (px) of the action selector of a step, compact (styles: ``clean_action_``): fits
# "Fill with the median (12,345.5)", and leaves room at its right for Reset.
_ACTION_WIDTH = 200
# Stage of the findings of the column rules: drawn under "Rules" with the general rules, not
# among the autodetected findings.
_COLUMN_RULES_STAGE = "domain"
# Widths inside the expander of a rule: its text, and "Active" in the top right corner.
_RULE_LAYOUT = (4, 1)
# Widths of the main column and the side panel.
_LAYOUT = (2, 1)


def clean_page() -> None:
    """Entry point registered in app.py."""
    dataset = state.get_dataset()
    dataset_id = state.get_dataset_id()
    if dataset is None or dataset_id is None:
        st.info("Load a file in the Load page to clean it.")
        _history()
        return
    if dataset.n_cols == 0:
        st.info("The dataset has no columns to clean.")
        return

    cleaner = cache.cleaner(dataset_id, dataset.df)
    with st.spinner("Cleaning…", show_time=True):
        # Column rules are validated on the dataset as they will see it: after Types.
        ruleset, error = ruleset_panel.prepare(dataset_id, partial(_rules_frame, cleaner))
        rules_df = _rules_frame(cleaner, ruleset)
        run = cleaner.run(_with_off(ruleset), state.get_clean_domain(), state.get_clean_decisions())
    main, side = st.columns(_LAYOUT, gap="medium")
    with side, st.container(key="clean_side"):
        _summary(run, dataset)
        _actions(run, dataset)
        st.divider()
        ruleset_panel.draw(ruleset, error, rules_df, run.steps)
        column_rules.draw(rules_df, run.steps)
    with main:
        # on_change="rerun": only the open tab runs (R-E1).
        steps, downloads = st.tabs(
            [_STEPS_TAB, _REPORT_TAB],
            on_change="rerun",
            key=state.widget_key("clean_tab"),
        )
        if steps.open:
            with steps:
                _steps(run, ruleset)
        if downloads.open:
            with downloads:
                _report(run, dataset)


# Run and side panel


def _rules_frame(cleaner: Cleaner, ruleset: Ruleset) -> pd.DataFrame:
    """The dataset as the column rules see it with ``ruleset`` and the user's decisions."""
    return cleaner.rules_frame(_with_off(ruleset), state.get_clean_decisions())


def _with_off(ruleset: Ruleset) -> Ruleset:
    """``ruleset`` with the rules turned off, for a run. Only for that: the ruleset being
    edited does not have them."""
    return replace(
        ruleset, rules_off=state.get_clean_rules_off(), checks_off=state.get_clean_checks_off()
    )


def _summary(run: CleanRun, dataset: LoadedDataset) -> None:
    """Rows, columns, steps applied and cells changed (2 x 2)."""
    rows_before = len(dataset.df)
    applied = sum(s.applied for s in run.steps)
    dropped = run.df.shape[1] - dataset.n_cols
    with st.container(key="headline"):
        rows, columns = st.columns(2)
        findings, cells = st.columns(2)
    rows.metric(
        "Rows", f"{len(run.df):,}", delta=f"{len(run.df) - rows_before:,}" if run.rows_dropped
        else None, delta_color="off", icon=":material/table_rows:", border=True,
    )  # fmt: skip
    columns.metric(
        "Columns", run.df.shape[1], delta=dropped or None, delta_color="off",
        icon=":material/view_column:", border=True,
    )  # fmt: skip
    # Short values and labels, no help icon: four metrics fit in a third of a 1280 px window.
    findings.metric(
        "Applied", f"{applied}/{len(run.steps)}", icon=":material/checklist:", border=True
    )
    cells.metric("Changed", f"{run.cells_changed:,}", icon=":material/edit:", border=True)


def _actions(run: CleanRun, dataset: LoadedDataset) -> None:
    """Use or export the clean dataset, or forget the user's decisions, at full width."""
    applied = sum(s.applied for s in run.steps)
    st.button(
        "Use the clean dataset", type="primary", icon=":material/done_all:",
        disabled=applied == 0, on_click=_use_clean, args=(run, dataset), width="stretch",
        help="Keep the result as another dataset in memory and make it the active one. The "
        "original stays: switch back to it in the sidebar.",
    )  # fmt: skip
    if st.button(
        "Export clean dataset", icon=":material/download:", disabled=applied == 0,
        width="stretch", help="Download the result as a file, to work with it later.",
    ):  # fmt: skip
        saved = _saved_report(run, dataset, EXPORTED)
        sidebar.export_dialog(
            _clean_dataset(run, dataset), "clean", partial(cache.save_report, saved)
        )
    decided = len(state.get_clean_decisions())
    st.button(
        {0: "No decisions of yours", 1: "Forget my decision"}.get(
            decided, f"Forget my {decided} decisions"
        ),
        icon=":material/undo:", disabled=not decided, on_click=state.clear_clean_decisions,
        width="stretch",
    )  # fmt: skip


def _use_clean(run: CleanRun, dataset: LoadedDataset) -> None:
    """Keep the clean dataset in the library and make it the active one (a callback).

    Its id is the key of the run's last state: the same steps on the same data give the same
    id, so using it twice does not keep it twice. Its report goes to the history.
    """
    cache.save_report(_saved_report(run, dataset, USED))
    clean, schema = prepare_dataset(_clean_dataset(run, dataset))
    cache.keep_dataset(run.key, clean, schema)
    state.switch_dataset(clean, run.key, schema)
    st.toast(f"Now using {clean.name}.", icon=":material/done_all:")


def _saved_report(run: CleanRun, dataset: LoadedDataset, action: str) -> SavedReport:
    """The report of ``run`` as an entry of the history, saved now for ``action``."""
    return SavedReport(run.key, dataset.name, datetime.now(), (action,), report.build(run))


def _clean_dataset(run: CleanRun, dataset: LoadedDataset) -> LoadedDataset:
    """The result of ``run`` as a dataset: the original's name with "(clean)", same format."""
    applied = sum(s.applied for s in run.steps)
    return LoadedDataset(
        run.df,
        f"{dataset.name} (clean)",
        dataset.format,
        {**dataset.details, "Cleaned": f"ruleset {run.ruleset}, {applied} steps applied"},
    )


# Steps


def _steps(run: CleanRun, ruleset: Ruleset) -> None:
    """The general rules of ``ruleset`` and what each decided, the column rules and what each
    found, then every other finding by stage, in the order the engine went through them."""
    checks = state.get_clean_domain()
    if not run.steps and not ruleset.rules and not checks:
        st.success("Nothing to clean: no detector found anything.")
        return
    shown = state.kept_widget(
        st.segmented_control, "Show", _FILTERS, key=state.widget_key("clean_filter"),
        default=_FILTERS[0], required=True, label_visibility="collapsed",
    )  # fmt: skip
    keep = {
        "All": lambda s: True,
        "Applied": lambda s: s.applied,
        "Decided by you": lambda s: s.chosen_by_user,
    }[shown or _FILTERS[0]]
    numbers: dict[str, int] = {}
    for n, rule in enumerate(ruleset.rules, 1):
        numbers.setdefault(rule.text, n)
    rules = []
    if shown != "Decided by you":
        rules = [
            (n, rule, decided)
            for n, (rule, decided) in enumerate(steps_by_rule(ruleset, run.steps), 1)
            if shown != "Applied" or any(s.applied for s in decided)
        ]
    by_stage = {
        stage: steps
        for stage, _ in STAGES
        if stage != _COLUMN_RULES_STAGE
        and (steps := [s for s in run.steps if s.stage == stage and keep(s)])
    }
    # Every column rule, also those that found nothing: the user sees that it is in use.
    checked = [
        (check, step)
        for check, step in steps_by_check(checks, run.steps)
        if (keep(step) if step is not None else shown == "All")
    ]
    if not rules and not checked and not by_stage:
        st.info("No step matches this filter.")
        return
    if rules or checked:
        st.header("Rules", anchor=False)
    if rules:
        st.subheader("General rules", anchor=False)
        for number, rule, decided in rules:
            _rule(number, rule, decided, found_if_on(rule, run.steps))
    if checked:
        st.subheader(STAGE_TITLES[_COLUMN_RULES_STAGE], anchor=False)
        off = state.get_clean_checks_off()
        # A rule turned off or not checked finds nothing that variants could change.
        in_use = (
            check for check, step in checked
            if check.text not in off and not (step is not None and step.finding.unchecked)
        )  # fmt: skip
        column_rules.variants_warning(in_use, run.steps)
        for check, step in checked:
            if step is not None:
                _step(step, run, numbers, check)
            else:
                _check_without_step(check)
    if by_stage:
        st.header("Autodetected", anchor=False)
    for stage, steps in by_stage.items():
        st.subheader(STAGE_TITLES[stage], anchor=False)
        for step in steps:
            _step(step, run, numbers)


def _rule(number: int, rule: Rule, decided: tuple[Step, ...], if_on: tuple[Finding, ...]) -> None:
    """One general rule as an expander: its sentence and how many findings it applied to in
    the header; inside, its reason and those findings, each with what was done, and the
    checkbox that turns it on or off. Turned off, the findings are those it would decide
    (``if_on``)."""
    on = rule.text not in state.get_clean_rules_off()
    applied = sum(s.applied for s in decided)
    if not on:
        tag = _STATUS[OFF]
    elif not decided:
        tag = ":gray-badge[No match]"
    elif applied:
        tag = f":green-badge[Applied to {applied}]"
    elif all(s.status == LEFT for s in decided):
        tag = ":gray-badge[Left as is]"
    else:
        tag = ":gray-badge[Not applied]"
    label = f"{_sentence(phrasing.rule_sentence(rule))} :blue-badge[Rule {number}] {tag}"
    with st.expander(label, key=state.widget_key(f"clean_rule_step_{number}")):
        about, corner = st.columns(_RULE_LAYOUT)
    with corner, _right():
        _active(f"clean_rule_on_{number}", rule.text, on, state.set_clean_rule_on)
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
    return f"{_title(finding)}: {_amount(finding.affected, finding.unit)}"


def _done(step: Step) -> str:
    """What was done about ``step``, in the list of the rule that decided it."""
    if step.decided_by == BY_LIMIT:
        return "blocked by the ruleset's limits"
    return {APPLIED: "applied", LEFT: "left as it is"}.get(step.status, "not applied")


def _active(name: str, rule: str, on: bool, turn: Callable[[str, bool], None]) -> None:
    """Checkbox, drawn inside ``_right``, that turns the rule with text ``rule`` on or off
    with ``turn`` (``state.set_clean_rule_on`` or ``set_clean_check_on``), without editing it.

    Its value is set before each draw: another rule may take the place its key (``name``)
    stands for, and Streamlit drops it while the Steps tab is closed."""
    key = state.widget_key(name)
    state.set_widget(key, on)
    st.checkbox("Active", key=key, on_change=_turn, args=(rule, key, turn), width="content")


def _turn(rule: str, key: str, turn: Callable[[str, bool], None]) -> None:
    """Turn ``rule`` on or off, as its checkbox says (a callback)."""
    turn(rule, state.widget_value(key))


def _check_active(check: Check) -> None:
    """The "Active" checkbox of a column rule."""
    on = check.text not in state.get_clean_checks_off()
    _active(f"clean_check_on_{check.text}", check.text, on, state.set_clean_check_on)


def _check_without_step(check: Check) -> None:
    """One column rule that no value breaks, as an expander: it has no finding to show."""
    off = check.text in state.get_clean_checks_off()
    tag = _STATUS[OFF] if off else ":gray-badge[No match]"
    label = f"{_sentence(phrasing.check_sentence(check))} {tag}"
    with st.expander(label, key=state.widget_key(f"clean_rule_step_column_{check.text}")):
        about, corner = st.columns(_RULE_LAYOUT)
    with corner, _right():
        _check_active(check)
    about.markdown(
        "No value breaks this rule after the steps before it. Missing values are not checked."
    )


def _sentence(sentence: phrasing.Sentence, end: str = "") -> str:
    """Markdown of a rule's sentence as the title of a header, as its card in the side panel,
    followed by ``end`` (Markdown). All in one emphasis (styles: not italic): the header is a
    flex row, where each bold part would otherwise be an item of its own. With ``_``, so it
    does not join the ``**`` of a bold part at either end."""
    return f"_{ruleset_panel.sentence_md(sentence)}{end}_"


def _title(finding: Finding) -> str:
    """Markdown of the title of ``finding``, with its column as a chip, as the column rules
    draw it: "Extra spaces in 'city'" -> "Extra spaces in :gray-badge[city]". The title
    quotes it ("'city'") so the reports read well; a title that does not is drawn as is."""
    quoted = f"'{finding.column}'"
    if finding.column is None or quoted not in finding.title:
        return text.md(finding.title)
    before, after = finding.title.split(quoted, 1)
    return f"{text.md(before)}:gray-badge[{text.md(finding.column)}]{text.md(after)}"


def _step(step: Step, run: CleanRun, numbers: dict[str, int], check: Check | None = None) -> None:
    """One finding as an expander: title and tags in the header; inside, the short reason,
    who decided and why, a button to see the steps that affected it and the selector of the
    action. With ``check``, the column rule the finding breaks, the title is the sentence of
    the rule, and its "Active" checkbox is in the top right corner, in one row with the
    selector: the row takes the full width, over the text, so it also fits with Reset.

    Its content is always drawn, not only while open (``on_change="rerun"``): a lazy expander
    reruns the page on every click and its content arrives in jumps. The content is light, and
    the ``key`` keeps the expander open when a decision changes the tags in its header.
    """
    finding = step.finding
    done = _STATUS[step.status]
    # Nobody decided a pending finding, nor one that could not be checked, and nothing was
    # decided for a rule turned off: no "who" tag.
    who = ""
    if step.status not in (PENDING, OFF, UNCHECKED):
        color = _DECIDED_BY[step.decided_by][1]
        who = f":{color}-badge[{text.md(_who(step, numbers))}] "
    # How much it touches, right after the title: inside the title's element (bold, or the
    # sentence), so it stays with it on the left (styles: not bold). Tags read from the right:
    # what became of it (always last, so they line up from step to step), who decided, then
    # whether earlier steps changed it.
    # Before it, struck through, how much it touched before other steps changed it.
    before = "" if step.affected_before is None else f"~~{step.affected_before:,}~~ "
    size = f" :gray[· {before}{_amount(finding.affected, finding.unit)}]"
    if finding.unchecked:
        size = ""
    if check is not None:
        title = _sentence(phrasing.check_sentence(check), size)
    else:
        title = f"**{_title(finding)}{size}**"
    # "2!": how many earlier steps changed it. The button inside says what it means.
    affected = f":{_AFFECTED_COLOR}-badge[{len(step.after)}!] " if step.after else ""
    label = f"{title} {affected}{who}{done}"
    with st.expander(label, key=state.widget_key(f"clean_step_{finding.key}")):
        if check is None:
            about, decide = st.columns([4, 3], vertical_alignment="center")
        elif finding.unchecked:  # no selector: its reason beside "Active"
            about, decide = st.columns(_RULE_LAYOUT)
        else:
            decide, about = st.container(), st.container()
    # Body text, not captions: captions are small and grey, hard to read in a list of steps.
    with about:
        # The reason of a broken column rule only repeats it as written: the title says it.
        if check is None or finding.unchecked:
            st.markdown(text.md_bold(finding.reason, finding.emphasis))
        if finding.respellings:
            n = sum(r.variant for r in finding.respellings)  # two or more
            if st.button(
                f"See the {n:,} variants",
                key=state.widget_key(f"clean_changes_{finding.key}"),
                icon=":material/list:", type="tertiary",
            ):  # fmt: skip
                _changes_dialog(finding)
        if step.after:
            n = len(step.after)
            if st.button(
                "See the step that affects it" if n == 1 else f"See the {n} steps that affect it",
                key=state.widget_key(f"clean_affected_{finding.key}"),
                icon=":material/link:", type="tertiary",
            ):  # fmt: skip
                _influences_dialog(finding, _influences(step, run, numbers), _loaded(step, run))
        if step.why:
            st.markdown(f":material/info: {text.md(step.why)}")
        if step.confirmed:
            st.markdown(f":material/person: {_CONFIRMED}")
    with decide, _right():
        _action(step)
        if check is not None:
            _check_active(check)


def _right() -> DeltaGenerator:
    """A row for the controls of an expander, at its right edge, under its header's end."""
    return st.container(
        horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"
    )


def _who(step: Step, numbers: dict[str, int]) -> str:
    """Who decided ``step``: "You", "Default", or the number of the general rule."""
    if step.decided_by == BY_RULE and step.rule in numbers:
        return f"Rule {numbers[step.rule]}"
    return _DECIDED_BY[step.decided_by][0]


def _influences(step: Step, run: CleanRun, numbers: dict[str, int]) -> pd.DataFrame:
    """The steps that changed the result of ``step``'s finding, one row each: what they did,
    who decided them, and the result before and after."""
    rules = {c.text: phrasing.plain(phrasing.check_sentence(c)) for c in state.get_clean_domain()}
    rows = []
    for influence in step.after:
        earlier = run.steps[influence.step]
        before, after = influence.before, influence.after
        same = before is not None and after is not None and before.affected == after.affected
        unit = step.finding.unit
        rows.append((
            rules.get(earlier.finding.subject, earlier.finding.title),
            _effect(earlier).capitalize(),
            _who(earlier, numbers),
            _result(before, unit, with_action=same),
            _result(after, unit, with_action=same),
        ))  # fmt: skip
    return pd.DataFrame(rows, columns=["Step", "What it did", "Decided by", "Before", "After"])


def _result(outcome: Outcome | None, unit: str, with_action: bool) -> str:
    """A result of a finding in a few words: "20 cells". ``with_action`` adds what is done,
    when the amount alone does not tell two results apart."""
    if outcome is None:
        return "Not found"
    if outcome.unchecked:
        return "Not checked"
    amount = _amount(outcome.affected, unit)
    return f"{amount}: {outcome.label or 'Leave as it is'}" if with_action else amount


def _loaded(step: Step, run: CleanRun) -> str:
    """For a missing values finding, how many there were in the dataset as loaded, when not
    as many as now; else ""."""
    finding = step.finding
    loaded = run.before.get(finding.column) if finding.column else None
    if finding.kind != "missing" or loaded is None or loaded.missing == finding.affected:
        return ""
    return (
        f"Missing in the dataset as loaded: {loaded.missing:,} "
        f"({loaded.missing / max(loaded.rows, 1):.1%}); now {finding.affected:,}."
    )


@st.dialog("Affected by", width="large", icon=":material/link:")
def _influences_dialog(finding: Finding, influences: pd.DataFrame, loaded: str) -> None:
    """The steps that changed the result of ``finding`` (``_influences``), in a table."""
    st.markdown(_title(finding))
    st.caption(
        "Applied steps that changed this result, in order. Before and After are this result "
        "just before and just after each step."
    )
    st.dataframe(influences, hide_index=True, width="stretch")
    if loaded:
        st.caption(loaded)


def _effect(step: Step) -> str:
    """What an applied step did, in a few words: "made 22 values missing"."""
    finding, op = step.finding, step.op
    if op is None:
        return "nothing"
    if op.drops_rows:
        return f"dropped {_amount(finding.affected, 'rows')}"
    if isinstance(op, DropColumns):
        return "dropped the column"
    if finding.unit == "values":
        return f"converted {_amount(finding.affected, 'values')}"
    if op.makes_missing:
        return f"made {_amount(finding.affected, 'values')} missing"
    return f"changed {_amount(finding.affected, finding.unit)}"


@st.dialog("Spelling variants", width="large")
def _changes_dialog(finding: Finding) -> None:
    """The variants of ``finding``, then the other values a choice would change, in tables:
    each value, its rows and what each choice writes."""
    st.markdown(_title(finding))
    st.caption(
        "What each action would write. It changes the whole column, not only the values with "
        "variants."
    )
    for title, variant in (("Values with variants", True), ("Other values", False)):
        rows = [(r.written, r.rows, *r.becomes) for r in finding.respellings
                if r.variant == variant]  # fmt: skip
        if rows:
            st.markdown(f"**{title}**")
            columns = ["Written", "Rows", *(c.label for c in finding.choices)]
            st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch")


def _amount(n: int, unit: str) -> str:
    """``n`` with its unit, singular for one: "1 column", "1,218 values". Units are plurals
    in "s" (``Finding.unit``)."""
    return f"{n:,} {unit.removesuffix('s') if n == 1 else unit}"


def _action(step: Step) -> None:
    """Selector of the action of a finding and, at its right, Reset: the way back to the
    ruleset's choice. Drawn inside a horizontal container.

    Reset is also there when a rule decides the same as the user (``Step.confirmed``): the
    user's choice is still kept, and would decide again without the rule. So it is for a
    column rule turned off, whose selector shows what it would do but cannot be changed.

    The selector is empty while nobody has decided a finding whose default is to leave it
    (``PENDING``), and when the action chosen was not applied (``NOT_APPLIED``: a limit
    blocked it). Picking the option already shown changes nothing, so showing "Leave as it
    is" or the blocked action would not let the user choose it."""
    finding = step.finding
    actions = list(finding.actions)
    if len(actions) == 1:
        return
    labels = {c.action: c.label for c in finding.choices} | {SKIP: "Leave as it is"}
    empty = step.status in (PENDING, NOT_APPLIED)
    # What it shows is part of the key: when a rule, the ruleset or Reset changes it, the
    # selector is drawn again showing it, instead of keeping an old choice.
    shown = "undecided" if empty else step.chosen
    key = state.widget_key(f"clean_action_{finding.key}_{shown}")
    st.selectbox(
        "Action", actions, index=None if empty else actions.index(step.chosen), key=key,
        format_func=labels.__getitem__, label_visibility="collapsed", placeholder=_UNDECIDED,
        on_change=_decide, args=(finding.key, key), width=_ACTION_WIDTH,
        disabled=step.off,
    )  # fmt: skip
    if step.chosen_by_user:
        st.button(
            "Reset", key=state.widget_key(f"clean_reset_{finding.key}"),
            icon=":material/undo:", type="tertiary",
            on_click=state.set_clean_decision, args=(finding.key, None),
            help="Forget your choice: the ruleset decides again.",
        )  # fmt: skip


def _decide(finding: str, key: str) -> None:
    """Keep the action picked for ``finding`` as the user's decision (a callback)."""
    if (action := state.widget_value(key)) is not None:
        state.set_clean_decision(finding, action)


# Report


def _report(run: CleanRun, dataset: LoadedDataset) -> None:
    """This run's report, then the history of saved reports."""
    st.subheader("This run", anchor=False)
    st.caption(
        "The report says what was found, what was done, who "
        "decided it and why, and how each column changed. It is for reviewing this result; to "
        "clean other files the same way, use a ruleset."
    )
    _downloads(report.build(run), Path(dataset.name).stem, "current")
    _history()


def _downloads(data: dict, stem: str, key: str) -> None:
    """The three download buttons of one report. Each file is written only when clicked."""
    formats = (
        ("Markdown", report.render_markdown, "md", "text/markdown"),
        ("HTML", report.render_html, "html", "text/html"),
        ("JSON", report.render_json, "json", "application/json"),
    )
    for where, (label, render, extension, mime) in zip(st.columns(3), formats, strict=True):
        where.download_button(
            label, partial(render, data), f"{stem}_cleaning.{extension}", mime,
            key=f"clean_report_{key}_{extension}", icon=":material/download:",
            on_click="ignore", width="stretch",
        )  # fmt: skip


def _history() -> None:
    """Saved reports, newest first, each downloadable in any format and removable."""
    saved = cache.saved_reports()
    st.subheader(f"Saved reports ({len(saved)} of {_CFG.max_reports})", anchor=False)
    st.caption(
        "A report is saved when you use or export a clean dataset. The last "
        f"{_CFG.max_reports} are kept: a new one removes the oldest."
    )
    if not saved:
        st.info("No reports saved yet.", icon=":material/history:")
        return
    for entry in saved:
        _saved(entry)
    st.button(
        "Delete all reports", icon=":material/delete_sweep:", type="tertiary",
        on_click=cache.clear_reports, key="clean_reports_clear",
    )  # fmt: skip


def _saved(entry: SavedReport) -> None:
    """One saved report: what was cleaned, when and how, its downloads and a delete button."""
    summary = entry.summary
    with style.card(f"clean_saved_{entry.id[:16]}"):
        about, remove = st.columns([12, 1], vertical_alignment="center")
        with about:
            done = " and ".join(entry.actions)
            st.markdown(
                f"**{text.md(entry.dataset)}** · {entry.saved_at:%Y-%m-%d %H:%M} · "
                f"ruleset {text.md(entry.ruleset)} · {done}"
            )
            st.caption(
                f"{summary['rows_before']:,} → {summary['rows_after']:,} rows, "
                f"{summary['columns_before']} → {summary['columns_after']} columns, "
                f"{summary['applied']} of {summary['findings']} steps applied."
            )
        remove.button(
            "", icon=":material/delete:", type="tertiary", help="Delete this report",
            key=f"clean_saved_delete_{entry.id}", on_click=cache.forget_report,
            args=(entry.id,),
        )  # fmt: skip
        stem = f"{Path(entry.dataset).stem}_{entry.saved_at:%Y%m%d_%H%M}"
        _downloads(dict(entry.data), stem, f"saved_{entry.id}")
