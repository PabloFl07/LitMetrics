"""One finding in the tab Steps of the Cleaning page: what was found, who decided what was done and
the selector to decide it, in an expander. Its tables open in dialogs (``step_dialogs``).
"""

from collections.abc import Callable
from functools import partial

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from litmetrics.core.clean.engine import CleanRun
from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.steps import Step
from litmetrics.core.clean.vocabulary import Action, DecidedBy, Status
from litmetrics.ui import phrasing, state, text
from litmetrics.ui.pages.clean import rule_cards, step_dialogs

# How "who decided" is shown: label and badge color.
_DECIDED_BY = {
    DecidedBy.USER: ("You", "violet"),
    DecidedBy.RULE: ("Rule", "blue"),
    DecidedBy.DEFAULT: ("Default", "gray"),
    DecidedBy.LIMIT: ("Ruleset limit", "orange"),
}
# Tag of what became of a step (``Step.status``): always the last one of its header.
STATUS_TAG = {
    Status.APPLIED: ":green-badge[Applied]",
    Status.LEFT: ":gray-badge[Left as is]",
    Status.PENDING: ":gray-badge[Not applied]",
    Status.NOT_APPLIED: ":gray-badge[Not applied]",
    Status.OFF: ":gray-badge[Not applied]",
    Status.UNCHECKED: ":orange-badge[Not checked]",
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
# Widths inside the expander of a rule: its text, and "Active" in the top right corner.
RULE_LAYOUT = (4, 1)


def step_card(
    step: Step, run: CleanRun, numbers: dict[str, int], check: Check | None = None
) -> None:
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
    with st.expander(
        _header(step, numbers, check), key=state.widget_key(f"clean_step_{finding.key}")
    ):
        if check is None:
            about, decide = st.columns([4, 3], vertical_alignment="center")
        elif finding.unchecked:  # no selector: its reason beside "Active"
            about, decide = st.columns(RULE_LAYOUT)
        else:
            decide, about = st.container(), st.container()
    with about:
        _about(step, run, numbers, is_rule=check is not None)
    with decide, right():
        _action(step)
        if check is not None:
            check_active(check)


def _header(step: Step, numbers: dict[str, int], check: Check | None) -> str:
    """Markdown of the header of a finding: its title, how much it touches and its tags.

    How much goes right after the title: inside the title's element (bold, or the sentence), so
    it stays with it on the left (styles: not bold). Tags read from the right: what became of it
    (always last, so they line up from step to step), who decided, then whether earlier steps
    changed it.
    """
    finding = step.finding
    # Before it, struck through, how much it touched before other steps changed it.
    before = "" if step.affected_before is None else f"~~{step.affected_before:,}~~ "
    amount = text.amount(finding.affected, finding.unit)
    size = "" if finding.unchecked else f" :gray[· {before}{amount}]"
    if check is not None:
        title = sentence_title(phrasing.check_sentence(check), size)
    else:
        title = f"**{step_dialogs.title_md(finding)}{size}**"
    # "2!": how many earlier steps changed it. The button inside says what it means.
    affected = f":{_AFFECTED_COLOR}-badge[{len(step.after)}!] " if step.after else ""
    # Nobody decided a pending finding, nor one that could not be checked, and nothing was
    # decided for a rule turned off: no "who" tag.
    decided = ""
    if step.status not in (Status.PENDING, Status.OFF, Status.UNCHECKED):
        color = _DECIDED_BY[step.decided_by][1]
        decided = f":{color}-badge[{text.md(who(step, numbers))}] "
    return f"{title} {affected}{decided}{STATUS_TAG[step.status]}"


def _about(step: Step, run: CleanRun, numbers: dict[str, int], *, is_rule: bool) -> None:
    """Why a finding was found and decided, with the buttons that open its tables. Body text,
    not captions: captions are small and grey, hard to read in a list of steps."""
    finding = step.finding
    # The reason of a broken column rule only repeats it as written: the title says it.
    if not is_rule or finding.unchecked:
        st.markdown(text.md_bold(finding.reason, finding.emphasis))
    if finding.respellings:
        n = sum(r.variant for r in finding.respellings)  # two or more
        if _link(f"See the {n:,} variants", f"clean_changes_{finding.key}", "list"):
            step_dialogs.changes_dialog(finding)
    if n := len(step.after):
        label = "See the step that affects it" if n == 1 else f"See the {n} steps that affect it"
        if _link(label, f"clean_affected_{finding.key}", "link"):
            influences = step_dialogs.influences(step, run, partial(who, numbers=numbers))
            step_dialogs.influences_dialog(finding, influences, step_dialogs.loaded(step, run))
    if step.why:
        st.markdown(f":material/info: {text.md(step.why)}")
    if step.confirmed:
        st.markdown(f":material/person: {_CONFIRMED}")


def _link(label: str, name: str, icon: str) -> bool:
    """A button, drawn as text, that opens a table of the finding."""
    return st.button(label, key=state.widget_key(name), icon=f":material/{icon}:", type="tertiary")


def who(step: Step, numbers: dict[str, int]) -> str:
    """Who decided ``step``: "You", "Default", or the number of the general rule."""
    if step.decided_by == DecidedBy.RULE and step.rule in numbers:
        return f"Rule {numbers[step.rule]}"
    return _DECIDED_BY[step.decided_by][0]


def _action(step: Step) -> None:
    """Selector of the action of a finding and, at its right, Reset: the way back to the
    ruleset's choice. Drawn inside a horizontal container.

    Reset is also there when a rule decides the same as the user (``Step.confirmed``): the
    user's choice is still kept, and would decide again without the rule. So it is for a
    column rule turned off, whose selector shows what it would do but cannot be changed.

    The selector is empty while nobody has decided a finding whose default is to leave it
    (``Status.PENDING``), and when the action chosen was not applied (``Status.NOT_APPLIED``:
    a limit blocked it). Picking the option already shown changes nothing, so showing "Leave as it
    is" or the blocked action would not let the user choose it."""
    finding = step.finding
    actions = list(finding.actions)
    if len(actions) == 1:
        return
    labels = {c.action: c.label for c in finding.choices} | {Action.SKIP: "Leave as it is"}
    empty = step.status in (Status.PENDING, Status.NOT_APPLIED)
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


def sentence_title(sentence: phrasing.Sentence, end: str = "") -> str:
    """Markdown of a rule's sentence as the title of a header, as its card in the side panel,
    followed by ``end`` (Markdown). All in one emphasis (styles: not italic): the header is a
    flex row, where each bold part would otherwise be an item of its own. With ``_``, so it
    does not join the ``**`` of a bold part at either end."""
    return f"_{rule_cards.sentence_md(sentence)}{end}_"


def right() -> DeltaGenerator:
    """A row for the controls of an expander, at its right edge, under its header's end."""
    return st.container(
        horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"
    )


def active_box(name: str, rule: str, on: bool, turn: Callable[[str, bool], None]) -> None:
    """Checkbox, drawn inside ``right``, that turns the rule with text ``rule`` on or off
    with ``turn`` (``state.set_clean_rule_on`` or ``set_clean_check_on``), without editing it.

    Its value is set before each draw: another rule may take the place its key (``name``)
    stands for, and Streamlit drops it while the Steps tab is closed."""
    key = state.widget_key(name)
    state.set_widget(key, on)
    st.checkbox("Active", key=key, on_change=_turn, args=(rule, key, turn), width="content")


def _turn(rule: str, key: str, turn: Callable[[str, bool], None]) -> None:
    """Turn ``rule`` on or off, as its checkbox says (a callback)."""
    turn(rule, state.widget_value(key))


def check_active(check: Check) -> None:
    """The "Active" checkbox of a column rule."""
    on = check.text not in state.get_clean_checks_off()
    active_box(f"clean_check_on_{check.text}", check.text, on, state.set_clean_check_on)
