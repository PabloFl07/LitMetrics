"""Editor of the general rules of the ruleset being edited: a dialog with one card per rule.

Each card reads as the rule's sentence: *apply rule to* [subject] *whose* [measure] [operator]
[value] *, do* [action] *in* [scope], with an optional reason. The first rule that matches a
finding decides it, so the cards can be moved up and down. What the editor produces is the
JSON form of the rules (``ruleset.rule_dict``), validated on every change by the same function
that reads files (``ruleset.ruleset_of``): every problem is listed at once, by rule number, and
the rules are applied only when there is none. The limits (the stop-loss) are edited above
the rules.

The rows live in ``state.get_rule_editor`` as ids; each id names the widgets of one rule,
seeded from the ruleset when the dialog opens (``open_editor``, a callback) and when a row is
added. Widgets are never given a value when drawn: they read it from their key.
"""

from dataclasses import replace
from typing import Any

import pandas as pd
import streamlit as st

from litmetrics.core.clean.detectors import SKIP
from litmetrics.core.clean.ruleset import (
    ALL,
    FORMAT,
    MEASURES,
    SCOPES,
    SUBJECTS,
    VALUE,
    VALUE_SUBJECTS,
    VERSION,
    Rule,
    Ruleset,
    RulesetError,
    condition_value,
    operators,
    ruleset_of,
    shown,
)
from litmetrics.core.clean.stats import FLAG_METRICS
from litmetrics.ui import state, text

# Limits of the ruleset, edited as percentages.
_LIMIT_ROWS = "clean_limit_rows"
_LIMIT_CELLS = "clean_limit_cells"
# The measure of a rule with no condition: it decides every finding of its subject.
_ALWAYS = ""
# A new rule: missing values in any column, left as they are.
_NEW_RULE = Rule("missing", SKIP)
# Key of the Apply button.
_APPLY = "clean_rules_apply"
# Fields of a rule, one widget each ("flag" holds the value of a true/false measure).
_FIELDS = ("subject", "measure", "op", "value", "flag", "action", "scope", "why")


def _key(uid: int, field: str) -> str:
    return f"clean_rule_{uid}_{field}"


# Callbacks: they seed, move and drop the widgets of the rows


def open_editor(ruleset: Ruleset) -> None:
    """Fill the editor with the rules and limits of ``ruleset`` (the callback of the button
    that opens it)."""
    _forget(state.get_rule_editor())
    rows = []
    for rule in ruleset.rules:
        uid = state.new_editor_id()
        _seed(uid, rule)
        rows.append(uid)
    state.set_rule_editor(tuple(rows))
    state.set_widget(_LIMIT_ROWS, round(ruleset.limits.max_rows_dropped * 100, 2))
    state.set_widget(_LIMIT_CELLS, round(ruleset.limits.max_cells_changed * 100, 2))


def _seed(uid: int, rule: Rule) -> None:
    when = rule.when
    flag = when is not None and when.measure in FLAG_METRICS
    values = {
        "subject": rule.subject,
        "measure": when.measure if when is not None else _ALWAYS,
        "op": when.op if when is not None else "<",
        "value": "" if when is None or flag else shown(when.value),
        "flag": bool(when.value) if flag else True,  # type: ignore[union-attr]
        "action": rule.action,
        "scope": rule.scope,
        "why": rule.why,
    }
    for field, value in values.items():
        state.set_widget(_key(uid, field), value)


def _forget(rows: tuple[int, ...]) -> None:
    for uid in rows:
        state.forget_widgets(_key(uid, f) for f in _FIELDS)


def _add_rule() -> None:
    uid = state.new_editor_id()
    _seed(uid, _NEW_RULE)
    state.set_rule_editor((*state.get_rule_editor(), uid))


def _remove_rule(uid: int) -> None:
    _forget((uid,))
    state.set_rule_editor(tuple(r for r in state.get_rule_editor() if r != uid))


def _move_rule(uid: int, step: int) -> None:
    """Move rule ``uid`` one place up (``step`` -1) or down (+1): the first match decides."""
    rows = list(state.get_rule_editor())
    at = rows.index(uid)
    to = at + step
    if 0 <= to < len(rows):
        rows[at], rows[to] = rows[to], rows[at]
        state.set_rule_editor(tuple(rows))


def _subject_changed(uid: int) -> None:
    """A new subject: its action, measure and scope become ones it accepts."""
    subject = state.widget_value(_key(uid, "subject"))
    if state.get_widget(_key(uid, "action")) not in _actions(subject):
        state.set_widget(_key(uid, "action"), SKIP)
    if state.get_widget(_key(uid, "measure")) not in _measures(subject):
        state.set_widget(_key(uid, "measure"), _ALWAYS)
    if state.get_widget(_key(uid, "scope")) not in _scopes(subject):
        state.set_widget(_key(uid, "scope"), ALL)


def _measure_changed(uid: int) -> None:
    """A new measure: the operator becomes one it accepts."""
    measure = state.widget_value(_key(uid, "measure"))
    if measure != _ALWAYS and state.get_widget(_key(uid, "op")) not in operators(measure):
        state.set_widget(_key(uid, "op"), operators(measure)[0])


def _actions(subject: str) -> tuple[str, ...]:
    return (*SUBJECTS[subject], SKIP)


def _measures(subject: str) -> tuple[str, ...]:
    """The measures a condition on ``subject`` can test; ``value`` only on values."""
    return (_ALWAYS, *(m for m in MEASURES if m != VALUE or subject in VALUE_SUBJECTS))


def _scopes(subject: str) -> tuple[str, ...]:
    """Duplicates are whole rows: they apply to all columns or none."""
    return (ALL,) if subject == "duplicates" else SCOPES


# Dialog


@st.dialog("General rules", width="large", icon=":material/rule:")
def editor(ruleset: Ruleset) -> None:
    """The limits of ``ruleset``, its rules as cards, a help table and the Apply button.

    Applying replaces the general rules and limits of the ruleset being edited; its name,
    description and column rules stay.
    """
    if state.get_widget(_APPLY):
        # Applied by the button's callback: rerun the whole page, which closes the dialog.
        st.rerun()
    st.caption(
        "Rules decide each finding you do not decide yourself: the first one that matches "
        "wins. A condition on *value* applies the action only to the values that meet it; "
        "any other measure decides the whole finding."
    )
    _help()
    rows_limit, cells_limit = st.columns(2)
    rows_limit.number_input(
        "Rows the rules may drop (%)", min_value=0.0, max_value=100.0, step=1.0,
        key=_LIMIT_ROWS, help="All rules and defaults together. Your decisions are not limited.",
    )  # fmt: skip
    cells_limit.number_input(
        "Cells the rules may change (%)", min_value=0.0, max_value=100.0, step=1.0,
        key=_LIMIT_CELLS, help="All rules and defaults together. Your decisions are not limited.",
    )  # fmt: skip
    rows = state.get_rule_editor()
    for number, uid in enumerate(rows, 1):
        _card(number, uid, last=number == len(rows))
    st.button("Add rule", icon=":material/add:", on_click=_add_rule, key="clean_rule_add")
    parsed, problems = _validate(ruleset)
    if problems:
        st.error(problems, icon=":material/error:")
    st.button(
        "Apply rules", icon=":material/check:", type="primary", disabled=parsed is None,
        key=_APPLY, on_click=_apply, args=(ruleset,),
    )  # fmt: skip


def _apply(ruleset: Ruleset) -> None:
    """Make the rules of the editor those in use, when they are valid (a callback: it reads
    the values of the widgets from the state)."""
    parsed, _ = _validate(ruleset)
    if parsed is not None:
        state.set_clean_draft(parsed)


def _validate(ruleset: Ruleset) -> tuple[Ruleset | None, str]:
    """``ruleset`` with the rules and limits of the editor, or None and every problem as
    Markdown. Reads the widgets from the state, so it works before or after they are drawn."""
    typed: list[str] = []
    raw = [_rule_data(number, uid, typed) for number, uid in enumerate(state.get_rule_editor(), 1)]
    data = {
        "format": FORMAT,
        "version": VERSION,
        "name": ruleset.name,
        "limits": {
            "max_rows_dropped": (state.get_widget(_LIMIT_ROWS) or 0) / 100,
            "max_cells_changed": (state.get_widget(_LIMIT_CELLS) or 0) / 100,
        },
        "rules": raw,
    }
    try:
        rules = ruleset_of(data)
    except RulesetError as error:
        # The first line names the source; the others are "- problem".
        typed += [line.removeprefix("- ") for line in str(error).splitlines()[1:]]
    if typed:
        return None, "\n".join(f"- {text.md(line)}" for line in typed)
    return replace(ruleset, rules=rules.rules, limits=rules.limits), ""


def _rule_data(number: int, uid: int, problems: list[str]) -> dict[str, Any]:
    """The JSON form of rule ``uid`` (``rule_dict``) from the values of its widgets. A value
    that cannot be read is added to ``problems`` and left empty."""
    measure = state.get_widget(_key(uid, "measure")) or _ALWAYS
    when = None
    if measure != _ALWAYS:
        op = state.get_widget(_key(uid, "op"))
        if measure in FLAG_METRICS:
            value: Any = bool(state.get_widget(_key(uid, "flag")))
        else:
            try:
                value = condition_value(measure, op, state.get_widget(_key(uid, "value")) or "")
            except RulesetError as error:
                problems.append(f"Rule {number}: {error}")
                value = None
        when = {"measure": measure, "op": op, "value": value}
    return {
        "subject": state.get_widget(_key(uid, "subject")),
        "when": when,
        "action": state.get_widget(_key(uid, "action")),
        "scope": state.get_widget(_key(uid, "scope")),
        "why": state.get_widget(_key(uid, "why")) or "",
    }


def _card(number: int, uid: int, *, last: bool) -> None:
    """One rule as a bordered card that reads as its sentence."""
    subject = state.get_widget(_key(uid, "subject"))
    measure = state.get_widget(_key(uid, "measure")) or _ALWAYS
    with st.container(border=True, key=f"clean_rule_card_{uid}"):
        head, up, down, remove = st.columns([20, 1, 1, 1], vertical_alignment="center")
        head.markdown(f"**Rule {number}**")
        up.button(
            "", icon=":material/arrow_upward:", type="tertiary", help="Move up",
            key=f"clean_rule_up_{uid}", on_click=_move_rule, args=(uid, -1), disabled=number == 1,
        )  # fmt: skip
        down.button(
            "", icon=":material/arrow_downward:", type="tertiary", help="Move down",
            key=f"clean_rule_down_{uid}", on_click=_move_rule, args=(uid, 1), disabled=last,
        )  # fmt: skip
        remove.button(
            "", icon=":material/delete:", type="tertiary", help="Remove this rule",
            key=f"clean_rule_remove_{uid}", on_click=_remove_rule, args=(uid,),
        )  # fmt: skip
        words = st.columns([2, 3, 1, 3, 2, 3], vertical_alignment="center")
        words[0].markdown("Apply rule to")
        words[1].selectbox(
            "Subject", list(SUBJECTS), key=_key(uid, "subject"), label_visibility="collapsed",
            on_change=_subject_changed, args=(uid,),
        )  # fmt: skip
        words[2].markdown("whose")
        words[3].selectbox(
            "Measure", _measures(subject), key=_key(uid, "measure"),
            format_func=lambda m: "(always)" if m == _ALWAYS else m,
            label_visibility="collapsed", on_change=_measure_changed, args=(uid,),
        )  # fmt: skip
        if measure != _ALWAYS:
            words[4].selectbox(
                "Operator", operators(measure), key=_key(uid, "op"), label_visibility="collapsed"
            )
            if measure in FLAG_METRICS:
                words[5].selectbox(
                    "Value", (True, False), key=_key(uid, "flag"),
                    format_func=lambda v: "true" if v else "false", label_visibility="collapsed",
                )  # fmt: skip
            else:
                words[5].text_input(
                    "Value", key=_key(uid, "value"), label_visibility="collapsed",
                    placeholder="low, high" if state.get_widget(_key(uid, "op")) == "between"
                    else "a, b, c" if state.get_widget(_key(uid, "op")) in ("in", "not_in")
                    else "Value",
                )  # fmt: skip
        words = st.columns([2, 3, 1, 3, 5], vertical_alignment="center")
        words[0].markdown("do")
        words[1].selectbox(
            "Action", _actions(subject), key=_key(uid, "action"), label_visibility="collapsed",
            format_func=lambda a: "skip (leave as it is)" if a == SKIP else a,
        )  # fmt: skip
        words[2].markdown("in")
        words[3].selectbox(
            "Scope", _scopes(subject), key=_key(uid, "scope"), label_visibility="collapsed",
            format_func=lambda s: "all columns" if s == ALL else f"{s} columns",
        )  # fmt: skip
        words[4].text_input(
            "Why",
            key=_key(uid, "why"),
            placeholder="Why (for the report)",
            label_visibility="collapsed",
        )


def _help() -> None:
    """What each subject can do, and what each measure measures."""
    with st.expander("Subjects, actions and measures", icon=":material/help:"):
        subjects, measures = st.columns(2)
        subjects.dataframe(
            pd.DataFrame(
                {"subject": list(SUBJECTS), "actions": [", ".join(_actions(s)) for s in SUBJECTS]}
            ),
            hide_index=True,
            width="stretch",
        )
        measures.dataframe(
            pd.DataFrame({"measure": list(MEASURES), "meaning": list(MEASURES.values())}),
            hide_index=True,
            width="stretch",
        )
