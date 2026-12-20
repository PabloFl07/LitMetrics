"""Editor of the general rules of the ruleset being edited: a dialog with one card per rule.

Each card reads as the rule's sentence: *apply rule to* [subject] *whose* [measure] [operator]
[value] *, do* [action] *in* [scope], with an optional reason. The first rule that matches a
finding decides it, so the cards can be moved up and down. What the editor produces is the
JSON form of the rules (``ruleset.rule_dict``), validated on every change by the same function
that reads files (``ruleset.with_rules``): every problem is listed at once, by rule number, and
the rules are applied only when there is none. The limits (the stop-loss) are edited above
the rules.

The rows and their widgets are ``rule_rows.RuleRows``, as in the editor of the column rules.
"""

from typing import Any

import pandas as pd
import streamlit as st

from litmetrics.core.clean.ruleset import (
    ALL,
    MEASURES,
    SCOPES,
    SUBJECTS,
    VALUE,
    VALUE_SUBJECTS,
    Rule,
    Ruleset,
    RulesetError,
    condition_value,
    operators,
    shown,
    with_rules,
)
from litmetrics.core.clean.stats import FLAG_METRICS
from litmetrics.core.clean.vocabulary import Action, Kind
from litmetrics.ui import state, text
from litmetrics.ui.pages.clean.rule_rows import RuleRows, apply_button, close_if_applied

# Limits of the ruleset, edited as percentages.
_LIMIT_ROWS = "clean_limit_rows"
_LIMIT_CELLS = "clean_limit_cells"
# The measure of a rule with no condition: it decides every finding of its subject.
_ALWAYS = ""
# A new rule: missing values in any column, left as they are.
_NEW_RULE = Rule(Kind.MISSING, Action.SKIP)
# Key of the Apply button.
_APPLY = "clean_rules_apply"
# Fields of a rule, one widget each ("flag" holds the value of a true/false measure).
_FIELDS = ("subject", "measure", "op", "value", "flag", "action", "scope", "why")


def _values(rule: Rule) -> dict[str, Any]:
    """The values of the widgets of ``rule``."""
    when = rule.when
    flag = when is not None and when.measure in FLAG_METRICS
    return {
        "subject": rule.subject,
        "measure": when.measure if when is not None else _ALWAYS,
        "op": when.op if when is not None else "<",
        "value": "" if when is None or flag else shown(when.value),
        "flag": bool(when.value) if flag else True,  # type: ignore[union-attr]
        "action": rule.action,
        "scope": rule.scope,
        "why": rule.why,
    }


# The first match decides: the order of the rows is that of the rules.
_ROWS: RuleRows[Rule] = RuleRows(
    "clean_rule", _FIELDS, _values, state.get_rule_editor, state.set_rule_editor
)


# Callbacks


def open_editor(ruleset: Ruleset) -> None:
    """Fill the editor with the rules and limits of ``ruleset`` (the callback of the button
    that opens it)."""
    _ROWS.open(ruleset.rules)
    state.set_widget(_LIMIT_ROWS, round(ruleset.limits.max_rows_dropped * 100, 2))
    state.set_widget(_LIMIT_CELLS, round(ruleset.limits.max_cells_changed * 100, 2))


def _subject_changed(uid: int) -> None:
    """A new subject: its action, measure and scope become ones it accepts."""
    subject = _ROWS.value(uid, "subject")
    if _ROWS.value(uid, "action") not in _actions(subject):
        _ROWS.put(uid, "action", Action.SKIP)
    if _ROWS.value(uid, "measure") not in _measures(subject):
        _ROWS.put(uid, "measure", _ALWAYS)
    if _ROWS.value(uid, "scope") not in _scopes(subject):
        _ROWS.put(uid, "scope", ALL)


def _measure_changed(uid: int) -> None:
    """A new measure: the operator becomes one it accepts."""
    measure = _ROWS.value(uid, "measure")
    if measure != _ALWAYS and _ROWS.value(uid, "op") not in operators(measure):
        _ROWS.put(uid, "op", operators(measure)[0])


def _actions(subject: str) -> tuple[str, ...]:
    return (*SUBJECTS[subject], Action.SKIP)


def _measures(subject: str) -> tuple[str, ...]:
    """The measures a condition on ``subject`` can test; ``value`` only on values."""
    return (_ALWAYS, *(m for m in MEASURES if m != VALUE or subject in VALUE_SUBJECTS))


def _scopes(subject: str) -> tuple[str, ...]:
    """Duplicates are whole rows: they apply to all columns or none."""
    return (ALL,) if subject == Kind.DUPLICATES else SCOPES


# Dialog


@st.dialog("General rules", width="large", icon=":material/rule:")
def editor(ruleset: Ruleset) -> None:
    """The limits of ``ruleset``, its rules as cards, a help table and the Apply button.

    Applying replaces the general rules and limits of the ruleset being edited; its name,
    description and column rules stay.
    """
    close_if_applied(_APPLY)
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
    rows = _ROWS.get()
    for number, uid in enumerate(rows, 1):
        _card(number, uid, last=number == len(rows))
    st.button("Add rule", icon=":material/add:", key="clean_rule_add",
              on_click=_ROWS.add, args=(_NEW_RULE,))  # fmt: skip
    parsed, problems = _validate(ruleset)
    if problems:
        st.error(problems, icon=":material/error:")
    apply_button(_APPLY, parsed is not None, _apply, (ruleset,))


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
    raw = [_rule_data(number, uid, typed) for number, uid in enumerate(_ROWS.get(), 1)]
    limits = {
        "max_rows_dropped": (state.get_widget(_LIMIT_ROWS) or 0) / 100,
        "max_cells_changed": (state.get_widget(_LIMIT_CELLS) or 0) / 100,
    }
    parsed = None
    try:
        parsed = with_rules(ruleset, raw, limits)
    except RulesetError as error:
        typed += error.problems
    if typed:
        return None, "\n".join(f"- {text.md(line)}" for line in typed)
    return parsed, ""


def _rule_data(number: int, uid: int, problems: list[str]) -> dict[str, Any]:
    """The JSON form of rule ``uid`` (``rule_dict``) from the values of its widgets. A value
    that cannot be read is added to ``problems`` and left empty."""
    measure = _ROWS.value(uid, "measure") or _ALWAYS
    when = None
    if measure != _ALWAYS:
        op = _ROWS.value(uid, "op")
        if measure in FLAG_METRICS:
            value: Any = bool(_ROWS.value(uid, "flag"))
        else:
            try:
                value = condition_value(measure, op, _ROWS.value(uid, "value") or "")
            except RulesetError as error:
                problems.append(f"Rule {number}: {error}")
                value = None
        when = {"measure": measure, "op": op, "value": value}
    return {
        "subject": _ROWS.value(uid, "subject"),
        "when": when,
        "action": _ROWS.value(uid, "action"),
        "scope": _ROWS.value(uid, "scope"),
        "why": _ROWS.value(uid, "why") or "",
    }


def _card(number: int, uid: int, *, last: bool) -> None:
    """One rule as a bordered card that reads as its sentence."""
    subject = _ROWS.value(uid, "subject")
    measure = _ROWS.value(uid, "measure") or _ALWAYS
    with st.container(border=True, key=f"clean_rule_card_{uid}"):
        head, up, down, remove = st.columns([20, 1, 1, 1], vertical_alignment="center")
        head.markdown(f"**Rule {number}**")
        up.button(
            "", icon=":material/arrow_upward:", type="tertiary", help="Move up",
            key=f"clean_rule_up_{uid}", on_click=_ROWS.move, args=(uid, -1), disabled=number == 1,
        )  # fmt: skip
        down.button(
            "", icon=":material/arrow_downward:", type="tertiary", help="Move down",
            key=f"clean_rule_down_{uid}", on_click=_ROWS.move, args=(uid, 1), disabled=last,
        )  # fmt: skip
        remove.button(
            "", icon=":material/delete:", type="tertiary", help="Remove this rule",
            key=f"clean_rule_remove_{uid}", on_click=_ROWS.remove, args=(uid,),
        )  # fmt: skip
        words = st.columns([2, 3, 1, 3, 2, 3], vertical_alignment="center")
        words[0].markdown("Apply rule to")
        words[1].selectbox(
            "Subject", list(SUBJECTS), key=_ROWS.key(uid, "subject"), label_visibility="collapsed",
            on_change=_subject_changed, args=(uid,),
        )  # fmt: skip
        words[2].markdown("whose")
        words[3].selectbox(
            "Measure", _measures(subject), key=_ROWS.key(uid, "measure"),
            format_func=lambda m: "(always)" if m == _ALWAYS else m,
            label_visibility="collapsed", on_change=_measure_changed, args=(uid,),
        )  # fmt: skip
        if measure != _ALWAYS:
            words[4].selectbox(
                "Operator",
                operators(measure),
                key=_ROWS.key(uid, "op"),
                label_visibility="collapsed",
            )  # fmt: skip
            if measure in FLAG_METRICS:
                words[5].selectbox(
                    "Value", (True, False), key=_ROWS.key(uid, "flag"),
                    format_func=lambda v: "true" if v else "false", label_visibility="collapsed",
                )  # fmt: skip
            else:
                words[5].text_input(
                    "Value", key=_ROWS.key(uid, "value"), label_visibility="collapsed",
                    placeholder="low, high" if _ROWS.value(uid, "op") == "between"
                    else "a, b, c" if _ROWS.value(uid, "op") in ("in", "not_in")
                    else "Value",
                )  # fmt: skip
        words = st.columns([2, 3, 1, 3, 5], vertical_alignment="center")
        words[0].markdown("do")
        words[1].selectbox(
            "Action", _actions(subject), key=_ROWS.key(uid, "action"), label_visibility="collapsed",
            format_func=lambda a: "skip (leave as it is)" if a == Action.SKIP else a,
        )  # fmt: skip
        words[2].markdown("in")
        words[3].selectbox(
            "Scope", _scopes(subject), key=_ROWS.key(uid, "scope"), label_visibility="collapsed",
            format_func=lambda s: "all columns" if s == ALL else f"{s} columns",
        )  # fmt: skip
        words[4].text_input(
            "Why",
            key=_ROWS.key(uid, "why"),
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
