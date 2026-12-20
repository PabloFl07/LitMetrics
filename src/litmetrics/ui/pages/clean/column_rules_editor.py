"""Editor of the column rules: a dialog with one row of controls per rule, like the conditions of
the general rules: column, operator, whether it compares with a value or with another column, and
that value or column. Every row is checked against the dataset on each change; the rules are
applied only when none is wrong.

The rows and their widgets are ``rule_rows.RuleRows``, as in the editor of the general rules.
"""

from collections.abc import Iterable
from typing import Any

import pandas as pd
import streamlit as st

from litmetrics.core.clean import domain
from litmetrics.core.clean.ops import CHECK_OPS, COMPARISONS, Check
from litmetrics.core.clean.steps import Step, split_variants
from litmetrics.ui import phrasing, state, text
from litmetrics.ui.pages.clean import rule_cards
from litmetrics.ui.pages.clean.rule_rows import RuleRows, apply_button, close_if_applied

# What a rule compares its column with: a typed value or another column.
_VALUE = "value"
_COLUMN = "column"
_TARGETS = (_VALUE, _COLUMN)
# Fields of a rule, one widget each.
_FIELDS = ("column", "op", "target", "value", "other")
# Spellings named in the warning about variants, for each rule.
_VARIANTS_SHOWN = 5
# Operator of a new rule.
_NEW_OP = ">="
# Key of the Apply button.
_APPLY = "clean_domain_apply"


def _values(check: Check) -> dict[str, Any]:
    """The values of the widgets of ``check``."""
    by_column = check.other is not None
    values = {
        "column": check.column,
        "op": check.op,
        "target": _COLUMN if by_column else _VALUE,
        "value": "" if by_column else domain.check_fields(check)["value"],
    }
    return {**values, "other": check.other} if by_column else values


_ROWS: RuleRows[Check] = RuleRows(
    "clean_check", _FIELDS, _values, state.get_domain_editor, state.set_domain_editor,
    per_dataset=True,
)  # fmt: skip


# Callbacks


def open_editor() -> None:
    """Fill the editor with the column rules in use (the callback of the button that opens
    it)."""
    _ROWS.open(state.get_clean_domain())


def _target_changed(rid: int) -> None:
    """Compared with a column now: the operator becomes one that can compare two columns."""
    target = _ROWS.value(rid, "target")
    if _ROWS.value(rid, "op") not in _operators(target):
        _ROWS.put(rid, "op", _NEW_OP)


def _operators(target: str) -> tuple[str, ...]:
    return COMPARISONS if target == _COLUMN else CHECK_OPS


def _apply(df: pd.DataFrame) -> None:
    """Make the rules of the editor those in use, when all are valid (a callback: it reads
    the values of the widgets from the state)."""
    checks, errors = _validate(df)
    if not errors:
        state.set_clean_domain(checks)


def _validate(df: pd.DataFrame) -> tuple[list[Check], list[str]]:
    """The rules of the editor and what is wrong in each row, as ``Rule n: problem``. Reads
    the widgets from the state, so it works before or after they are drawn."""
    checks, errors = [], []
    for number, rid in enumerate(_ROWS.get(), start=1):
        by_column = _ROWS.value(rid, "target") == _COLUMN
        try:
            checks.append(
                domain.check_from_text(
                    _ROWS.value(rid, "column") or "",
                    _ROWS.value(rid, "op") or "",
                    None if by_column else _ROWS.value(rid, "value"),
                    _ROWS.value(rid, "other") if by_column else None,
                    df,
                )
            )
        except domain.DomainError as error:
            errors.append(f"Rule {number}: {error}")
    return checks, errors


# Dialog


@st.dialog("Column rules", width="large", icon=":material/gavel:")
def editor(rules_df: pd.DataFrame, steps: tuple[Step, ...]) -> None:
    """One row per rule, an Add button, what is wrong or may be, and the Apply button."""
    close_if_applied(_APPLY)
    st.caption(
        "Filter the values of a specific column: compare them with a value or with another "
        "column. Values that break a rule are made missing, unless you choose another action "
        "in Steps. Rules are checked after the Text and Types steps. Text is compared "
        "ignoring the case, except in *pattern*."
    )
    names = [str(n) for n in rules_df.columns]
    for rid in _ROWS.get():
        _row(rid, names)
    first = names[0] if names else ""
    st.button(
        "Add rule", icon=":material/add:", key="clean_check_add", on_click=_ROWS.add,
        args=(Check(first, _NEW_OP, ""),), disabled=not names,
    )  # fmt: skip
    checks, errors = _validate(rules_df)
    variants_warning(checks, steps)
    if errors:
        st.error("\n".join(f"- {text.md(e)}" for e in errors), icon=":material/error:")
    apply_button(_APPLY, not errors, _apply, (rules_df,))


def _row(rid: int, names: list[str]) -> None:
    """One rule as a row of controls: column, operator, value or column, and its field."""
    column_col, op_col, target_col, field_col, remove = st.columns(
        [4, 2, 2, 4, 1], vertical_alignment="bottom"
    )
    column = column_col.selectbox(
        "Column", names, key=_ROWS.key(rid, "column"), label_visibility="collapsed"
    )
    target = target_col.selectbox(
        "Compare with", _TARGETS, key=_ROWS.key(rid, "target"), on_change=_target_changed,
        args=(rid,), label_visibility="collapsed",
    )  # fmt: skip
    op_col.selectbox(
        "Operator", _operators(target), key=_ROWS.key(rid, "op"), label_visibility="collapsed"
    )
    if target == _COLUMN:
        field_col.selectbox(
            "Other column", [n for n in names if n != column], key=_ROWS.key(rid, "other"),
            label_visibility="collapsed",
        )  # fmt: skip
    else:
        field_col.text_input(
            "Value", key=_ROWS.key(rid, "value"), placeholder="0, 120 · a, b · 2024-12-31",
            label_visibility="collapsed",
        )  # fmt: skip
    remove.button(
        "", icon=":material/close:", type="tertiary", help="Remove this rule",
        key=f"clean_check_remove_{rid}", on_click=_ROWS.remove, args=(rid,),
    )  # fmt: skip


def variants_warning(checks: Iterable[Check], steps: tuple[Step, ...]) -> None:
    """Warn about the rules of ``checks`` whose result depends on spelling variants not
    resolved in ``steps``, with the spellings each one tells apart. Nothing when there is none."""
    lines = []
    for check in checks:
        if spellings := split_variants(check, steps):
            shown = ", ".join(f"'{text.md(s)}'" for s in spellings[:_VARIANTS_SHOWN])
            more = len(spellings) - _VARIANTS_SHOWN
            sentence = rule_cards.sentence_md(phrasing.check_sentence(check))
            lines.append(f"- {sentence}: {shown}{f' and {more:,} more' if more > 0 else ''}")
    if lines:
        st.warning(
            "**Spelling variants can affect these rules.** They ignore the case, but not "
            "accents or punctuation, so they treat these spellings as different values. "
            "Resolve the variants in Steps before applying the rules.\n\n" + "\n".join(lines),
            icon=":material/warning:",
        )
