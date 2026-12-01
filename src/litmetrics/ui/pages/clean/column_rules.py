"""Column rules of the Cleaning page: what the user knows about this dataset (an age between 0
and 120, a leaving date after the sign-up date), as ``Check``s (``core/clean/domain.py``).

The side panel shows them one card each, as the general rules, with the rules of the ruleset
this dataset cannot check (left out when the ruleset was chosen, each with its reason). The
editor is a dialog with one row of controls per rule, like the conditions of the general rules:
column, operator, whether it compares with a value or with another column, and that value or
column. Every row
is checked against the dataset on each change; the rules are applied only when none is wrong.

The rows live in ``state.get_domain_editor`` as ids; each id names the widgets of one rule,
seeded from the rules in use when the dialog opens (``open_editor``, a callback) and when a
row is added. Widgets are never given a value when drawn: they read it from their key.
"""

from collections.abc import Iterable, Sequence

import pandas as pd
import streamlit as st

from litmetrics.core.clean import domain, phrasing
from litmetrics.core.clean.engine import Step, split_variants, steps_by_check
from litmetrics.core.clean.ops import CHECK_OPS, COMPARISONS, Check
from litmetrics.ui import state, text
from litmetrics.ui.pages.clean import ruleset_panel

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


def _key(rid: int, field: str) -> str:
    # WIDGET_PREFIX: the options are the dataset's columns, so the widgets go with it.
    return state.widget_key(f"clean_check_{rid}_{field}")


def draw(rules_df: pd.DataFrame, steps: tuple[Step, ...]) -> None:
    """The column rules in use, one card each like the general rules, under a header with
    their count and the button that edits them, then the rules left out.

    ``rules_df`` is the dataset as the rules see it (``Cleaner.rules_frame``): after the
    Types stage, so a yes/no column is true/false and numbers written as text are numbers.
    ``steps`` are those of the run: which rules some value breaks."""
    checks = state.get_clean_domain()
    with st.container(horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):  # fmt: skip
        st.markdown(f"**Column rules** :gray[{len(checks)}]", width="content")
        if st.button(
            "Edit", icon=":material/edit:", type="tertiary", key="clean_column_rules_edit",
            on_click=open_editor,
        ):  # fmt: skip
            _editor(rules_df, steps)
    if not checks:
        ruleset_panel.empty_state(
            "clean_column_rules_empty",
            "None yet: add what you know about this data.",
        )
    off = state.get_clean_checks_off()
    # A rule that could not be checked has a step, but matched nothing.
    matched = {
        check.text
        for check, step in steps_by_check(checks, steps)
        if step is not None and not step.finding.unchecked
    }
    for i, check in enumerate(checks):
        ruleset_panel.rule_card(
            "column", i, phrasing.check_sentence(check), on=check.text not in off,
            matched=check.text in matched,
        )  # fmt: skip
    if left_out := state.get_clean_left_out():
        with st.expander(f"{len(left_out)} of the ruleset left out", icon=":material/warning:"):
            st.markdown("\n".join(f"- {text.md(note)}" for note in left_out))


def variants_warning(checks: Iterable[Check], steps: tuple[Step, ...]) -> None:
    """Warn about the rules of ``checks`` whose result depends on spelling variants not
    resolved in ``steps``, with the spellings each one tells apart. Nothing when there is none."""
    lines = []
    for check in checks:
        if spellings := split_variants(check, steps):
            shown = ", ".join(f"'{text.md(s)}'" for s in spellings[:_VARIANTS_SHOWN])
            more = len(spellings) - _VARIANTS_SHOWN
            sentence = ruleset_panel.sentence_md(phrasing.check_sentence(check))
            lines.append(f"- {sentence}: {shown}{f' and {more:,} more' if more > 0 else ''}")
    if lines:
        st.warning(
            "**Spelling variants can affect these rules.** They ignore the case, but not "
            "accents or punctuation, so they treat these spellings as different values. "
            "Resolve the variants in Steps before applying the rules.\n\n" + "\n".join(lines),
            icon=":material/warning:",
        )


# Callbacks: they seed and drop the widgets of the rows


def open_editor() -> None:
    """Fill the editor with the column rules in use (the callback of the button that opens
    it)."""
    _forget(state.get_domain_editor())
    rows = []
    for check in state.get_clean_domain():
        rid = state.new_editor_id()
        _seed(rid, check)
        rows.append(rid)
    state.set_domain_editor(tuple(rows))


def _seed(rid: int, check: Check) -> None:
    fields = domain.check_fields(check)
    state.set_widget(_key(rid, "column"), check.column)
    state.set_widget(_key(rid, "op"), check.op)
    state.set_widget(_key(rid, "target"), _COLUMN if check.other is not None else _VALUE)
    state.set_widget(_key(rid, "value"), "" if check.other is not None else fields["value"])
    if check.other is not None:
        state.set_widget(_key(rid, "other"), check.other)


def _forget(rows: Sequence[int]) -> None:
    for rid in rows:
        state.forget_widgets(_key(rid, f) for f in _FIELDS)


def _add(first_column: str) -> None:
    rid = state.new_editor_id()
    _seed(rid, Check(first_column, _NEW_OP, ""))
    state.set_domain_editor((*state.get_domain_editor(), rid))


def _remove(rid: int) -> None:
    _forget((rid,))
    state.set_domain_editor(tuple(r for r in state.get_domain_editor() if r != rid))


def _target_changed(rid: int) -> None:
    """Compared with a column now: the operator becomes one that can compare two columns."""
    target = state.widget_value(_key(rid, "target"))
    if state.get_widget(_key(rid, "op")) not in _operators(target):
        state.set_widget(_key(rid, "op"), _NEW_OP)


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
    for number, rid in enumerate(state.get_domain_editor(), start=1):
        by_column = state.get_widget(_key(rid, "target")) == _COLUMN
        try:
            checks.append(
                domain.check_from_text(
                    state.get_widget(_key(rid, "column")) or "",
                    state.get_widget(_key(rid, "op")) or "",
                    None if by_column else state.get_widget(_key(rid, "value")),
                    state.get_widget(_key(rid, "other")) if by_column else None,
                    df,
                )
            )
        except domain.DomainError as error:
            errors.append(f"Rule {number}: {error}")
    return checks, errors


# Dialog


@st.dialog("Column rules", width="large", icon=":material/gavel:")
def _editor(rules_df: pd.DataFrame, steps: tuple[Step, ...]) -> None:
    """One row per rule, an Add button, what is wrong or may be, and the Apply button."""
    if state.get_widget(_APPLY):
        # Applied by the button's callback: rerun the whole page, which closes the dialog.
        st.rerun()
    st.caption(
        "Filter the values of a specific column: compare them with a value or with another "
        "column. Values that break a rule are made missing, unless you choose another action "
        "in Steps. Rules are checked after the Text and Types steps. Text is compared "
        "ignoring the case, except in *pattern*."
    )
    names = [str(n) for n in rules_df.columns]
    for rid in state.get_domain_editor():
        _row(rid, names)
    st.button(
        "Add rule", icon=":material/add:", key="clean_check_add", on_click=_add,
        args=(names[0],), disabled=not names,
    )  # fmt: skip
    checks, errors = _validate(rules_df)
    variants_warning(checks, steps)
    if errors:
        st.error("\n".join(f"- {text.md(e)}" for e in errors), icon=":material/error:")
    st.button(
        "Apply rules", icon=":material/check:", type="primary", disabled=bool(errors),
        key=_APPLY, on_click=_apply, args=(rules_df,),
    )  # fmt: skip


def _row(rid: int, names: list[str]) -> None:
    """One rule as a row of controls: column, operator, value or column, and its field."""
    column_col, op_col, target_col, field_col, remove = st.columns(
        [4, 2, 2, 4, 1], vertical_alignment="bottom"
    )
    column = column_col.selectbox(
        "Column", names, key=_key(rid, "column"), label_visibility="collapsed"
    )
    target = target_col.selectbox(
        "Compare with", _TARGETS, key=_key(rid, "target"), on_change=_target_changed,
        args=(rid,), label_visibility="collapsed",
    )  # fmt: skip
    op_col.selectbox(
        "Operator", _operators(target), key=_key(rid, "op"), label_visibility="collapsed"
    )
    if target == _COLUMN:
        field_col.selectbox(
            "Other column", [n for n in names if n != column], key=_key(rid, "other"),
            label_visibility="collapsed",
        )  # fmt: skip
    else:
        field_col.text_input(
            "Value", key=_key(rid, "value"), placeholder="0, 120 · a, b · 2024-12-31",
            label_visibility="collapsed",
        )  # fmt: skip
    remove.button(
        "", icon=":material/close:", type="tertiary", help="Remove this rule",
        key=f"clean_check_remove_{rid}", on_click=_remove, args=(rid,),
    )  # fmt: skip
