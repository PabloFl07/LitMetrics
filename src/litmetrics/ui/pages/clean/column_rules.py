"""Column rules of the Cleaning page: what the user knows about this dataset (an age between 0
and 120, a leaving date after the sign-up date), as ``Check``s (``core/clean/domain.py``).

The side panel shows them one card each, as the general rules, with the rules of the ruleset
this dataset cannot check (left out when the ruleset was chosen, each with its reason). They are
edited in ``column_rules_editor``.
"""

import pandas as pd
import streamlit as st

from litmetrics.core.clean.steps import Step, steps_by_check
from litmetrics.ui import phrasing, state, text
from litmetrics.ui.pages.clean import column_rules_editor, rule_cards


def draw(rules_df: pd.DataFrame, steps: tuple[Step, ...]) -> None:
    """The column rules in use, one card each like the general rules, under a header with
    their count and the button that edits them, then the rules left out.

    ``rules_df`` is the dataset as the rules see it (``Cleaner.rules_frame``): after the
    Types stage, so a yes/no column is true/false and numbers written as text are numbers.
    ``steps`` are those of the run: which rules some value breaks."""
    checks = state.get_clean_domain()
    if rule_cards.header(
        "Column rules", len(checks), "clean_column_rules_edit", column_rules_editor.open_editor
    ):
        column_rules_editor.editor(rules_df, steps)
    if not checks:
        rule_cards.empty_state(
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
        rule_cards.rule_card(
            "column", i, phrasing.check_sentence(check), on=check.text not in off,
            matched=check.text in matched,
        )  # fmt: skip
    if left_out := state.get_clean_left_out():
        with st.expander(f"{len(left_out)} of the ruleset left out", icon=":material/warning:"):
            st.markdown("\n".join(f"- {text.md(note)}" for note in left_out))
