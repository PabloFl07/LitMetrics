"""The ruleset in the side panel of the Cleaning page: the ruleset box and the general rules.

First the ruleset box, an expander whose header names the ruleset in use, with an "Edited" badge
at its end while the rules in use differ from it. Inside, every ruleset, the one in use first, one
row each as the datasets in memory of the Load page (``ui/lists.py``): the saved ones, "No
ruleset", the built-in ones ("litmetrics-1"...) and the uploaded ones. Use chooses one; Delete
removes a saved file after asking; Remove forgets an uploaded one. Below them: "Use its column
rules" (``ruleset_source``), and Load, Download and Save (``ruleset_files``).

Then the general rules in use, one card each, with the button that edits them
(``rules_editor``). The dot of a card (``rule_cards.rule_card``) is green while its rule is
active, yellow when it is but matches nothing, and gray when it is turned off in Steps; a rule
turned off is still part of the ruleset, so it is saved and downloaded with the others.
"""

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from litmetrics.core.clean.ruleset import EMPTY, Ruleset, RulesetError
from litmetrics.core.clean.steps import Step, steps_by_rule
from litmetrics.ui import lists, phrasing, state, style, text
from litmetrics.ui.pages.clean import rule_cards, rules_editor, ruleset_files, ruleset_source

# The ruleset box of the side panel (an expander): its key.
_BOX = "clean_ruleset_box"
# How each kind of message is shown.
_SHOW = {"error": st.error, "warning": st.warning, "info": st.info, "success": st.success}


def draw(
    draft: Ruleset, error: str | None, dataset_df: pd.DataFrame, steps: tuple[Step, ...]
) -> None:
    """The ruleset box and the general rules of ``draft`` with their Edit button.
    ``dataset_df`` is the dataset as the column rules see it: which of them it can check.
    ``steps`` are those of the run: which rules matched something."""
    for level, message in state.pop_clean_messages():
        _SHOW[level](text.md(message))
    chosen = state.get_clean_chosen()
    edited = not error and ruleset_source.edited(draft, chosen, dataset_df)
    if _box(draft, chosen, edited):  # out of the box: its rerun draws the dialog
        ruleset_files.save_dialog(draft)
    if error:
        st.error(f"This ruleset cannot be used:\n\n```\n{error}\n```", icon=":material/error:")
    _rules(draft, steps)


def _box(draft: Ruleset, chosen: str, edited: bool) -> bool:
    """The ruleset box: its header names the ruleset in use, "Edited" at its end when the
    rules differ from it; inside, every ruleset (the one in use first) and what can be done
    with them. Returns whether the Save dialog is to be opened."""
    rows = _rows(chosen)
    title = next((row.title for row in rows if row.id == chosen), draft.name)
    badge = " :orange-badge[:material/edit: Edited]" if edited else ""
    # A new header (another ruleset, "Edited") is a new expander for Streamlit, closed by
    # default: it opens as the user left it (``_box_toggled``).
    with style.box("ruleset"), st.expander(
        f"**{text.md(title)}**{badge}", state.clean_box_open(), icon=":material/rule:",
        key=_BOX, on_change=_box_toggled,
    ):  # fmt: skip
        for i, row in enumerate(rows):
            _row(i, row, row.id == chosen)
        state.kept_widget(
            st.checkbox, "Use its column rules", key=ruleset_source.IMPORT_COLUMNS, default=True,
            help="Whether choosing or loading a ruleset also loads its column rules (those "
            "this dataset can check). Off, the column rules in use stay as they are; turning "
            "it off now takes out those the chosen ruleset brought.",
        )  # fmt: skip
        ruleset_files.uploader()
        ruleset_files.download(draft)
        return ruleset_files.save_button(chosen, edited)


def _box_toggled() -> None:
    """Remember whether the user opened or closed the ruleset box (its ``on_change``)."""
    state.set_clean_box_open(bool(state.widget_value(_BOX)))


def _rules(draft: Ruleset, steps: tuple[Step, ...]) -> None:
    """The general rules in use, one card each in the order they are tried, under a header
    with their count and the button that edits them."""
    if rule_cards.header("General rules", len(draft.rules), "clean_rules_edit",
                         rules_editor.open_editor, (draft,)):  # fmt: skip
        rules_editor.editor(draft)
    if not draft.rules:
        rule_cards.empty_state("general", "None yet: every finding takes its default.")
    off = state.get_clean_rules_off()
    for i, (rule, decided) in enumerate(steps_by_rule(draft, steps)):
        # The sentence, with the rule as written in the editor in its tooltip.
        rule_cards.rule_card(
            "general", i, phrasing.rule_sentence(rule), on=rule.text not in off,
            matched=bool(decided), help=text.code(rule.text),
        )  # fmt: skip


# The rulesets of the box


@dataclass(frozen=True)
class _Row:
    """A ruleset of the box: its id (what it can be done with: its kind), its name and a
    short description."""

    id: str
    title: str
    caption: str


def _rows(chosen: str) -> list[_Row]:
    """Every ruleset that can be chosen, the one in use (``chosen``) first."""
    rows = []
    for selector_id in ruleset_source.choices():
        kind, _, name = selector_id.partition(":")
        if kind == "file":
            rows.append(_described(selector_id, name, "saved"))
        elif kind == "session":
            rows.append(_described(selector_id, name, "uploaded"))
        elif kind == "builtin":
            rows.append(_described(selector_id, name, "built in"))
        else:
            rows.append(_Row(selector_id, EMPTY, "Every finding takes its default"))
    return sorted(rows, key=lambda row: row.id != chosen)  # stable: the rest keep their order


def _described(selector_id: str, name: str, where: str) -> _Row:
    """Row of a ruleset read from its file: its name and how many rules it has, short for
    the narrow panel. One that cannot be read says so (it can still be deleted; choosing it
    shows why)."""
    try:
        ruleset = ruleset_source.read(selector_id)
    except RulesetError:
        return _Row(selector_id, name, f"Cannot be read · {where}")
    general, column = len(ruleset.rules), len(ruleset.column_rules)
    rules = "rule" if column == 1 else "rules"
    return _Row(selector_id, ruleset.name, f"{general} general · {column} column {rules} · {where}")


def _row(i: int, row: _Row, active: bool) -> None:
    """One ruleset of the box, as the datasets in memory of the Load page (``ui/lists.py``):
    Use, and Delete for a saved one or Remove for an uploaded one. Button keys carry the
    ruleset's id, so they follow it when the one in use moves to the top."""
    kind, _, stem = row.id.partition(":")
    with lists.item_row(f"clean_ruleset_row_{i}", row.title, row.caption, active):
        st.button(
            "Use", icon=":material/check:", key=f"clean_use_{row.id}", disabled=active,
            on_click=state.set_clean_chosen, args=(row.id,),
        )  # fmt: skip
        if kind == "file":
            # Opened from the script, not from ``on_click``: a dialog needs the rerun.
            if st.button("Delete", icon=":material/delete:", type="tertiary",
                         key=f"clean_delete_{row.id}"):  # fmt: skip
                ruleset_files.confirm_delete(stem)
        elif kind == "session":
            st.button(
                "Remove", icon=":material/close:", type="tertiary",
                key=f"clean_remove_{row.id}", on_click=ruleset_files.remove_uploaded, args=(stem,),
                help="Forget it in this session. Its file, wherever you keep it, stays.",
            )  # fmt: skip
