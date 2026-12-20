"""Dialogs of a finding in the tab Steps of the Cleaning page: the earlier steps that changed it
and the spelling variants it would unify. Also how a finding is named and counted in Markdown.
"""

from collections.abc import Callable

import pandas as pd
import streamlit as st

from litmetrics.core.clean.engine import CleanRun
from litmetrics.core.clean.findings import Finding
from litmetrics.core.clean.ops import DropColumns
from litmetrics.core.clean.steps import Outcome, Step
from litmetrics.core.clean.vocabulary import Kind
from litmetrics.ui import phrasing, state, text


def title_md(finding: Finding) -> str:
    """Markdown of the title of ``finding``, with its column as a chip, as the column rules
    draw it: "Extra spaces in 'city'" -> "Extra spaces in :gray-badge[city]". The title
    quotes it ("'city'") so the reports read well; a title that does not is drawn as is."""
    quoted = f"'{finding.column}'"
    if finding.column is None or quoted not in finding.title:
        return text.md(finding.title)
    before, after = finding.title.split(quoted, 1)
    return f"{text.md(before)}:gray-badge[{text.md(finding.column)}]{text.md(after)}"


def influences(step: Step, run: CleanRun, who: Callable[[Step], str]) -> pd.DataFrame:
    """The steps that changed the result of ``step``'s finding, one row each: what they did,
    who decided them (``who`` names them), and the result before and after."""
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
            who(earlier),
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
    amount = text.amount(outcome.affected, unit)
    return f"{amount}: {outcome.label or 'Leave as it is'}" if with_action else amount


def loaded(step: Step, run: CleanRun) -> str:
    """For a missing values finding, how many there were in the dataset as loaded, when not
    as many as now; else ""."""
    finding = step.finding
    loaded = run.before.get(finding.column) if finding.column else None
    if finding.kind != Kind.MISSING or loaded is None or loaded.missing == finding.affected:
        return ""
    return (
        f"Missing in the dataset as loaded: {loaded.missing:,} "
        f"({loaded.missing / max(loaded.rows, 1):.1%}); now {finding.affected:,}."
    )


def _effect(step: Step) -> str:
    """What an applied step did, in a few words: "made 22 values missing"."""
    finding, op = step.finding, step.op
    if op is None:
        return "nothing"
    if op.drops_rows:
        return f"dropped {text.amount(finding.affected, 'rows')}"
    if isinstance(op, DropColumns):
        return "dropped the column"
    if finding.unit == "values":
        return f"converted {text.amount(finding.affected, 'values')}"
    if op.makes_missing:
        return f"made {text.amount(finding.affected, 'values')} missing"
    return f"changed {text.amount(finding.affected, finding.unit)}"


@st.dialog("Affected by", width="large", icon=":material/link:")
def influences_dialog(finding: Finding, influences: pd.DataFrame, loaded: str) -> None:
    """The steps that changed the result of ``finding`` (``influences``), in a table."""
    st.markdown(title_md(finding))
    st.caption(
        "Applied steps that changed this result, in order. Before and After are this result "
        "just before and just after each step."
    )
    st.dataframe(influences, hide_index=True, width="stretch")
    if loaded:
        st.caption(loaded)


@st.dialog("Spelling variants", width="large")
def changes_dialog(finding: Finding) -> None:
    """The variants of ``finding``, then the other values a choice would change, in tables:
    each value, its rows and what each choice writes."""
    st.markdown(title_md(finding))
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
