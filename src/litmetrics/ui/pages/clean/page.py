"""Cleaning page: the entry point and the side panel.

Layout: the main column (2/3) holds the tabs Steps
(``steps_tab``) and Report (``report_tab``); the side panel (1/3, ``.st-key-clean_side``,
kept in view while the page scrolls) holds, from the top, the numbers before and after (2 x 2
and the time), the actions on the clean dataset, the ruleset (``ruleset_panel``) and the column
rules (``column_rules``).

The actions on the clean dataset: use it now (kept in memory as another dataset, so the
original stays), export it as a file (``ui/export_dialog.py``), or forget the user's decisions.
Using or exporting it saves its report in the history (``report_tab``).
"""

from dataclasses import replace
from functools import partial

import pandas as pd
import streamlit as st

from litmetrics.core.clean.engine import Cleaner, CleanRun
from litmetrics.core.clean.history import EXPORTED, USED
from litmetrics.core.clean.ruleset import Ruleset
from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.schema import Schema, prepare_cleaned
from litmetrics.ui import cache, export_dialog, state, style
from litmetrics.ui.pages.clean import (
    column_rules,
    report_tab,
    ruleset_panel,
    ruleset_source,
    steps_tab,
)

_STEPS_TAB = ":material/checklist: Steps"
_REPORT_TAB = ":material/description: Report"
# Widths of the main column and the side panel.
_LAYOUT = (2, 1)


def clean_page() -> None:
    """Entry point registered in app.py."""
    dataset = state.get_dataset()
    dataset_id = state.get_dataset_id()
    if dataset is None or dataset_id is None:
        st.info("Load a file in the Load page to clean it.")
        report_tab.history()
        return
    if dataset.n_cols == 0:
        st.info("The dataset has no columns to clean.")
        return

    cleaner = cache.cleaner(dataset_id, dataset.df)
    with st.spinner("Cleaning…", show_time=True):
        # Column rules are validated on the dataset as they will see it: after Types.
        ruleset, error = ruleset_source.prepare(dataset_id, partial(_rules_frame, cleaner))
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
        steps, reports = st.tabs(
            [_STEPS_TAB, _REPORT_TAB],
            on_change="rerun",
            key=state.widget_key("clean_tab"),
        )
        if steps.open:
            with steps:
                steps_tab.draw(run, ruleset)
        if reports.open:
            with reports:
                report_tab.draw(run, dataset)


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
    rows_note = f"{len(run.df) - rows_before:,}" if run.rows_dropped else None
    # Short values and labels, no help icon: four metrics fit in a third of a 1280 px window.
    style.headline(
        (
            style.Headline("Rows", f"{len(run.df):,}", "table_rows", rows_note, arrow=True),
            style.Headline("Columns", run.df.shape[1], "view_column", dropped or None, arrow=True),
            style.Headline("Applied", f"{applied}/{len(run.steps)}", "checklist"),
            style.Headline("Changed", f"{run.cells_changed:,}", "edit"),
        ),
        per_row=2,
    )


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
        saved = report_tab.entry_of(run, dataset, EXPORTED)
        clean, _ = _clean_dataset(run, dataset)
        export_dialog.export_dialog(clean, "clean", partial(cache.save_report, saved))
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
    cache.save_report(report_tab.entry_of(run, dataset, USED))
    clean, schema = _clean_dataset(run, dataset)
    cache.keep_dataset(run.key, clean, schema)
    state.switch_dataset(clean, run.key, schema)
    st.toast(f"Now using {clean.name}.", icon=":material/done_all:")


def _clean_dataset(run: CleanRun, dataset: LoadedDataset) -> tuple[LoadedDataset, Schema]:
    """The result of ``run`` as a typed dataset, with its schema: the original's name with
    "(clean)", same format. The same one is used and exported."""
    applied = sum(s.applied for s in run.steps)
    return prepare_cleaned(
        LoadedDataset(
            run.df,
            f"{dataset.name} (clean)",
            dataset.format,
            {**dataset.details, "Cleaned": f"ruleset {run.ruleset}, {applied} steps applied"},
        )
    )
