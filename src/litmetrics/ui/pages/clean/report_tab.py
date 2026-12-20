"""Tab Report of the Cleaning page: the report of this run and the history of saved ones.

A report is saved in the history (``cache.save_report``, ``CleanConfig.max_reports``, FIFO) when
the user uses the clean dataset or downloads it. The history is shown even without a dataset, so
the reports of earlier work can still be downloaded.
"""

from datetime import datetime
from functools import partial
from pathlib import Path

import streamlit as st

from litmetrics.config import CleanConfig
from litmetrics.core.clean import report
from litmetrics.core.clean.engine import CleanRun
from litmetrics.core.clean.history import SavedReport
from litmetrics.core.io.base import LoadedDataset
from litmetrics.ui import cache, style, text


def draw(run: CleanRun, dataset: LoadedDataset) -> None:
    """This run's report, then the history of saved reports."""
    st.subheader("This run", anchor=False)
    st.caption(
        "The report says what was found, what was done, who "
        "decided it and why, and how each column changed. It is for reviewing this result; to "
        "clean other files the same way, use a ruleset."
    )
    _downloads(report.build(run), Path(dataset.name).stem, "current")
    history()


def history() -> None:
    """Saved reports, newest first, each downloadable in any format and removable."""
    saved = cache.saved_reports()
    st.subheader(f"Saved reports ({len(saved)} of {CleanConfig.max_reports})", anchor=False)
    st.caption(
        "A report is saved when you use or export a clean dataset. The last "
        f"{CleanConfig.max_reports} are kept: a new one removes the oldest."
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


def entry_of(run: CleanRun, dataset: LoadedDataset, action: str) -> SavedReport:
    """The report of ``run`` as an entry of the history, saved now for ``action``."""
    return SavedReport(run.key, dataset.name, datetime.now(), (action,), report.build(run))
