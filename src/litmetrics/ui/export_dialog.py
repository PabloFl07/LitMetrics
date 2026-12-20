"""Export dialog: downloads a dataset in another format (``core/io/export.py``), under a name the
user can change (``ui/file_name.py``). The sidebar opens it for the active dataset and the
Cleaning page for the clean one.

The file is only written when the user clicks the download button: ``st.download_button`` gets a
function, not the bytes, so no rerun converts the dataset. Above the button, a warning lists what
the file will not hold as in the original (``export.export_warnings``) and, when values will be
written empty, a report lists each one with its row (``export.unparsed_report``), to preview and
download. Right above the button, for a slow format and a large dataset, how long the file takes
to write (``export.slow_export``): a warning, or an error when the browser may give up waiting.
"""

from collections.abc import Callable

import streamlit as st

from litmetrics.config import ExportConfig
from litmetrics.core import files
from litmetrics.core.io import export
from litmetrics.core.io.base import LoadedDataset
from litmetrics.ui import file_name, text


# A dialog is a fragment: changing the format reruns only the dialog, not the page behind it,
# with the same arguments.
@st.dialog("Export dataset", width="medium", icon=":material/download:")
def export_dialog(
    dataset: LoadedDataset,
    part: str | None = None,
    on_download: Callable[[], None] | None = None,
) -> None:
    """Download ``dataset`` as a file of another format, warned of what it loses.

    Args:
        dataset: What is downloaded.
        part: Added to the name of the file: the table read, or "clean".
        on_download: Called when the file is downloaded.
    """
    names = [fmt.name for fmt in export.EXPORT_FORMATS]
    # Offer another format than the one read first: same format is rarely what is wanted.
    name = st.segmented_control(
        "Format",
        names,
        default=next((n for n in names if n != dataset.format), names[0]),
        required=True,
    )
    download_name = file_name.file_name_input(
        files.source_stem(dataset.name, part), name, key="export_file_name"
    )
    warnings = export.export_warnings(dataset, download_name)
    if warnings:
        # Messages quote column and file names: escaped, so they show as written.
        st.warning("\n".join(f"- {text.md(message)}" for message in warnings))
    _problem_report(dataset, download_name)
    _slow_export(dataset, name)
    df = dataset.df
    st.download_button(
        "Download",
        # Called only on click, in another thread: no rerun converts the dataset.
        data=lambda: export.export(df, name),
        file_name=download_name,
        mime=export.export_format(name).mime,
        # Downloading changes nothing in the app: no rerun, unless the caller acts on it.
        on_click=on_download or "ignore",
        icon=":material/download:",
        type="primary",
        width="stretch",
    )


def _slow_export(dataset: LoadedDataset, name: str) -> None:
    """How long the file takes to write, when it is long; an error when it may not finish."""
    slow = export.slow_export(
        dataset, name, ExportConfig.slow_seconds, ExportConfig.download_timeout_seconds
    )
    if slow is None:
        return
    show = st.error if slow.may_fail else st.warning
    show(text.md(slow.message), icon=":material/schedule:")


def _problem_report(dataset: LoadedDataset, file_name: str) -> None:
    """Values the export writes empty, with their row: a preview and a CSV to download."""
    report = export.unparsed_report(dataset)
    if report.empty:
        return
    rows = export.affected_rows(report)
    label = f"Problem report: {rows:,} {'row' if rows == 1 else 'rows'} affected"
    with st.expander(label, icon=":material/report:"):
        preview = ExportConfig.report_preview_rows
        shown = "" if len(report) <= preview else f" The first {preview:,} are shown."
        st.caption(
            f"{len(report):,} values could not be read and will be empty in the file."
            f" Row 1 is the first row of data, below the header.{shown}"
        )
        # Capped: the report can have as many lines as bad values (R-E3).
        st.dataframe(
            report.head(preview),
            hide_index=True,
            width="stretch",
            column_config={
                "row": st.column_config.NumberColumn("Row", format="%d"),
                "column": "Column",
                "value": st.column_config.TextColumn("Value in the file"),
                "expected": "Expected",
            },
        )
        st.download_button(
            "Download report",
            data=lambda: export.write_report(report),
            file_name=export.report_file_name(file_name),
            mime="text/csv",
            on_click="ignore",
            icon=":material/table_view:",
            width="stretch",
        )
