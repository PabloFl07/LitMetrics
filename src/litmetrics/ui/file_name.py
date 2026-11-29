"""The "File name" field of a download, shared by every export (the sidebar's Export dialog,
which the Cleaning page also opens for the clean dataset).

The user types the name without extension; the extension of the chosen format is always added
and characters some systems refuse become ``_`` (``export.typed_file_name``). The field starts
with the name the app proposes each time it is drawn again after being hidden (a dialog that
was closed), so a name typed for one dataset is not offered for the next.
"""

import streamlit as st

from litmetrics.core.io import export
from litmetrics.ui import text


def file_name_input(default: str, format_name: str, *, key: str) -> str:
    """Draw the field and return the file name to download, with its extension.

    Args:
        default: The name proposed, without extension (``export.export_stem``).
        format_name: Export format whose extension the name gets.
        key: Widget key, unique on the page.
    """
    typed = st.text_input(
        "File name",
        value=default,
        key=key,
        help="Without extension: the one of the format is added. Characters some systems "
        "refuse in file names become _.",
    )
    file_name = export.typed_file_name(typed, format_name, default)
    # In a code span nothing is Markdown, unless the name itself has a backtick.
    shown = f"`{file_name}`" if "`" not in file_name else text.md(file_name)
    st.caption(f"Downloads as {shown}")
    return file_name
