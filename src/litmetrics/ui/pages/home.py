"""Home page: what the app does, where the user is, and where to go next.

Sections from top to bottom:
- The active dataset: its name, size and format, with links to Profiling, Cleaning,
  Visualization and Load. With no dataset, a prompt to load one and the formats that can be
  read.
- The steps of the flow (Load -> Profiling -> Cleaning -> Visualization -> Compare), each in a
  card with what it does, whether it is ready and a link to its page.

Nothing here touches the rows: every number comes from the shape of the DataFrame and the
dataset library, so the page is instant on any dataset.
"""

from dataclasses import dataclass
from typing import Literal

import streamlit as st

from litmetrics.core.io import formats
from litmetrics.core.io.base import LoadedDataset
from litmetrics.ui import cache, state, style, text

# Badge text of a step: whether its page works yet.
type _Status = Literal["Ready", "Coming soon"]


@dataclass(frozen=True)
class _Step:
    """One step of the flow, as shown in its card.

    Attributes:
        title: Name of the step, the same as its page in the navigation.
        icon: Material icon name, the same as its page.
        summary: What the user does there, in one sentence.
        status: Badge text: "Ready" or "Coming soon".
        url_path: ``url_path`` of its page in ``app.build_pages``.
        needs_datasets: Datasets its page needs in memory, the active one included (0, 1 or
            2). With fewer, the card shows the step as locked and its link is disabled (the
            top navigation still opens the page, which says what is missing).
    """

    title: str
    icon: str
    summary: str
    status: _Status
    url_path: str
    needs_datasets: int


_STEPS = (
    _Step(
        "Load",
        "upload_file",
        "Upload a file. Its separator, encoding, header and types are detected for you.",
        "Ready",
        "load",
        needs_datasets=0,
    ),
    _Step(
        "Profiling",
        "query_stats",
        "Check quality before analysing: missing values, duplicates, outliers, correlation.",
        "Ready",
        "profile",
        needs_datasets=1,
    ),
    _Step(
        "Cleaning",
        "cleaning_services",
        "Fix what is wrong: decide each finding yourself or with rules you can save and reuse.",
        "Ready",
        "clean",
        needs_datasets=1,
    ),
    _Step(
        "Visualization",
        "bar_chart",
        "Build a chart: pick its kind, columns, rows and look, and save it as JSON.",
        "Ready",
        "visualize",
        needs_datasets=1,
    ),
    _Step(
        "Compare",
        "compare_arrows",
        "Compare the dataset with another one: which columns it keeps and how each one changed.",
        "Ready",
        "compare",
        needs_datasets=2,
    ),
)

# Badge color of each step status (Streamlit badge colors).
_STATUS_COLOR: dict[_Status, str] = {"Ready": "green", "Coming soon": "orange"}
# Badge and link help of a step locked for lack of datasets, by the datasets it needs.
_LOCKED: dict[int, tuple[str, str]] = {
    1: ("Needs a dataset", "Load a file first."),
    2: ("Needs two datasets", "Load a second file first."),
}


def home_page() -> None:
    """Entry point registered in app.py."""
    pages = _pages()
    dataset = state.get_dataset()
    if dataset is None:
        _start(pages)
    else:
        _active(dataset, pages)
    # The active dataset, and the others in memory it can be compared with.
    others = sum(e.dataset_id != state.get_dataset_id() for e in cache.cached_datasets())
    _steps(pages, datasets=0 if dataset is None else 1 + others)


def _pages() -> dict[str, st.Page]:
    """Pages of the navigation by ``url_path``, for ``st.page_link``.

    Imported here, not at module level: app.py imports this module to register it.
    """
    from litmetrics.app import build_pages

    return {page.url_path: page for page in build_pages()}


# COMPONENTS


def _start(pages: dict[str, st.Page]) -> None:
    """No dataset yet: what can be loaded and a link to the Load page."""
    with style.card("home_start"):
        st.markdown("#### :material/rocket_launch: Start with a file")
        names = ", ".join(fmt.name for fmt in formats.FORMATS)
        st.markdown(f"LitMetrics reads {names} files. Upload one in the Load page.")
        st.page_link(pages["load"], label="Load a file", icon=":material/upload_file:")


def _active(dataset: LoadedDataset, pages: dict[str, st.Page]) -> None:
    """The active dataset: name, size, format, and the next step."""
    with style.card("home_active"):
        st.markdown(f"#### :material/dataset: {text.md(dataset.name)}")
        in_memory = cache.cached_datasets()
        st.caption(
            f"Active dataset · {len(in_memory)} in memory "
            f"({text.format_bytes(cache.cached_bytes())}), switch in the sidebar"
        )
        # Keyed container: the stylesheets turn these metrics into cards.
        with st.container(key="headline"):
            rows, cols, fmt = st.columns(3)
        for where, label, value, icon in (
            (rows, "Rows", f"{dataset.n_rows:,}", "table_rows"),
            (cols, "Columns", f"{dataset.n_cols:,}", "view_column"),
            (fmt, "Format", dataset.format, "description"),
        ):
            where.metric(label, value, icon=f":material/{icon}:", border=True)
        profile, clean, chart, load = st.columns(4)
        profile.page_link(pages["profile"], label="Profile it", icon=":material/query_stats:")
        clean.page_link(pages["clean"], label="Clean it", icon=":material/cleaning_services:")
        chart.page_link(pages["visualize"], label="Chart it", icon=":material/bar_chart:")
        load.page_link(pages["load"], label="Load another file", icon=":material/upload_file:")


def _steps(pages: dict[str, st.Page], *, datasets: int) -> None:
    """The steps of the flow, one card each, in order.

    ``datasets`` is how many the steps can use: 0 without an active dataset, else 1 plus the
    others in memory. Steps that need more are locked: their link is disabled and a "Ready"
    badge says what they need ("Needs a dataset").
    """
    st.subheader("How it works", anchor=False)
    for number, (where, step) in enumerate(zip(st.columns(len(_STEPS)), _STEPS, strict=True), 1):
        with where, style.card(f"home_step_{step.url_path}"):
            st.markdown(f"#### :material/{step.icon}: {number}. {step.title}")
            locked = datasets < step.needs_datasets
            status, hint = _LOCKED.get(step.needs_datasets, ("", ""))
            if locked and step.status == "Ready":
                st.badge(status, color="gray", icon=":material/lock:")
            else:
                st.badge(step.status, color=_STATUS_COLOR[step.status])
            st.markdown(step.summary)
            st.page_link(
                pages[step.url_path],
                label=f"Open {step.title}",
                icon=":material/lock:" if locked else None,
                disabled=locked,
                help=hint if locked else None,
            )
