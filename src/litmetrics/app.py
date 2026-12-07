"""Streamlit entry point: page setup, session state and top navigation."""

import streamlit as st

from litmetrics.config import PageConfig
from litmetrics.ui import reading, sidebar, state, style
from litmetrics.ui.pages.clean import clean_page
from litmetrics.ui.pages.compare import compare_page
from litmetrics.ui.pages.home import home_page
from litmetrics.ui.pages.load import load_page
from litmetrics.ui.pages.profile import profile_page
from litmetrics.ui.pages.visualize import visualize_page


def build_pages() -> tuple[st.Page, ...]:
    """Pages shown in the top navigation, in order. ``url_path`` is the URL of each page."""
    return (
        st.Page(home_page, title="Home", icon=":material/home:", default=True, url_path="home"),
        st.Page(load_page, title="Load", icon=":material/upload_file:", url_path="load"),
        # Titles changed (Profile -> Profiling, Clean -> Cleaning); URLs kept for saved links.
        st.Page(profile_page, title="Profiling", icon=":material/query_stats:", url_path="profile"),
        st.Page(
            clean_page, title="Cleaning", icon=":material/cleaning_services:", url_path="clean"
        ),
        st.Page(
            visualize_page,
            title="Visualization",
            icon=":material/bar_chart:",
            url_path="visualize",
        ),
        st.Page(
            compare_page, title="Compare", icon=":material/compare_arrows:", url_path="compare"
        ),
    )


def main() -> None:
    """Run on every rerun: set up the page, make sure the state exists and draw the page."""
    st.set_page_config(
        page_title=PageConfig.page_title, page_icon=PageConfig.page_icon, layout=PageConfig.layout
    )
    style.apply()
    state.init_state()

    nav = st.navigation(pages=build_pages(), position="top")

    # Before the page: a table picked in the sidebar is the active dataset of this rerun.
    reading.read_chosen_part()
    nav.run()
    # After the page: a file read there is already listed in the sidebar in this same rerun.
    sidebar.draw()


if __name__ == "__main__":
    main()
