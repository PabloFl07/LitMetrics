"""Integration tests of the Home page: which steps it lets the user open, through ``AppTest``.

The Home page links to every step of the flow. Steps that need a dataset are locked (link
disabled) until one is active; the top navigation is not affected and is not tested here.
"""

import pytest
from fixtures.app_scripts import TIMEOUT, errors, run_page
from streamlit.testing.v1 import AppTest


def _links(with_dataset: bool, other_in_memory: bool = False) -> dict[str, bool]:
    """Draw the Home page and return ``url_path`` -> disabled for each "Open ..." step link."""
    at = AppTest.from_function(
        run_page,
        args=("home", "home_page", with_dataset, other_in_memory),
        default_timeout=TIMEOUT,
    ).run()
    assert not at.exception, errors(at)
    return {
        link.proto.page: link.proto.disabled
        for link in at.get("page_link")
        if link.proto.label.startswith("Open ")
    }


@pytest.mark.parametrize(
    ("with_dataset", "other_in_memory", "expected"),
    [
        (
            False,
            False,
            {"load": False, "profile": True, "clean": True, "visualize": True, "compare": True},
        ),
        (
            True,
            False,
            {"load": False, "profile": False, "clean": False, "visualize": False, "compare": True},
        ),
        (
            True,
            True,
            {"load": False, "profile": False, "clean": False, "visualize": False, "compare": False},
        ),
    ],
    ids=["no-data-locks-steps", "data-unlocks-steps", "second-dataset-unlocks-compare"],
)
def test_step_links_need_a_dataset(with_dataset, other_in_memory, expected):
    """Steps can only be opened from Home once the datasets they need are in memory.

    Case: the Profiling link stays enabled with no dataset (the user lands on an empty page), or
    stays disabled after a file is loaded (the user cannot move on from Home); Compare opens
    with a single dataset, or stays locked with a second one in memory.
    Affects: ui/pages/clean/steps_tab.py (draw), ui/state/dataset.py (get_dataset), ui/cache.py
    (cached_datasets)
    How: draws Home without a dataset, with ``QUALITY_CSV`` active, and with ``CSV_A`` also in
    memory, and reads ``disabled`` of each step link.
    """
    assert _links(with_dataset, other_in_memory) == expected
