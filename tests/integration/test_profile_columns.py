"""Integration tests of the Columns tab of Profile through AppTest: the list of columns, its
filter by type and the column shown beside it, with the real state, cache and core.

The dataset is ``samples.every_type_frame``. AppTest does not run the CSS that turns each row of
the list into one button: rows are reached by their button, whose label is what a screen reader
reads.
"""

import pytest
from fixtures.app_scripts import TIMEOUT, errors, run_profile
from streamlit.testing.v1 import AppTest


def _columns(group: str | None = None, skipped: tuple[str, ...] = ()) -> AppTest:
    """The Columns tab with the filter on ``group``, failing on any exception."""
    args = ("Columns", group, None, None, skipped)
    at = AppTest.from_function(run_profile, args=args, default_timeout=TIMEOUT).run()
    assert not at.exception, errors(at)
    return at


def _rows(at: AppTest) -> dict[str, str]:
    """Key of the button of each row of the list, by column name, in order."""
    return {
        b.label.replace("\\", "").split(":")[0]: b.key
        for b in at.button
        if b.key.startswith("profile_pick_")
    }


def _shown(at: AppTest) -> str:
    """Column shown in the detail."""
    return at.subheader[0].value.replace("\\", "")


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ("Numeric", ["age", "score", "income", "pair"]),
        ("Categorical", ["city", "active"]),
        ("Dates", ["joined", "valid_until"]),
    ],
)
def test_filter_lists_the_columns_of_its_types(group, expected):
    """The filter leaves only the columns of its types, in the order of the dataset.

    Case: a type is missing from its group (boolean from Categorical) or the order changes.
    Affects: ui/pages/profile/columns_tab.py (_filter, _rows), ui/column_list.py
    How: opens the tab with each group chosen and reads the rows. Nothing was picked, so the
    detail shows the first one.
    """
    at = _columns(group)
    assert list(_rows(at)) == expected
    assert _shown(at) == expected[0]


def test_picked_column_stays_when_the_filter_hides_it():
    """Clicking a row shows that column, and filtering it out of the list keeps it shown.

    Case: the detail jumps to another column when the user only wanted to look at the list.
    Affects: ui/pages/profile/columns_tab.py (_panel), ui/state/profile.py
    How: picks ``city`` and then filters by Numeric.
    """
    at = _columns()
    at.button(key=_rows(at)["city"]).click().run()
    assert _shown(at) == "city"
    at.button_group(key="w_columns_filter").set_value("Numeric").run()
    assert not at.exception, errors(at)
    assert "city" not in _rows(at)
    assert _shown(at) == "city"


def test_skipping_columns_drops_the_pick_and_the_empty_group():
    """A column skipped after it was picked gives way to the first one, and a filter left with no
    columns goes back to all of them.

    Case: the detail asks for a column that is no longer in the schema (``KeyError``), or the
    filter keeps a group it does not offer any more and raises.
    Affects: ui/pages/profile/columns_tab.py (_panel, _filter), ui/skip.py, ui/state/
    How: filters by Dates, picks ``joined`` and skips both date columns in the page.
    """
    at = _columns()
    at.button_group(key="w_columns_filter").set_value("Dates").run()
    at.button(key=_rows(at)["joined"]).click().run()
    assert _shown(at) == "joined"
    at.multiselect[0].set_value(["joined", "valid_until"]).run()
    assert not at.exception, errors(at)
    assert at.button_group(key="w_columns_filter").value == "All"
    assert _shown(at) == next(iter(_rows(at)))
