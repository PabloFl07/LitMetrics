"""Integration tests of the Compare page through AppTest: the page with its real state
(``ui/state/``), cache (``ui/cache.py``, the dataset library included) and comparison
(``core/compare``).

The pair is ``samples.CLEAN_CSV`` (the active dataset, A) and ``samples.ORIGINAL_CSV`` (B),
loaded by ``app_scripts.run_compare`` as the Load page does. Cleaning wrote ``paid`` as 1 / 0
(the most changed column), filled the missing prices and dropped the duplicates.

AppTest does not draw the charts nor run the CSS that turns each row of the list into one
button: rows are reached by their button, whose label is what a screen reader reads.
"""

from fixtures.app_scripts import TIMEOUT, captions, errors, run_compare, run_page
from streamlit.testing.v1 import AppTest

VIEW = "w_compare_view"
FILTER = "w_compare_filter"


def _start(choose: bool = True) -> AppTest:
    """The page drawn once, failing on any exception."""
    at = AppTest.from_function(run_compare, args=(choose,), default_timeout=TIMEOUT).run()
    assert not at.exception, errors(at)
    return at


def _rows(at: AppTest) -> list[str]:
    """Labels of the rows of the list, in order: "<column>: <verdict>, distance <d>"."""
    return [b.label.replace("\\", "") for b in at.button if b.key.startswith("compare_pick_")]


def _open(at: AppTest, column: str) -> AppTest:
    """Click the row of ``column`` in the list and rerun, failing on any exception."""
    key = next(b.key for b in at.button if b.label.replace("\\", "").startswith(f"{column}:"))
    at.button(key=key).click().run()
    assert not at.exception, errors(at)
    return at


def _shown_column(at: AppTest) -> str:
    """Column whose detail is shown (the subheader of the detail)."""
    return at.subheader[0].value.replace("\\", "")


def _rows_card(at: AppTest) -> str:
    """Value of the "Rows" summary card: "*A ->* B", A in italics."""
    return next(m.value for m in at.metric if m.label == "Rows")


def test_without_a_dataset_chosen_the_page_asks_for_one():
    """Before B is chosen there is only the pair row and a prompt, nothing computed.

    Case: the page compares the active dataset with whichever came first in memory, or fails
    on a missing B.
    Affects: ui/pages/compare/page.py (compare_page, _pair_row)
    How: draws the page without choosing B.
    """
    at = _start(choose=False)
    assert "Choose a dataset to compare with" in captions(at)
    assert not _rows(at)


def test_columns_are_listed_most_changed_first_and_the_first_one_is_open():
    """The list goes from the most changed column down, and the detail opens on the first.

    Case: the list in file order (the change the user looks for is buried), or an empty
    detail until a row is clicked.
    Affects: ui/pages/compare/panel.py (panel, _list), ui/pages/compare/detail.py, ui/cache.py
    (compare_columns, compare_column)
    How: reads the labels of the rows and the column of the detail.
    """
    at = _start()
    rows = _rows(at)
    assert rows[0].startswith("paid: Large change")
    distances = [float(r.rsplit(" ", 1)[1]) for r in rows]
    assert distances == sorted(distances, reverse=True)
    assert _shown_column(at) == "paid"


def test_clicking_a_row_opens_its_column_and_it_stays_across_views():
    """A row clicked opens its column, which stays open in the Matrix view and with a filter
    that hides it.

    Case: the detail jumps back to the most changed column on the next rerun, or when the
    view changes (the choice kept in a widget that is no longer drawn).
    Affects: ui/pages/compare/panel.py (_list, _picked), ui/state/ (compare column)
    How: opens ``price``, switches to Matrix, then shows only the "Same" columns.
    """
    at = _open(_start(), "price")
    assert _shown_column(at) == "price"
    at.segmented_control(key=VIEW).set_value("Matrix").run()
    assert not at.exception, errors(at)
    assert _shown_column(at) == "price"
    at.segmented_control(key=VIEW).set_value("List").run()
    at.segmented_control(key=FILTER).set_value("same").run()
    assert not at.exception, errors(at)
    assert all(": Same," in r for r in _rows(at))
    assert _shown_column(at) == "price"


def test_swap_makes_b_the_reference():
    """After a swap the other dataset is A: the summary reads the other way round.

    Case: the swap only relabels the cards, and every difference keeps the old direction.
    Affects: ui/pages/compare/page.py (_pair_row, _summary), ui/state/compare.py (swap_compare)
    How: reads the Rows card before (clean: 190 -> original: 200) and after the swap.
    """
    at = _start()
    assert _rows_card(at).startswith("*190")
    at.button(key="compare_swap_button").click().run()
    assert not at.exception, errors(at)
    assert _rows_card(at).startswith("*200")
    assert "Compared · active dataset" in captions(at)


def test_b_dropped_from_memory_brings_back_the_selector():
    """When B is pushed out of memory the page says so and asks for another one.

    Case: the page keeps the id of a dataset that is gone and fails reading it.
    Affects: ui/pages/compare/page.py (_chosen), ui/cache.py (forget_dataset)
    How: drops ``original.csv`` (B) from memory and reruns.
    """
    at = _start()
    at.session_state["forget"] = "original.csv"
    at.run()
    assert not at.exception, errors(at)
    assert any("no longer in memory" in w.value for w in at.warning)
    assert not _rows(at)


def test_with_a_single_dataset_the_page_asks_for_a_second_one():
    """With only the active dataset in memory there is nothing to compare with.

    Case: an empty selector the user cannot act on.
    Affects: ui/pages/compare/page.py (compare_page)
    How: draws the page with ``QUALITY_CSV`` as the only dataset.
    """
    at = AppTest.from_function(
        run_page, args=("compare", "compare_page", True), default_timeout=TIMEOUT
    ).run()
    assert not at.exception, errors(at)
    assert any("Only one dataset is in memory" in i.value for i in at.info)
