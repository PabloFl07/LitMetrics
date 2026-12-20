"""Tab Filters of the chart editor: which rows the chart uses. A list the person adds to, one card
each, on any column with two values or more, drawn in the chart or not.
"""

import datetime as dt
import math
from collections.abc import Iterable

import streamlit as st

from litmetrics.core import visualize as viz
from litmetrics.ui import state
from litmetrics.ui.pages.visualize import keys


def draw(hints: viz.ColumnHints) -> tuple[viz.RowFilter, ...]:
    """Rows the chart uses: those that pass every filter of the list, one card each.

    Any column with two values or more can filter, also one the chart does not draw (an id,
    free text, a row number): ``hints.filter_columns``. They go in ``DataSpec`` and so in the cache
    key; the masks are built inside ``chart_data`` (R-V8). A filter without a column, or left
    at its full range, is no filter, so it does not split the cache.
    """
    ids = state.get_chart_filters()
    if not ids:
        st.caption(
            "Every row is drawn. Add a filter to keep only some rows: by any column, "
            "also one the chart does not show."
        )
    found: list[viz.RowFilter] = []
    for filter_id in ids:
        found += _filter_card(filter_id, hints)
    with st.container(horizontal=True):
        st.button(
            "Add filter",
            icon=":material/add:",
            key="viz_filter_add",
            on_click=_add_filter,
            disabled=not hints.filter_columns,
        )
        if len(ids) > 1:
            st.button(
                "Remove all",
                icon=":material/delete_sweep:",
                key="viz_filter_clear",
                on_click=drop_all,
                type="tertiary",
            )
    return tuple(found)


def _add_filter() -> None:
    """Callback of "Add filter": a new card, without a column yet."""
    ids = state.get_chart_filters()
    new = max(ids, default=-1) + 1
    state.forget_widgets(keys.all_filter_keys(new))
    state.set_chart_filters((*ids, new))


def _remove_filter(filter_id: int) -> None:
    """Callback of the close button of a card: the filter and its widgets are gone."""
    state.forget_widgets(keys.all_filter_keys(filter_id))
    state.set_chart_filters(i for i in state.get_chart_filters() if i != filter_id)


def drop_all() -> None:
    """Every filter and its widgets are gone. From a callback."""
    for filter_id in state.get_chart_filters():
        state.forget_widgets(keys.all_filter_keys(filter_id))
    state.set_chart_filters(())


def _filter_card(filter_id: int, hints: viz.ColumnHints) -> list[viz.RowFilter]:
    """One filter in a card of its own: its column, a button to remove it and, once a column
    is picked, the control of its type (dates, values or range).
    """
    column_key, value_key = keys.filter_keys(filter_id)
    with st.container(border=True, key=f"viz_filter_{filter_id}"):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            column = _filter_column(hints.filter_columns, column_key, value_key)
            st.button(
                "",
                icon=":material/close:",
                key=f"viz_filter_remove_{filter_id}",
                help="Remove this filter",
                on_click=_remove_filter,
                args=(filter_id,),
                type="tertiary",
            )
        if column is None:
            return []
        match hints.offer(column):
            case viz.Dates() as dates:
                return _date_filter(dates, column, value_key)
            case viz.Values() as values:
                return _values_filter(values, column, value_key)
            case viz.Numbers() as numbers:
                return _range_filter(numbers, column, value_key)
    return []


def _filter_column(columns: tuple[str, ...], key: str, value_key: str) -> str | None:
    """Selector of the column a filter applies to (None: no filter yet). Changing it drops the
    values picked for the previous column (the widgets of ``value_key``).
    """
    options = [None, *columns]
    return state.kept_widget(
        st.selectbox,
        "Column",
        options,
        key=key,
        fits=options.__contains__,
        format_func=lambda v: "Pick a column" if v is None else str(v),
        placeholder="Pick a column",
        on_change=state.forget_widgets,
        args=(keys.value_keys(value_key),),
    )


def _date_filter(dates: viz.Dates, column: str, range_key: str) -> list[viz.RowFilter]:
    first, last = dates.first, dates.last
    picked = state.kept_widget(
        st.date_input,
        "Between",
        key=range_key,
        default=(first, last),
        min_value=first,
        max_value=last,
    )
    # While the second day is being picked the widget returns one date.
    start = picked[0] if picked else first
    end = picked[1] if len(picked) > 1 else last
    if (start, end) == (first, last):
        return []
    return [
        viz.DateFilter(
            column,
            start.isoformat() if start > first else None,
            end.isoformat() if end < last else None,
        )
    ]


def _values_filter(offer: viz.Values, column: str, values_key: str) -> list[viz.RowFilter]:
    # Free text and ids only list their most frequent values: others can be typed in.
    options, partial = offer.listed, offer.partial
    state.restore_widget(values_key)
    if state.has_widget(values_key) and not partial:
        # Values remembered for this column that it no longer has would make the widget raise.
        state.set_widget(values_key, [v for v in state.get_widget(values_key) if v in options])
    values = state.kept_widget(
        st.multiselect,
        "Keep only",
        options,
        key=values_key,
        placeholder="Pick or type values" if partial else "Every value",
        accept_new_options=partial,
        help=f"Lists the {len(options):,} most frequent values; type any other one."
        if partial
        else None,
    )
    # None or every value picked is no filter (as a full range): rows are not left out
    # and the cache is not split.
    if not values or (not partial and set(values) == set(options)):
        return []
    return [viz.ValuesFilter(column, tuple(str(v) for v in values))]


# Most and fewest decimals of the "From" / "To" inputs of a decimal column, and how many
# more than the order of magnitude of its range: a range of 70 (10^1) gets 4 - 1 = 3.
_MAX_DECIMALS = 6
_MIN_DECIMALS = 2
_EXTRA_DECIMALS = 4


def _range_scale(
    numbers: viz.Numbers,
) -> tuple[int | float, int | float, int | float, str | None]:
    """Ends of the range filter of a column, the step of its widgets and their format.

    An integer column steps by 1 with integer ends (Streamlit wants every number of a widget
    of one type). A decimal one gets more decimals the narrower its range: ``20`` to ``90``
    gets 3, ``0.0012`` to ``0.0098`` 6, ``10,000`` to ``90,000`` 2.
    """
    low, high = numbers.low, numbers.high
    if numbers.integer:
        return int(low), int(high), 1, None
    decimals = _EXTRA_DECIMALS - math.floor(math.log10(high - low))
    decimals = min(_MAX_DECIMALS, max(_MIN_DECIMALS, decimals))
    return low, high, 10.0**-decimals, f"%.{decimals}f"


def _range_from_slider(value_key: str) -> None:
    """Callback of the slider of a range filter: "From" and "To" follow it."""
    low_key, high_key = keys.ends_keys(value_key)
    start, end = state.get_widget(value_key)
    state.put_widget(low_key, start)
    state.put_widget(high_key, end)


def _range_from_inputs(value_key: str) -> None:
    """Callback of "From" / "To": the slider follows them. Typed the wrong way round, they
    are swapped instead of leaving no row.
    """
    low_key, high_key = keys.ends_keys(value_key)
    start, end = sorted((state.get_widget(low_key), state.get_widget(high_key)))
    _put_range(value_key, start, end)


def _put_range(value_key: str, start: float, end: float) -> None:
    """Set the slider and the inputs of a range filter. From a callback."""
    low_key, high_key = keys.ends_keys(value_key)
    state.put_widget(value_key, (start, end))
    state.put_widget(low_key, start)
    state.put_widget(high_key, end)


def _range_filter(numbers: viz.Numbers, column: str, value_key: str) -> list[viz.RowFilter]:
    """A slider to pick a range quickly and "From" / "To" inputs to type its exact ends, kept
    in sync by their callbacks. The slider holds the range the filter uses.
    """
    low, high, step, fmt = _range_scale(numbers)
    low_key, high_key = keys.ends_keys(value_key)
    state.restore_widget(value_key, (low, high))
    state.restore_widget(low_key, state.get_widget(value_key)[0])
    state.restore_widget(high_key, state.get_widget(value_key)[1])
    picked_low, picked_high = st.slider(
        "Between",
        low,
        high,
        key=value_key,
        step=step,
        format=fmt,
        on_change=_range_from_slider,
        args=(value_key,),
    )
    # Keyed for the stylesheet, which hides the +/- of these inputs (docs/styling.md).
    with st.container(key=f"viz_range_ends_{value_key}"):
        ends = st.columns(2, gap="small")
    for column_box, (label, key) in zip(ends, (("From", low_key), ("To", high_key)), strict=True):
        with column_box:
            value = st.number_input(
                label,
                low,
                high,
                key=key,
                step=step,
                format=fmt,
                on_change=_range_from_inputs,
                args=(value_key,),
            )
            state.remember_widget(key, value)
    state.remember_widget(value_key, (picked_low, picked_high))
    if (picked_low, picked_high) == (low, high):
        return []
    return [
        viz.RangeFilter(
            column,
            picked_low if picked_low > low else None,
            picked_high if picked_high < high else None,
        )
    ]


def apply(filters: Iterable[viz.RowFilter], hints: viz.ColumnHints) -> None:
    """Replace the filter cards with one per filter of ``filters``, clamped to what the column
    holds (``fit_to_dataset`` already left out those this dataset cannot use).
    """
    drop_all()
    ids = []
    for filter_id, f in enumerate(filters):
        column_key, value_key = keys.filter_keys(filter_id)
        ids.append(filter_id)
        state.put_widget(column_key, f.column)
        match f, hints.offer(f.column):
            case viz.DateFilter(start=start, end=end), viz.Dates(first=first, last=last):
                begin = max(first, _iso(start, first))
                finish = min(last, _iso(end, last))
                state.put_widget(value_key, (min(begin, finish), max(begin, finish)))
            case viz.ValuesFilter(values=values), viz.Values(listed=listed, partial=partial):
                options = set(listed)
                state.put_widget(value_key, [v for v in values if partial or v in options])
            case viz.RangeFilter(low=low, high=high), viz.Numbers() as numbers:
                lo, hi, _, _ = _range_scale(numbers)
                # Of the type of the widget: an integer column takes integers.
                begin = lo if low is None else type(lo)(min(max(low, lo), hi))
                finish = hi if high is None else type(hi)(min(max(high, lo), hi))
                _put_range(value_key, min(begin, finish), max(begin, finish))
    state.set_chart_filters(ids)


def _iso(day: str | None, default: dt.date) -> dt.date:
    """``day`` (ISO) as a date, or ``default`` when it is None."""
    return default if day is None else dt.date.fromisoformat(day)
