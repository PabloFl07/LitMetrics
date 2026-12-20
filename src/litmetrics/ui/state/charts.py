"""The chart builder of Visualization."""

from collections.abc import Iterable

from litmetrics.ui.state.slots import Slot

# Chart configurations loaded so far: part of the key of the uploader, which gets a new key after
# each load so it empties.
_CHART_UPLOADS: Slot[int] = Slot("chart_config_uploads", 0)
# What the last configuration load said, shown once.
_CHART_MESSAGES: Slot[tuple[tuple[str, str], ...]] = Slot("chart_config_messages", ())
# Ids of the row filters of the editor, in the order they are drawn. Each id names the widgets of
# one filter (its column and its values).
_CHART_FILTERS: Slot[tuple[int, ...]] = Slot("chart_filters", (), per_dataset=True)


# Configurations loaded


def chart_config_uploads() -> int:
    """Chart configurations loaded so far: part of the key of the uploader."""
    return _CHART_UPLOADS.get()


def count_chart_config_upload() -> None:
    """One more configuration loaded: the uploader gets a new key, and so empties."""
    _CHART_UPLOADS.set(_CHART_UPLOADS.get() + 1)


def set_chart_config_messages(messages: Iterable[tuple[str, str]]) -> None:
    """What the last configuration load said, as ``(level, text)``: error, warning, success."""
    _CHART_MESSAGES.set(tuple(messages))


def pop_chart_config_messages() -> tuple[tuple[str, str], ...]:
    """The messages of the last configuration load, once: they are cleared."""
    messages = _CHART_MESSAGES.get()
    _CHART_MESSAGES.set(())
    return messages


# Row filters


def get_chart_filters() -> tuple[int, ...]:
    """Ids of the row filters of the chart editor, in the order they are drawn."""
    return _CHART_FILTERS.get()


def set_chart_filters(ids: Iterable[int]) -> None:
    """Replace the row filters of the chart editor. Only from a callback, or before drawing."""
    _CHART_FILTERS.set(tuple(ids))
