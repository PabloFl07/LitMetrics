"""Widgets: reading and changing their values, and the ones whose value is remembered.

Streamlit drops the state of a widget that is not drawn in a run. A remembered widget
(``kept_widget``) comes back with its value when it is drawn again: the options of a chart kind
after drawing another kind, or after visiting another page.
"""

from collections.abc import Callable, Iterable
from typing import Any

import streamlit as st

from litmetrics.ui.state.slots import Slot

# Widgets whose value depends on the columns of the dataset use this prefix,
# so they are cleared when a new dataset is loaded.
WIDGET_PREFIX = "w_"
# Last value of the remembered widgets, by widget key.
_PREFS: Slot[dict[str, Any]] = Slot("widget_prefs", {})


def widget_key(name: str) -> str:
    """Key for a widget that depends on the dataset columns (e.g. a column selector).

    Use it as ``key=state.widget_key("x_axis")`` so the widget is cleared with the dataset.
    """
    return WIDGET_PREFIX + name


def widget_value(key: str) -> Any:
    """Current value of widget ``key``, for its ``on_change`` callback."""
    return st.session_state[key]


def has_widget(key: str) -> bool:
    """Whether widget ``key`` has a value in this run."""
    return key in st.session_state


def get_widget(key: str) -> Any:
    """Value of widget ``key``, or None if it has none."""
    return st.session_state.get(key)


def set_widget(key: str, value: Any) -> None:
    """Change widget ``key``. Only from a callback, or before the widget is drawn in this run."""
    st.session_state[key] = value


# Remembered widgets


def restore_widget(key: str, default: Any = None) -> None:
    """Before drawing widget ``key``: give it its remembered value if Streamlit dropped it,
    else ``default`` the first time (None: leave it to the widget).
    """
    if key in st.session_state:
        return
    prefs = _PREFS.get()
    if key in prefs:
        st.session_state[key] = prefs[key]
    elif default is not None:
        st.session_state[key] = default


def settle_widget(key: str, fits: Callable[[Any], bool], otherwise: Any) -> Any:
    """Before drawing widget ``key``: its remembered value if it still ``fits`` (a selector may
    remember an option it no longer has, and would raise), else ``otherwise``. Returns it.
    """
    restore_widget(key)
    if not has_widget(key) or not fits(get_widget(key)):
        set_widget(key, otherwise)
    return get_widget(key)


def remember_widget(key: str, value: Any) -> None:
    """Keep the value widget ``key`` was drawn with, for when it is drawn again."""
    _PREFS.get()[key] = value


def put_widget(key: str, value: Any) -> None:
    """Give widget ``key`` the value ``value`` now and when it is drawn again. Only from a
    callback, or before the widget is drawn.
    """
    st.session_state[key] = value
    _PREFS.get()[key] = value


def forget_widgets(keys: Iterable[str]) -> None:
    """Drop widgets ``keys`` and their remembered values: drawn again, they take their
    defaults. Only from a callback (or for widgets not drawn yet in this run).
    """
    prefs = _PREFS.get()
    for key in keys:
        st.session_state.pop(key, None)
        prefs.pop(key, None)


def kept_widget[T](
    draw: Callable[..., T],
    label: str,
    *args: Any,
    key: str,
    default: Any = None,
    fits: Callable[[Any], bool] | None = None,
    **kwargs: Any,
) -> T:
    """``draw(label, *args, key=key, **kwargs)`` with the value it had the last time it was
    drawn, or ``default`` the first time.

    Never pass the default to the widget itself (``value=``, ``default=``): with a value
    already in its state Streamlit warns.

    Args:
        fits: Whether a remembered value can still be drawn; one that does not gives way to
            ``default``. None when any value can (a toggle).
    """
    if fits is None:
        restore_widget(key, default)
    else:
        settle_widget(key, fits, default)
    value = draw(label, *args, key=key, **kwargs)
    remember_widget(key, value)
    return value


def forget_dataset_widgets() -> None:
    """Drop every widget that depends on the columns, and the values remembered of them."""
    _PREFS.set({k: v for k, v in _PREFS.get().items() if not k.startswith(WIDGET_PREFIX)})
    # list(): the keys cannot be deleted while iterating over them.
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(WIDGET_PREFIX):
            del st.session_state[key]
