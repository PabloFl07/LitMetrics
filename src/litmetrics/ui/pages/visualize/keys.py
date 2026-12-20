"""Keys of the widgets of the Visualization page. Those that name columns go with the dataset
(``dataset_key``); the look stays when another dataset is loaded.
"""

from litmetrics.core import visualize as viz
from litmetrics.ui import state

# Session key of the widget of each ``StyleSpec`` field. Not ``state.widget_key``: the look does
# not depend on the columns, so it stays when another dataset is loaded. Which kinds draw each
# one is ``visualize.STYLE_KINDS`` (Reset clears it for them).
STYLE: dict[str, str] = {
    "title": "viz_title",
    "palette_name": "viz_palette",
    "color": "viz_color",
    "color_each": "viz_color_each",
    "horizontal": "viz_horizontal",
    "stack": "viz_stack",
    "sort": "viz_sort",
    "area": "viz_area",
    "connect_gaps": "viz_connect",
    "trend": "viz_trend",
    "donut": "viz_donut",
    "labels": "viz_labels",
    "label_decimals": "viz_label_decimals",
    "axis_format": "viz_axis_format",
    "log_scale": "viz_log",
    "legend": "viz_legend",
    "size": "viz_size",
}
# Options of the Data tab besides the columns, one widget each (not all in every kind).
_DATA_OPTIONS = ("agg", "bins", "unit", "top_k", "trim", "min_rows")


def dataset_key(name: str) -> str:
    """Key of a widget that depends on the columns: cleared with the dataset."""
    return state.widget_key(f"viz_{name}")


def kind_key(kind: viz.ChartKind, field: str) -> str:
    """Key of the widget of a column or data option of ``kind``. Each kind keeps its own, so
    switching kinds and back keeps the choice."""
    return dataset_key(f"{kind}_{field}")


def filter_keys(filter_id: int) -> tuple[str, str]:
    """Keys of the column and of the values of filter ``filter_id``. Filters are shared by
    every kind: the rows are the same for all.
    """
    return dataset_key(f"filter_{filter_id}_column"), dataset_key(f"filter_{filter_id}_value")


def ends_keys(value_key: str) -> tuple[str, str]:
    """Keys of the "From" and "To" inputs of a range filter whose slider is ``value_key``."""
    return f"{value_key}_low", f"{value_key}_high"


def value_keys(value_key: str) -> list[str]:
    """Every widget of the values of a filter: the slider or picker, and the range inputs."""
    return [value_key, *ends_keys(value_key)]


def all_filter_keys(filter_id: int) -> list[str]:
    """Every widget of filter ``filter_id``: its column and its values."""
    column_key, value_key = filter_keys(filter_id)
    return [column_key, *value_keys(value_key)]


def kind_keys(kind: viz.ChartKind) -> list[str]:
    """Keys of every widget drawn for ``kind``: its columns and data options, and the style
    widgets it draws (also those other kinds share). Filters are not here (``filters.drop_all``).
    """
    fields = (*(role.field for role in viz.ROLES[kind]), *_DATA_OPTIONS)
    looks = [key for field, key in STYLE.items() if viz.applies(field, kind)]
    return [kind_key(kind, field) for field in fields] + looks
