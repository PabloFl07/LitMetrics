"""Profile: the column shown in the Columns tab."""

from litmetrics.ui.state.slots import Slot
from litmetrics.ui.state.widgets import WIDGET_PREFIX

# Column shown beside the list (None: the first one of the list).
_PROFILE_COLUMN: Slot[str | None] = Slot(WIDGET_PREFIX + "profile_column", None, per_dataset=True)


def get_profile_column() -> str | None:
    """Column shown in the Columns tab of Profile, or None when the user has not picked one."""
    return _PROFILE_COLUMN.get()


def set_profile_column(name: str) -> None:
    """Show column ``name`` in the Columns tab of Profile."""
    _PROFILE_COLUMN.set(name)
