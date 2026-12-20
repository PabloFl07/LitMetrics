"""What tables drawn with ``st.dataframe`` share: their height, and the rows of a dataset
prepared to be shown.
"""

import pandas as pd

from litmetrics.config import TableConfig

# Height (px) of the header of a table.
_HEADER_PX = 36


def fitted(n_rows: int, max_height: int | None = None) -> dict[str, int]:
    """``height`` and ``row_height`` of a table that shows its ``n_rows`` rows without
    scrolling, or scrolls from ``max_height`` px on: ``st.dataframe(df, **tables.fitted(n))``.
    """
    height = _HEADER_PX + TableConfig.row_height * n_rows
    return {
        "height": height if max_height is None else min(height, max_height),
        "row_height": TableConfig.row_height,
    }


def for_display(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with ``category`` columns as text, for ``st.dataframe``.

    Streamlit 1.66 draws a category value that ends in a space ("madrid ") as an empty cell,
    which hides exactly the badly written values the Profile page points out. Only meant for
    the few rows sent to the browser (previews), never for a whole column.
    """
    categories = [
        name for name, dtype in rows.dtypes.items() if isinstance(dtype, pd.CategoricalDtype)
    ]
    if not categories:
        return rows
    return rows.astype(dict.fromkeys(categories, "str"))
