"""What loaders do to values no typed column can hold, and the words that say it.

Shared so a file gives the same dataset whatever its format: a BLOB of SQLite and a binary
column of Parquet read the same, as do the mixed columns of a workbook and of a database.
"""

from collections.abc import Iterable

import pandas as pd


def size_text(n_bytes: int) -> str:
    """What a binary value is shown as: ``"<1,024 bytes>"``."""
    return f"<{n_bytes:,} bytes>"


def types_in(column: pd.Series) -> set[type]:
    """Python types of the values of ``column``; empty for a column with a dtype of its own.

    Only ``object`` columns can hold values of several types, or of one pandas has no dtype
    for: the others are not read.
    """
    # Over the array: going through a Series is three times slower.
    return set(map(type, column.dropna().to_numpy())) if column.dtype == object else set()


def to_text(df: pd.DataFrame, names: Iterable[str]) -> pd.DataFrame:
    """``df`` with the columns ``names`` as text. Missing values stay missing."""
    return df.assign(**{n: df[n].astype("str").where(df[n].notna()) for n in names})


def table_size(rows: int, columns: int) -> str:
    """Size of one dataset of a file, for the user: ``"20,640 rows · 10 columns"``."""
    return f"{rows:,} row{'' if rows == 1 else 's'} · {column_count(columns)}"


def column_count(columns: int) -> str:
    """``"10 columns"``, ``"1 column"``."""
    return f"{columns} column{'' if columns == 1 else 's'}"
