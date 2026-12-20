"""Read a CSV file into a LoadedDataset.

The pyarrow engine is used first: it is about 3.7x faster than pandas' C reader (R-L1 in
docs/performance.md). When pyarrow cannot read a file (ragged rows, an option it does not
support...), the file is read again with the C engine, which also gives the clearer error
messages shown to the user.

Two things pandas would do without a word are undone here:

- Rows with more fields than the header: pandas takes the first column as the index, and every
  value ends under the wrong name or out of the data (``_read_uneven``).
- Codes written with digits ("01001"): pandas reads them as numbers and they lose their zeros.
  Those columns are read again as text (``_restore_codes``).

Memory: the pyarrow engine allocates through Arrow's memory pool, which keeps the freed blocks
for later reads instead of giving them back. After reading a 569 MB file the process held
1.9 GB more for a 525 MB DataFrame; releasing the pool after each read gives back about 1 GB.
"""

import io
import re
import warnings
from dataclasses import dataclass
from itertools import count, islice
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pandas.api import types as ptypes

from litmetrics.core.io.base import LoadedDataset, ReadError, Source
from litmetrics.core.parallel import map_columns
from litmetrics.core.values import EXACT_DIGITS, are_codes

# Name of the format, shown to the user.
FORMAT_NAME = "CSV"
# First bytes looked at to tell how a file is written (``sniffing.py``) and whether it is text.
# Enough for many rows of a wide file.
SAMPLE_BYTES = 64 * 1024
# Separators a file can have, with the name shown to the user.
SEPARATORS = {",": "Comma (,)", ";": "Semicolon (;)", "\t": "Tab", "|": "Pipe (|)"}
# The search for leading zeros (``_has_leading_zeros``): bytes looked at by each thread at a
# time, threads, and bytes shared by two neighbours so a field between them is seen whole.
_SCAN_BYTES = 16 * 1024 * 1024
_SCAN_THREADS = 8
_SCAN_OVERLAP = 64


@dataclass(frozen=True)
class CsvOptions:
    """How to read a CSV file (guessed by ``sniffing.detect_options``). Frozen so it can be
    hashed and used in cache keys.

    Attributes:
        separator: Character between two values.
        encoding: Python name of the text encoding.
        has_header: Whether the first row holds the column names.
        decimal: Decimal mark of the numbers: "." or "," (European files, separated by ";").
    """

    separator: str = ","
    encoding: str = "utf-8"
    has_header: bool = True
    decimal: str = "."


class CsvLoader:
    """``Loader`` for delimited text files (CSV, TSV, ...).

    The options are not guessed here: they come from ``sniffing.detect_options``, so the
    caller can show them or, in the future, let the user change them.
    """

    def load(self, source: Source, options: CsvOptions) -> LoadedDataset:
        """Parse ``source`` with ``options``.

        Raises:
            ReadError: The file is empty, binary, has broken encoding or is not a valid CSV.
                The message explains the problem to the user.
        """
        name = source.name
        if not source.data.strip():
            raise ReadError(f"'{name}' is empty.")
        # UTF-16 text has null bytes; in any other encoding they mean a binary file.
        if not options.encoding.startswith("utf-16") and b"\x00" in source.data[:SAMPLE_BYTES]:
            raise ReadError(
                f"'{name}' is not a text file. It may be an Excel file renamed to .csv."
            )

        try:
            names: list[str] | None = None
            try:
                df = _read(source.data, options, "pyarrow")
            # ValueError covers pandas' ParserError and the options pyarrow does not support.
            except ValueError, pa.ArrowException:
                df, names = _read_uneven(source.data, options)
            df = _restore_codes(df, source.data, options, names)
        # The encoding was checked on the whole file, so this only happens if parts of the
        # file use different encodings.
        except UnicodeDecodeError as e:
            raise ReadError(
                f"'{name}' mixes text encodings. Save it as UTF-8 and upload it again."
            ) from e
        except pd.errors.EmptyDataError as e:
            raise ReadError(f"'{name}' is empty.") from e
        except pd.errors.ParserError as e:
            raise ReadError(f"'{name}' is malformed: {e}") from e
        finally:
            # Also after a failed read. Both engines allocate through Arrow: pandas 3 stores
            # text columns as Arrow strings.
            pa.default_memory_pool().release_unused()

        # Only a header row, or only blank lines.
        if df.empty:
            raise ReadError(f"'{name}' has no data rows.")
        if not options.has_header:
            df.columns = [f"column_{i}" for i in range(1, df.shape[1] + 1)]
        return LoadedDataset(df, name, FORMAT_NAME, _details(options))


def _details(options: CsvOptions) -> dict[str, str]:
    """How the file was read, in words for the user (``LoadedDataset.details``)."""
    return {
        "separator": SEPARATORS.get(options.separator, repr(options.separator)),
        "encoding": options.encoding,
        "decimal mark": "Comma (,)" if options.decimal == "," else "Dot (.)",
        "column names": "first row" if options.has_header else "none (columns numbered)",
    }


def _read(
    data: bytes, options: CsvOptions, engine: Literal["pyarrow", "c"], **extra: Any
) -> pd.DataFrame:
    """Parse ``data`` with one of pandas' engines, and the arguments ``extra`` of
    ``pd.read_csv``. Errors are left to the caller."""
    if engine == "c":
        # C engine only (pyarrow rejects it): read the whole file before choosing each dtype.
        # Otherwise pandas reads it in chunks and a column can end up with mixed types.
        # index_col=False: the first column is never taken as the index.
        extra = {"low_memory": False, "index_col": False, **extra}
    with warnings.catch_warnings():
        # About fields left out of the columns: ``_read_uneven`` looks at them.
        warnings.simplefilter("ignore", pd.errors.ParserWarning)
        return pd.read_csv(
            io.BytesIO(data),
            engine=engine,
            sep=options.separator,
            encoding=options.encoding,
            # header=None: pandas names the columns 0, 1, 2...; the caller renames them.
            header=0 if options.has_header else None,
            decimal=options.decimal,
            **extra,
        )


def _read_uneven(data: bytes, options: CsvOptions) -> tuple[pd.DataFrame, list[str] | None]:
    """Parse a file pyarrow rejects, with the C engine.

    Its rows may have more fields than its header. When the extra ones are empty (a separator at
    the end of each row) they are left out. Otherwise the first fields are row names, which the
    header does not name, as R writes them: they become columns, named as pandas names those
    without a name ("Unnamed: 0").

    Returns:
        The data, and the names of its columns when the header does not name them all.
    """
    df = _read(data, options, "c")
    # Read as pandas does by default: with extra fields, the last ones are in the columns and the
    # first in the index. Compared with ``df`` because its index does not tell (row names 0, 1,
    # 2... give the usual one), and pandas' warning can be lost with two reads at once.
    shifted = _read(data, options, "c", index_col=None)
    extra = shifted.index.nlevels
    same = extra == 1 and df.equals(shifted.reset_index(drop=True))
    if same or shifted.iloc[:, -extra:].isna().all(axis=None):
        return df, None
    free = (name for i in count() if (name := f"Unnamed: {i}") not in shifted.columns)
    names = [*islice(free, extra), *shifted.columns]
    return _read(data, options, "c", names=names), names


def _restore_codes(
    df: pd.DataFrame, data: bytes, options: CsvOptions, names: list[str] | None
) -> pd.DataFrame:
    """``df`` with the columns of codes (``values.are_codes``) as they are written in ``data``.
    ``names`` are those of its columns when its header does not name them all.

    Only columns of whole numbers can be codes, and only those that lost something are read
    again: integers too long for a float, and all of them if the file has any leading zero.
    """
    whole = [i for i in range(df.shape[1]) if _is_whole(df.iloc[:, i])]
    if whole and not _has_leading_zeros(data, options):
        whole = [i for i in whole if _is_rounded(df.iloc[:, i])]
    if not whole:
        return df
    given = {"names": names} if names else {}
    text = _read(data, options, "c", **given, usecols=whole, dtype="str")
    if len(text) != len(df):  # the engines count blank lines differently: one for both
        df = _read(data, options, "c", **given)
    df = df.copy(deep=False)
    for at, name in zip(whole, text.columns, strict=True):
        if are_codes(pd.Series(text[name].dropna().unique(), dtype="str")):
            df.isetitem(at, text[name])
    return df


def _is_whole(column: pd.Series) -> bool:
    """Whether ``column`` holds only whole numbers (a missing value makes them floats)."""
    if ptypes.is_integer_dtype(column):
        return True
    if not ptypes.is_float_dtype(column):
        return False
    values = column.to_numpy()
    # A few values first: they dismiss almost every column of measures.
    return all(np.all((v == np.trunc(v)) | np.isnan(v)) for v in (values[:1_000], values))


def _is_rounded(column: pd.Series) -> bool:
    """Whether ``column``, of whole numbers, is a float with some too long to be exact."""
    return ptypes.is_float_dtype(column) and bool((column.abs() >= 10**EXACT_DIGITS).any())


def _has_leading_zeros(data: bytes, options: CsvOptions) -> bool:
    """Whether a field of ``data`` is an integer with leading zeros ("01001"), quoted or not.

    Searched in the bytes, in several threads (R-L6): 0.15 s on a 574 MB file, where reading its
    integer columns as text would take seconds.
    """
    if options.encoding.startswith("utf-16"):
        return True  # two bytes per character: not searched, the columns are read again
    sep = f"\\x{ord(options.separator):02x}"
    pattern = rf'[{sep}\r\n][" ]*0[0-9]+[" ]*[{sep}\r\n]'
    # The first and last fields of the file have no separator or line end beside them.
    start = data[:_SCAN_OVERLAP].removeprefix(b"\xef\xbb\xbf")
    if len(data) <= _SCAN_OVERLAP:
        edges = [b"\n" + start + b"\n"]
    else:
        edges = [b"\n" + start, data[-_SCAN_OVERLAP:] + b"\n"]
    if any(re.search(pattern.encode(), edge) for edge in edges):
        return True
    buffer = pa.py_buffer(data)

    def found(at: int) -> bool:
        ends = np.array([at, min(len(data), at + _SCAN_BYTES + _SCAN_OVERLAP)], dtype=np.int64)
        # One binary value over the bytes of the file, which are not copied.
        piece = pa.Array.from_buffers(pa.large_binary(), 1, [None, pa.py_buffer(ends), buffer])
        return pc.match_substring_regex(piece, pattern)[0].as_py()

    return any(map_columns(found, range(0, len(data), _SCAN_BYTES), _SCAN_THREADS))
