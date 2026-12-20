"""Unit tests of ``core/io/csv_loader.py``: reading a CSV with options already chosen.

Options are given explicitly here; how they are detected is in ``test_sniffing.py``, and the
two together in ``tests/integration/test_file_to_profile.py``.
"""

import pandas as pd
import pytest

from litmetrics.core.io.base import ReadError, Source
from litmetrics.core.io.csv_loader import CsvLoader, CsvOptions


def _load(data: bytes, options: CsvOptions | None = None):
    return CsvLoader().load(Source(data, "f.csv", "id"), options or CsvOptions())


def test_reads_types():
    """Numbers, booleans and text are read with their own dtype, and rows are counted.

    Case: every column is read as text (``dtype=str``), so nothing numeric can be profiled.
    Affects: core/io/csv_loader.py (CsvLoader.load), core/io/base.py (LoadedDataset)
    How: reads a 2-row CSV and checks column order, dtypes and ``n_rows``.
    """
    dataset = _load(b"n,text,flag,when\n1,a,True,2024-01-02\n2,b,False,2024-01-03\n")
    df = dataset.df
    assert list(df.columns) == ["n", "text", "flag", "when"]
    assert pd.api.types.is_integer_dtype(df["n"])
    assert pd.api.types.is_bool_dtype(df["flag"])
    assert dataset.n_rows == 2


def test_names_columns_without_header():
    """A file without a header gets ``column_1``, ``column_2``... as names.

    Case: the first data row is used as the header and lost, or names are integers.
    Affects: core/io/csv_loader.py
    How: reads 2 rows with ``has_header=False`` and checks the generated names.
    """
    df = _load(b"1,x\n2,y\n", CsvOptions(has_header=False)).df
    assert list(df.columns) == ["column_1", "column_2"]


def test_reads_cp1252_and_semicolon():
    """A Windows-encoded file with ``;`` keeps its accented letters.

    Case: the encoding option is ignored and ``café`` becomes ``cafÃ©`` or fails to decode.
    Affects: core/io/csv_loader.py
    How: reads cp1252 bytes with matching options and checks the text value.
    """
    data = "a;b\n1;café\n".encode("cp1252")
    df = _load(data, CsvOptions(separator=";", encoding="cp1252")).df
    assert df.loc[0, "b"] == "café"


def test_reads_utf8_bom():
    """The UTF-8 byte order mark is not part of the first column name.

    Case: the first column is called ``\\ufeffa`` and the user cannot find column ``a``.
    Affects: core/io/csv_loader.py
    How: reads a file starting with a BOM and checks the column names.
    """
    df = _load("﻿a,b\n1,2\n".encode(), CsvOptions(encoding="utf-8-sig")).df
    assert list(df.columns) == ["a", "b"]


def test_empty_values_are_missing():
    """Empty fields are missing values, in numeric and text columns alike.

    Case: empty text fields are read as ``""`` and not counted as missing by the Profile.
    Affects: core/io/csv_loader.py
    How: reads one empty field per column and checks the missing count per column.
    """
    df = _load(b"a,b\n1,\n,x\n").df
    assert df.isna().sum().to_dict() == {"a": 1, "b": 1}


def test_ragged_rows_are_a_read_error():
    """A row with more fields than the header is a ``ReadError`` that says "malformed".

    Case: extra fields are silently dropped or shift values into the wrong columns.
    Affects: core/io/csv_loader.py, core/io/base.py (ReadError)
    How: reads a file whose second row has 3 fields under a 2-column header.
    """
    with pytest.raises(ReadError, match="malformed"):
        _load(b"a,b\n1,2\n3,4,5\n")


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"name,age\nAna,20,\nLuis,21,\n", id="one-separator"),
        pytest.param(b"name,age\nAna,20,,\nLuis,21,,\n", id="two-separators"),
        pytest.param(b"name,age\nAna,20,\nLuis,21\n", id="only-some-rows"),
    ],
)
def test_separator_at_the_end_of_the_rows_is_ignored(data):
    """Rows that end with a separator keep each value under its own name.

    Case: pandas takes the first column as the index, so ``name`` held the ages and the names
    were lost, without any message.
    Affects: core/io/csv_loader.py (_read_uneven)
    How: reads rows with empty fields after the last one and checks every column.
    """
    df = _load(data).df
    assert df.to_dict("list") == {"name": ["Ana", "Luis"], "age": [20, 21]}


@pytest.mark.parametrize("first", ["0", "r0"], ids=["numbers", "text"])
def test_row_names_without_a_header_become_a_column(first):
    """Row names the header does not name (R's ``write.table``) are kept as a first column.

    Case: the names taken as the index and lost, or the values moved one column to the left.
    Numbers from 0 are the hard case: as an index they look like the usual one.
    Affects: core/io/csv_loader.py (_read_uneven, _restore_codes)
    How: reads rows with one field more than the header, the last one a code with zeros.
    """
    df = _load(f"city,cp\n{first},Vigo,01001\n{first[:-1]}1,Lugo,27001\n".encode()).df
    assert list(df.columns) == ["Unnamed: 0", "city", "cp"]
    assert str(df["Unnamed: 0"].iloc[0]) == first
    assert df["city"].tolist() == ["Vigo", "Lugo"]
    assert df["cp"].tolist() == ["01001", "27001"]


@pytest.mark.parametrize(
    ("data", "options"),
    [
        pytest.param(b"n,cp\n1,28001\n2,01001\n", CsvOptions(), id="last-column"),
        pytest.param(b"cp,n\n28001,1\n01001,2\n", CsvOptions(), id="first-column"),
        pytest.param(b'n,cp\n1,"28001"\n2,"01001"\n', CsvOptions(), id="quoted"),
        pytest.param(b"n,cp\r\n1,28001\r\n2,01001", CsvOptions(), id="end-of-file"),
        pytest.param(b"28001\t1\n01001\t2\n", CsvOptions("\t", has_header=False), id="tabs"),
        pytest.param(
            "n,cp\n1,28001\n2,01001\n".encode("utf-16"), CsvOptions(encoding="utf-16"), id="utf-16"
        ),
        pytest.param(
            b"n,cp\n" + b"1,28001\n" * 2_100_000 + b"2,01001\n3,28001\n" + b"1,28001\n" * 99,
            CsvOptions(),
            id="deep-in-a-large-file",
        ),
    ],
)
def test_codes_keep_their_leading_zeros(data, options):
    """A column of postal codes is read as it is written, whatever the place of the zeros.

    Case: pandas reads "01001" as 1001. The search for zeros misses a field with no separator
    on one side, in quotes, or past the first block it looks at.
    Affects: core/io/csv_loader.py (_has_leading_zeros, _restore_codes), core/values.py
    How: reads one code with a zero among others without it; the other column stays numeric.
    """
    df = _load(data, options).df
    cp = next(name for name in df.columns if name in ("cp", "column_1"))
    assert {"01001", "28001"} == set(df[cp].unique())
    assert pd.api.types.is_integer_dtype(df.drop(columns=cp).iloc[:, 0])


def test_ids_too_long_for_a_number_stay_different():
    """Ids of 23 digits are text: as floats they would all be the same value.

    Case: 2 ids merged into 1.2345678901234568e+22, with no value reported as lost.
    Affects: core/io/csv_loader.py (_is_rounded, _restore_codes), core/values.py (are_codes)
    How: reads two ids that differ in the last digit, next to amounts with decimals.
    """
    ids = ["12345678901234567890123", "12345678901234567890124"]
    df = _load(f"id,x\n{ids[0]},1.5\n{ids[1]},2.0\n".encode()).df
    assert df["id"].tolist() == ids
    assert df["x"].tolist() == [1.5, 2.0]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"  \n", "'f.csv' is empty."),
        (b"a,b\n", "'f.csv' has no data rows."),
        (b"a,b\n\x00\x01", "'f.csv' is not a text file. It may be an Excel file renamed to .csv."),
    ],
    ids=["blank", "header-only", "binary"],
)
def test_read_errors(data, message):
    """Files that hold no table give a message the user can act on, shown as is.

    Case: pandas' own error (``EmptyDataError``, ``UnicodeDecodeError``) reaches the user.
    Affects: core/io/csv_loader.py, core/io/base.py (ReadError)
    How: reads each bad file and compares the full message.
    """
    with pytest.raises(ReadError) as error:
        _load(data)
    assert str(error.value) == message


def test_says_how_the_file_was_read():
    """``details`` names separator, encoding, decimal mark and header in words.

    Case: the Load page shows ``\\t`` or ``None`` instead of something a user can read.
    Affects: core/io/base.py (details), shown by ui/pages/load.py
    How: reads a tab-separated file without header and compares format and details.
    """
    dataset = _load(b"1\tx\n2\ty\n", CsvOptions(separator="\t", has_header=False))
    assert dataset.format == "CSV"
    assert dataset.details == {
        "separator": "Tab",
        "encoding": "utf-8",
        "decimal mark": "Dot (.)",
        "column names": "none (columns numbered)",
    }
