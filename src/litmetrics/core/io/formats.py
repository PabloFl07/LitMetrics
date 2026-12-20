"""The file formats the app can read, and which one reads a given file.

Each format is one ``FileFormat`` in ``FORMATS``: its name, its file extensions, the class of
its read options, how those options are found and its loader. The rest of the app goes through
this module and never names a format: supporting a new one is a new loader plus a new entry
here (and its options class in ``ReadOptions``).

The format of a file is chosen once, by its extension, when its options are detected. From
then on the options carry it: each format has its own options class, so ``load`` picks the
loader by the type of the options and cannot pair a file with the options of another format.

Some files hold several datasets (the tables of a database, the sheets of a workbook): their
format has ``FileFormat.parts``. The user picks one from ``list_parts`` and the name of that
part goes to ``detect_options``. Pages only see a label, names and descriptions, never the
format.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from litmetrics.core.io import (
    csv_loader,
    excel_loader,
    feather_loader,
    parquet_loader,
    sniffing,
    sqlite_loader,
)
from litmetrics.core.io.base import LoadedDataset, Loader, ReadError, Source
from litmetrics.core.io.csv_loader import CsvOptions
from litmetrics.core.io.excel_loader import ExcelOptions
from litmetrics.core.io.feather_loader import FeatherOptions
from litmetrics.core.io.parquet_loader import ParquetOptions
from litmetrics.core.io.sqlite_loader import SqliteOptions

# Read options of any supported format: the union of the ``options_type`` of every format.
type ReadOptions = CsvOptions | SqliteOptions | ExcelOptions | ParquetOptions | FeatherOptions


@dataclass(frozen=True)
class PartsSpec[OptionsT]:
    """How a format holds several datasets in one file, and how to read one of them.

    Attributes:
        label: What one dataset is called, shown to the user ("Table", "Sheet").
        describe: Lists the datasets of a file, in the order to show them, each with a short
            description for the user (its size). Raises ``ReadError`` when the file cannot be
            read.
        select: Returns the options that read the dataset of that name.
    """

    label: str
    describe: Callable[[Source], Mapping[str, str]]
    select: Callable[[OptionsT, str], OptionsT]


@dataclass(frozen=True)
class Parts:
    """The datasets of one file, for the user to choose one.

    Attributes:
        label: What one dataset is called ("Table").
        names: Their names, in the order to show them. Never empty.
        descriptions: Name -> short text about that dataset (``"20,640 rows · 10 columns"``),
            shown next to its name. Written by the format: pages show it as is.
    """

    label: str
    names: tuple[str, ...]
    descriptions: Mapping[str, str] = field(default_factory=dict)


# eq=False: comparing two files would compare their bytes. Two are the same when their source
# has the same ``source_id``.
@dataclass(frozen=True, eq=False)
class MultipartFile:
    """A file with several datasets and the list of them: what reading another one needs.

    Attributes:
        source: The file, its bytes included.
        parts: Its datasets (``list_parts``).
    """

    source: Source
    parts: Parts

    def read_id(self, part: str) -> str:
        """Id of the read of ``part``: each dataset of a file is a read of its own."""
        return f"{self.source.source_id}/{part}"


@dataclass(frozen=True)
class FileFormat[OptionsT]:
    """One file format.

    Attributes:
        name: Name shown to the user ("CSV").
        extensions: File extensions of the format, lowercase and with the dot (".csv").
        options_type: Class of its read options, a frozen dataclass (it is part of the dataset
            id and of the cache key). No other format may use the same class.
        detect_options: Finds how to read a file from its content.
        loader: Reads a file with those options.
        parts: For formats whose files hold several datasets, how to list them and read one.
            ``None`` when a file is a single dataset.
    """

    name: str
    extensions: tuple[str, ...]
    options_type: type[OptionsT]
    detect_options: Callable[[bytes], OptionsT]
    loader: Loader[OptionsT]
    parts: PartsSpec[OptionsT] | None = None


# Every supported format. The first one whose extension matches reads the file.
FORMATS: tuple[FileFormat[Any], ...] = (
    FileFormat(
        csv_loader.FORMAT_NAME,
        (".csv",),
        CsvOptions,
        sniffing.detect_options,
        csv_loader.CsvLoader(),
    ),
    FileFormat(
        sqlite_loader.FORMAT_NAME,
        (".sqlite", ".sqlite3", ".db"),
        SqliteOptions,
        sqlite_loader.detect_options,
        sqlite_loader.SqliteLoader(),
        PartsSpec(
            sqlite_loader.PART_LABEL, sqlite_loader.describe_tables, sqlite_loader.with_table
        ),
    ),
    FileFormat(
        excel_loader.FORMAT_NAME,
        # .ods (OpenDocument) is read by the same reader, so it is offered with them.
        (".xlsx", ".xlsm", ".xlsb", ".xls", ".ods"),
        ExcelOptions,
        excel_loader.detect_options,
        excel_loader.ExcelLoader(),
        PartsSpec(excel_loader.PART_LABEL, excel_loader.describe_sheets, excel_loader.with_sheet),
    ),
    FileFormat(
        parquet_loader.FORMAT_NAME,
        (".parquet", ".pq"),
        ParquetOptions,
        parquet_loader.detect_options,
        parquet_loader.ParquetLoader(),
    ),
    FileFormat(
        feather_loader.FORMAT_NAME,
        (".feather", ".arrow"),
        FeatherOptions,
        feather_loader.detect_options,
        feather_loader.FeatherLoader(),
    ),
)


def extensions() -> tuple[str, ...]:
    """Return the extensions of every supported format, with the dot."""
    return tuple(extension for fmt in FORMATS for extension in fmt.extensions)


def format_for(name: str) -> FileFormat[Any]:
    """Return the format of the file called ``name``, chosen by its extension.

    Raises:
        ReadError: No format has that extension.
    """
    lowered = name.lower()
    for fmt in FORMATS:
        if lowered.endswith(fmt.extensions):
            return fmt
    supported = ", ".join(extensions())
    raise ReadError(f"'{name}' is not a supported file. Supported extensions: {supported}.")


def list_parts(source: Source) -> Parts | None:
    """Return the datasets in ``source`` for the user to pick one, or ``None`` if its format
    has a single dataset per file.

    Raises:
        ReadError: The extension is not supported, or the file cannot be read.
    """
    spec = format_for(source.name).parts
    if spec is None:
        return None
    descriptions = spec.describe(source)
    return Parts(spec.label, tuple(descriptions), descriptions)


def detect_options(source: Source, part: str | None = None) -> ReadOptions:
    """Find how to read ``source``: the options of its format, guessed from its content.

    Args:
        source: The file.
        part: Name of the dataset to read, one of ``list_parts(source).names``. ``None``
            reads the default one. Ignored by formats with a single dataset per file.

    Raises:
        ReadError: The extension of the file is not supported.
    """
    fmt = format_for(source.name)
    options = fmt.detect_options(source.data)
    if part is not None and fmt.parts is not None:
        options = fmt.parts.select(options, part)
    return options


def load(source: Source, options: ReadOptions) -> LoadedDataset:
    """Parse ``source`` with the loader of the format of ``options``.

    Raises:
        ReadError: The file cannot be read.
        TypeError: ``options`` is not the options class of any format (a bug, not a bad file).
    """
    return _format_of(options).loader.load(source, options)


def _format_of(options: object) -> FileFormat[Any]:
    """Return the format whose options class is the class of ``options``.

    Raises:
        TypeError: No format uses that class.
    """
    for fmt in FORMATS:
        if type(options) is fmt.options_type:
            return fmt
    raise TypeError(f"{type(options).__name__} is not the read options of any file format.")
