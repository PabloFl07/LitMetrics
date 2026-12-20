"""Read a Parquet file into a LoadedDataset.

Parquet stores typed columns and says how it was written, so there is nothing to detect:
``ParquetOptions`` is empty and only marks the format (``formats.load`` picks the loader by
the class of the options). The bytes are read by pyarrow without a copy (``pa.BufferReader``)
and converted by ``arrow_table.load_file``, which also lists the columns it had to convert.
"""

from dataclasses import dataclass

import pyarrow.parquet as pq

from litmetrics.core.io import arrow_table
from litmetrics.core.io.base import LoadedDataset, Source

# Name of the format, shown to the user.
FORMAT_NAME = "Parquet"

# Every Parquet file starts and ends with these 4 bytes.
_MAGIC = b"PAR1"
_FORMAT = arrow_table.ArrowFormat(
    FORMAT_NAME,
    "a Parquet file",
    lambda data: data.startswith(_MAGIC) and data.endswith(_MAGIC),
    pq.read_table,
)


@dataclass(frozen=True)
class ParquetOptions:
    """How a Parquet file is read. Nothing to choose: the file says it all."""


def detect_options(data: bytes) -> ParquetOptions:
    """Return the options of any Parquet file. Never raises: the loader checks the file."""
    return ParquetOptions()


class ParquetLoader:
    """``Loader`` for Parquet files."""

    def load(self, source: Source, options: ParquetOptions) -> LoadedDataset:
        """Read the whole file in ``source``.

        Raises:
            ReadError: The file is empty, is not a Parquet file, is damaged, or has no rows or
                no columns.
        """
        return arrow_table.load_file(source, _FORMAT)
