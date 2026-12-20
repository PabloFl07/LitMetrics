"""Datasets kept in memory after reading them, so the user can go back to one without the file.

``DatasetLibrary`` is a store of the last datasets read, least recently used dropped first.
Unlike a hidden function cache, it can list what it holds and forget one dataset or all of
them, which is what the user manages from the app (``ui/cache.py`` keeps one library shared by
every session).
"""

from dataclasses import dataclass
from datetime import datetime

from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.io.formats import MultipartFile
from litmetrics.core.schema import Schema
from litmetrics.core.store import BoundedStore


@dataclass(frozen=True, eq=False)
class LibraryEntry:
    """A dataset kept in the library.

    Attributes:
        dataset_id: Content id of the dataset (``compute_dataset_id``).
        dataset: The dataset, typed. Shared: never modify it.
        schema: Semantic types of its columns.
        part: Dataset of a file with several (a table of a database), or None.
        loaded_at: When it was read.
        memory_bytes: Memory its DataFrame takes (``memory_usage(deep=True)``), measured
            once by ``create``: deep counts the text of object columns, value by value.
        file: For a dataset of a file with several, that file (its bytes included) and its
            datasets, so opening the dataset again can offer the others; None when not kept.
            The datasets of one file share the same objects: the bytes are kept once.
    """

    dataset_id: str
    dataset: LoadedDataset
    schema: Schema
    part: str | None
    loaded_at: datetime
    memory_bytes: int
    file: MultipartFile | None = None

    @classmethod
    def create(
        cls,
        dataset_id: str,
        dataset: LoadedDataset,
        schema: Schema,
        part: str | None,
        loaded_at: datetime,
        file: MultipartFile | None = None,
    ) -> LibraryEntry:
        """Entry for ``dataset``, with the memory it takes measured now."""
        memory = int(dataset.df.memory_usage(deep=True).sum())
        return cls(dataset_id, dataset, schema, part, loaded_at, memory, file)

    @property
    def label(self) -> str:
        """Name shown to the user: the file name, and the dataset of the file if it has several."""
        name = self.dataset.name
        return name if self.part is None else f"{name} / {self.part}"


class DatasetLibrary:
    """The last ``max_entries`` datasets read, most recently used first.

    Args:
        max_entries: Datasets kept at most. Adding one more drops the least recently used.

    Raises:
        ValueError: ``max_entries`` is lower than 1.
    """

    def __init__(self, max_entries: int) -> None:
        self._entries: BoundedStore[str, LibraryEntry] = BoundedStore(max_entries)

    def get(self, dataset_id: str) -> LibraryEntry | None:
        """The entry of ``dataset_id``, marked as just used, or None if it is not kept."""
        return self._entries.get(dataset_id)

    def put(self, entry: LibraryEntry) -> None:
        """Keep ``entry`` (replacing one with the same id) and drop the oldest if over the limit."""
        self._entries.put(entry.dataset_id, entry)

    def entries(self) -> tuple[LibraryEntry, ...]:
        """Every entry, most recently used first."""
        return self._entries.values()

    def total_bytes(self) -> int:
        """Memory taken by every entry: its DataFrame, plus each file kept counted once.

        A file is kept by every dataset read from it (``LibraryEntry.file``), as one object:
        it is freed when the last of them is dropped.
        """
        entries = self.entries()
        # By identity: the same upload is one object; another upload is another copy.
        files = {id(e.file.source): len(e.file.source.data) for e in entries if e.file}
        return sum(entry.memory_bytes for entry in entries) + sum(files.values())

    def remove(self, dataset_id: str) -> bool:
        """Forget ``dataset_id``. Return whether it was kept."""
        return self._entries.remove(dataset_id)

    def clear(self) -> None:
        """Forget every dataset."""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
