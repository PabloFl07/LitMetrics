"""Where the active dataset is read from: the upload, the reads done or failed, and the open
file with several datasets.
"""

import streamlit as st

from litmetrics.core.io.formats import MultipartFile
from litmetrics.ui.state.slots import Slot

# Key of the sidebar selector of the dataset of a file with several (a table). Set to the
# active one before every draw (``sync_part_switcher``).
PART_SWITCHER_WIDGET = "part_switcher"
# Id of the last upload of the Load page that was processed (Streamlit's ``file_id``), so the
# file still in the uploader is not read again on reruns.
_UPLOAD_ID: Slot[str | None] = Slot("upload_id", None)
# Id of the last read that was done (an upload, or the upload plus the part read for files with
# several datasets), to skip it on later reruns.
_SOURCE_ID: Slot[str | None] = Slot("source_id", None)
# Reads that could not be done: read id -> message. One per read, so two failed reads (a broken
# upload and an empty table) do not overwrite each other and both stay unread.
_READ_ERROR: Slot[dict[str, str]] = Slot("read_error", {})
# The active file with several datasets. Its bytes stay in the session so another dataset can be
# read after the uploader forgot the file (it does when the user visits another page).
_MULTIPART: Slot[MultipartFile | None] = Slot("multipart", None)
# Dataset of that file picked by the user (None: the first one).
_PART: Slot[str | None] = Slot("part", None)
# Datasets of that file read in this session: dataset id -> name of the part. Tells which part
# the active dataset is, even with another version of a file of the same name in memory.
_PART_IDS: Slot[dict[str | None, str]] = Slot("part_ids", {})


# Uploads and reads


def upload_changed(upload_id: str) -> bool:
    """Whether upload ``upload_id`` (the file in the uploader) was not processed yet.

    Kept apart from the reads (``source_changed``): reading a table, or opening a dataset
    from memory, must not make the file still in the uploader look new and be read again.
    """
    return _UPLOAD_ID.get() != upload_id


def mark_upload(upload_id: str) -> None:
    """Record that upload ``upload_id`` was processed (read, listed, or failed)."""
    _UPLOAD_ID.set(upload_id)


def mark_read(source_id: str) -> None:
    """Record read ``source_id`` as done without reading: its dataset is already active."""
    _SOURCE_ID.set(source_id)


def source_changed(source_id: str) -> bool:
    """Cheap check, done on every rerun, to know whether the file has to be read again.

    Streamlit reruns the page on every interaction while the file stays in the uploader, so
    without this check the file would be hashed and parsed again each time.
    """
    return _SOURCE_ID.get() != source_id


def get_read_error(source_id: str) -> str | None:
    """Message of the error of read ``source_id``, if reading it already failed."""
    return _READ_ERROR.get().get(source_id)


def set_read_error(source_id: str, message: str) -> None:
    """Remember that read ``source_id`` could not be done, so it is not tried again.

    Kept per read: a later failure of another read does not make this one be tried again.
    """
    _READ_ERROR.set({**_READ_ERROR.get(), source_id: message})


# File with several datasets (tables of a database)


def get_multipart() -> MultipartFile | None:
    """The active file with several datasets and its datasets, or None (``set_multipart``)."""
    return _MULTIPART.get()


def set_multipart(file: MultipartFile) -> None:
    """Keep ``file`` and its datasets, so another one can be read after leaving the page.

    The uploader forgets its file when another page is shown; without the bytes kept here,
    picking another table would need the file uploaded again. The previous choice of dataset
    is forgotten: the new file starts from its first one.
    """
    _MULTIPART.set(file)
    _PART.set(None)
    _PART_IDS.set({})


def clear_multipart() -> None:
    """Forget the file with several datasets, and its bytes (a single-dataset file replaced it)."""
    _MULTIPART.set(None)
    _PART.set(None)
    _PART_IDS.set({})


def close_multipart() -> None:
    """Close the file with several datasets on the user's request, freeing its bytes.

    Its upload is marked as processed: if the file is still in the uploader, it is not listed
    and read again (which would open it back). The active dataset, if it is one of its
    datasets, stays. The datasets read from it still keep the file in memory
    (``LibraryEntry.file``): it is freed when they leave it.
    """
    if (file := get_multipart()) is None:
        return
    mark_upload(file.source.source_id)
    clear_multipart()


def reopen_multipart(file: MultipartFile, part: str, dataset_id: str) -> None:
    """Open again ``file``, kept in memory with dataset ``dataset_id`` (its part ``part``).

    The file becomes the active file with several, with ``part`` picked. The parts already
    known stay when it is the file already open (the same upload).
    """
    current = get_multipart()
    if current is None or current.source.source_id != file.source.source_id:
        _PART_IDS.set({})
    _MULTIPART.set(file)
    _PART.set(part)
    set_part_id(part, dataset_id)


def get_part() -> str | None:
    """Dataset of the active file with several picked by the user, or None (the first one)."""
    return _PART.get()


def set_part_id(name: str, dataset_id: str) -> None:
    """Remember that part ``name`` of the active file with several is dataset ``dataset_id``."""
    _PART_IDS.set({**_PART_IDS.get(), dataset_id: name})


def part_of(dataset_id: str | None) -> str | None:
    """Part of the active file with several that is dataset ``dataset_id``, or None.

    None as well for a dataset of another file, even one with the same name: only the parts
    read from the file kept now are known (``set_part_id``).
    """
    return _PART_IDS.get().get(dataset_id)


def choose_part(name: str) -> None:
    """Pick dataset ``name`` of the active file with several, to read it on the next rerun.

    The last read is forgotten, so the dataset is read even if it was the last one read (the
    user may have switched to another dataset since): the read is a cache hit. The upload
    itself is not read again: it has its own marker (``upload_changed``).
    """
    _PART.set(name)
    _SOURCE_ID.set(None)


def sync_part_switcher(part: str) -> None:
    """Point the sidebar selector of tables at ``part``, the active one. Call it before drawing.

    The active table also changes from the Load page and from the datasets in memory.
    """
    st.session_state[PART_SWITCHER_WIDGET] = part
