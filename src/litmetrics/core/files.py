"""File names and files the app writes: names every system accepts, named after their source,
and writes that never leave half a file behind.

Every download and every file kept on disk takes its name from here, so a character that is
not safe in one place is not safe in any.
"""

import os
import re
import tempfile
import unicodedata
from pathlib import Path, PurePath

# Characters Windows, macOS or Linux refuse in a file name: a name typed by the user, or a
# table of a database, can hold any.
_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
# Runs of anything but letters and digits: one "-" each in a slug.
_NOT_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")


def has_unsafe_chars(file_name: str) -> bool:
    """Whether ``file_name`` holds characters some systems refuse."""
    return _UNSAFE_CHARS.search(file_name) is not None


def safe_stem(typed: str, extensions: tuple[str, ...] = ()) -> str:
    """``typed`` as a file name without extension, safe on every system.

    The first of ``extensions`` (lowercase, with the dot) found at its end is dropped, so one
    typed by hand is not repeated. Unsafe characters become ``_``, and spaces around it and
    dots at its end go (Windows drops them). Empty when nothing is left: the caller has a
    default.
    """
    stem = typed.strip()
    for extension in extensions:
        if stem.casefold().endswith(extension):
            stem = stem[: -len(extension)]
            break
    return _UNSAFE_CHARS.sub("_", stem).rstrip(". ").strip()


def source_stem(source_name: str, part: str | None = None) -> str:
    """Name, without extension, of a file made from ``source_name``.

    ``part`` is the dataset of a file with several (a table of a database), added so two
    tables of one file do not download as the same file: ``shop.db`` and ``orders`` give
    ``shop_orders``. A source without a name gives ``dataset``.
    """
    stem = PurePath(source_name).stem or "dataset"
    return f"{stem}_{part}" if part else stem


def slug(name: str) -> str:
    """``name`` in lowercase letters, digits and dashes: "Mi receta" -> "mi-receta". Accents
    are dropped. Empty when ``name`` has no letter or digit."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return _NOT_ALPHANUMERIC.sub("-", plain.casefold()).strip("-")


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` in UTF-8 (its folder created if needed) through a temporary
    file in the same folder, renamed at the end: a failure never leaves half a file where a
    good one was.

    Raises:
        OSError: The file cannot be written.
    """
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=folder, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(temporary, path)
    finally:
        # Gone after the rename; left only when writing failed.
        Path(temporary).unlink(missing_ok=True)
