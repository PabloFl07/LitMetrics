"""Unit tests of ``core/files.py``: names of the files the app writes, and how it writes them."""

import pytest

from litmetrics.core import files


@pytest.mark.parametrize(
    ("source", "part", "expected"),
    [
        pytest.param("sales.csv", None, "sales", id="plain-file"),
        pytest.param("shop.db", "orders", "shop_orders", id="table-of-a-database"),
        pytest.param("report.v2.xlsx", "Sheet 1", "report.v2_Sheet 1", id="dots-in-name"),
        pytest.param("data", None, "data", id="no-extension"),
        pytest.param("", None, "dataset", id="no-name"),
    ],
)
def test_source_stem_names_the_file_and_its_part(source, part, expected):
    """A file made from a dataset is named after its source and its table.

    Case: two tables of one database download with the same name and overwrite each other, a
    name with dots loses part of it, or an empty name gives a file called ``.csv``.
    Affects: core/files.py (source_stem), used by the exports and the issues report
    How: builds the name for each case and compares it.
    """
    assert files.source_stem(source, part) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param("Mi receta nº 2", "mi-receta-no-2", id="accents-and-spaces"),
        pytest.param("  --A/B--  ", "a-b", id="punctuation-around"),
        pytest.param("日本", "", id="nothing-left"),
    ],
)
def test_slug_keeps_only_letters_digits_and_dashes(name, expected):
    """A slug is safe as a file name and stable for names written alike.

    Case: a ``/`` in a ruleset name writes outside its folder, or a name in another alphabet
    gives a file called ``.json`` instead of being refused by the caller.
    Affects: core/files.py (slug), core/clean/ruleset (file_stem)
    How: compares the slug of each name.
    """
    assert files.slug(name) == expected


def test_a_failed_write_keeps_the_file_that_was_there(tmp_path, monkeypatch):
    """Writing over a file is all or nothing, and leaves no temporary file.

    Case: the disk fills up while saving and the saved ruleset is left cut in half.
    Affects: core/files.py (write_atomic)
    How: makes the final rename fail, then reads the file and lists the folder.
    """
    path = tmp_path / "folder" / "rules.json"
    files.write_atomic(path, "old")

    def full(*_args):
        raise OSError("No space left on device")

    monkeypatch.setattr(files.os, "replace", full)
    with pytest.raises(OSError, match="No space"):
        files.write_atomic(path, "new")
    assert path.read_text("utf-8") == "old"
    assert [p.name for p in path.parent.iterdir()] == ["rules.json"]
