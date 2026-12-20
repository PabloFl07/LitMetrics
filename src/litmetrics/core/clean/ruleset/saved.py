"""Where rulesets are kept: the ones shipped with litmetrics, and the folder of the user's."""

import re
from importlib import resources
from pathlib import Path

from litmetrics.core import files
from litmetrics.core.clean.ruleset.model import Ruleset
from litmetrics.core.clean.ruleset.reading import RulesetError, parse_ruleset
from litmetrics.core.clean.ruleset.writing import ruleset_json

# Names of the rulesets shipped with litmetrics: "litmetrics-1", "litmetrics-2"... (the file
# stems in ``_BUILT_IN``). No user file may take one, even of a number not shipped yet.
_BUILT_IN_NAME = re.compile(r"litmetrics-\d+")
# The built-in ruleset the engine uses when given none.
DEFAULT = "litmetrics-1"
# Name of the ruleset without rules, the one the Cleaning page starts with: no user file may
# take it (its file stem, "no-ruleset") either.
EMPTY = "No ruleset"
# Package folder of the rulesets shipped with litmetrics.
_BUILT_IN = "litmetrics.core.clean.rulesets"


def built_in_rulesets() -> tuple[str, ...]:
    """Names of the rulesets shipped with litmetrics, by number: ("litmetrics-1", ...)."""
    stems = (
        Path(entry.name).stem
        for entry in resources.files(_BUILT_IN).iterdir()
        if entry.name.endswith(".json")
    )
    names = [stem for stem in stems if _BUILT_IN_NAME.fullmatch(stem)]
    return tuple(sorted(names, key=lambda name: int(name.rpartition("-")[2])))


def built_in_ruleset(name: str = DEFAULT) -> Ruleset:
    """The ruleset shipped with litmetrics called ``name`` (``rulesets/<name>.json``).

    "litmetrics-1", the default, names no column. What it does not decide is decided by each
    detector's default (``detectors.py``): fix what is certainly wrong (spaces, "n/a" as
    text, duplicate rows), never outliers or dates out of range, and never fill or drop
    missing values. Its limits let rules and defaults drop at most 10 % of the rows and
    change 30 % of the cells.

    Raises:
        RulesetError: No built-in ruleset is called ``name``.
    """
    if name not in built_in_rulesets():
        raise RulesetError(f"'{name}' is not a ruleset included in litmetrics.")
    text = resources.files(_BUILT_IN).joinpath(f"{name}.json").read_text("utf-8")
    return parse_ruleset(text, f"{name}.json")


def empty_ruleset() -> Ruleset:
    """The ruleset without rules: no general rules, no column rules and no limits. Every
    finding takes its detector's default."""
    return Ruleset(EMPTY, description="No rules: every finding takes its default.")


def file_stem(name: str) -> str:
    """The file name (without ``.json``) of a ruleset called ``name``: "Mi receta" ->
    "mi-receta". Accents are dropped and anything but letters and digits becomes "-".

    Raises:
        RulesetError: Nothing is left of the name, or it is a built-in ruleset's.
    """
    stem = files.slug(name)
    if not stem:
        raise RulesetError("Give the ruleset a name with some letters or digits.")
    if _reserved(stem):
        raise RulesetError(f"'{stem}' is a ruleset included in litmetrics: pick another name.")
    return stem


def _reserved(stem: str) -> bool:
    """Whether ``stem`` is the file stem of a built-in ruleset, shipped or to come."""
    return stem == files.slug(EMPTY) or _BUILT_IN_NAME.fullmatch(stem) is not None


def ruleset_path(folder: Path, name: str) -> Path:
    """Where ``save_ruleset`` writes the ruleset called ``name`` in ``folder``.

    Raises:
        RulesetError: As ``file_stem``.
    """
    return folder / f"{file_stem(name)}.json"


def save_ruleset(ruleset: Ruleset, folder: Path, *, overwrite: bool = False) -> Path:
    """Write ``ruleset`` to ``folder`` (created if needed), as ``ruleset_path`` names it, and
    return its path.

    Raises:
        RulesetError: As ``file_stem``; also when the file cannot be written.
        FileExistsError: The file exists and ``overwrite`` is False.
    """
    path = ruleset_path(folder, ruleset.name)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    _write(ruleset, path)
    return path


def update_ruleset(ruleset: Ruleset, path: Path) -> None:
    """Write ``ruleset`` over the saved file ``path`` (a value of ``user_rulesets``), whatever
    its name: the file of the ruleset in use keeps its own, even one put there by hand.

    Raises:
        RulesetError: The file cannot be written.
    """
    _write(ruleset, path)


def _write(ruleset: Ruleset, path: Path) -> None:
    """Write ``ruleset`` to ``path`` (its folder created if needed), all of it or nothing
    (``files.write_atomic``).

    Raises:
        RulesetError: The file cannot be written.
    """
    try:
        files.write_atomic(path, ruleset_json(ruleset))
    except OSError as error:
        raise RulesetError(f"{path}: cannot be written ({error.strerror}).") from error


def load_ruleset(path: Path) -> Ruleset:
    """Read the ruleset in file ``path``.

    Raises:
        RulesetError: As ``parse_ruleset``; also when the file cannot be read.
    """
    try:
        text = path.read_text("utf-8")
    except OSError as error:
        raise RulesetError(f"{path}: cannot be read ({error.strerror}).") from error
    return parse_ruleset(text, path.name)


def user_rulesets(folder: Path) -> dict[str, Path]:
    """Ruleset files in ``folder`` (``CleanConfig.rulesets_dir``) by file stem; {} if none."""
    if not folder.is_dir():
        return {}
    return {p.stem: p for p in sorted(folder.glob("*.json")) if not _reserved(p.stem)}


def delete_ruleset(folder: Path, stem: str) -> None:
    """Delete the saved ruleset ``<stem>.json`` of ``folder`` (a key of ``user_rulesets``).
    Already gone (deleted from another tab) is not an error.

    Raises:
        RulesetError: ``stem`` is a built-in ruleset's or not a file stem (a path), or the
            file cannot be deleted.
    """
    # Any stem a file in the folder may have ("My-ruleset", put there by hand), but no path.
    if not stem or Path(stem).name != stem or stem.startswith(".") or _reserved(files.slug(stem)):
        raise RulesetError(f"'{stem}' is not a saved ruleset.")
    path = folder / f"{stem}.json"
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        raise RulesetError(f"{path}: cannot be deleted ({error.strerror}).") from error
