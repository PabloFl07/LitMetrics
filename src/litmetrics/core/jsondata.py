"""Reading JSON a user may have edited by hand: the version of a file, and values of the type
expected. Shared by the files litmetrics saves (rulesets, chart configurations).
"""

from collections.abc import Callable, Mapping
from typing import Any

# Steps that turn the data of one version into the next: version -> function.
type Migrations = Mapping[int, Callable[[dict[str, Any]], dict[str, Any]]]


def at_version(data: dict[str, Any], version: int, migrations: Migrations) -> dict[str, Any]:
    """``data`` as written by ``version`` of its format, migrated if older.

    Raises:
        ValueError: Its ``version`` is not a whole number from 1, or is newer than ``version``.
    """
    found = data.get("version")
    if not isinstance(found, int) or isinstance(found, bool) or found < 1:
        raise ValueError(f"version must be a whole number from 1, not {found!r}.")
    if found > version:
        raise ValueError(
            f"written by a newer litmetrics (version {found}; this one reads up to {version})."
        )
    while found < version:
        data = migrations[found](data)
        found += 1
    return data


def typed(value: Any, kind: type | tuple[type, ...], name: str) -> Any:
    """``value`` if it is a ``kind`` (``bool`` is never taken for a number).

    Raises:
        ValueError: It is not.
    """
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise ValueError(f"{name!r} has a wrong value: {value!r}.")
    return value


def optional(value: Any, kind: type | tuple[type, ...], name: str) -> Any:
    """``value`` if it is None or a ``kind``.

    Raises:
        ValueError: It is neither.
    """
    return None if value is None else typed(value, kind, name)


def whole(value: Any, name: str, low: int, high: int) -> int:
    """``value`` as a whole number from ``low`` to ``high``.

    Raises:
        ValueError: It is not an integer in that range.
    """
    number = typed(value, int, name)
    if not low <= number <= high:
        raise ValueError(f"{name!r} is out of range: {number}.")
    return number


def one_of(value: Any, choices: tuple[str, ...], name: str) -> str:
    """``value`` if it is one of ``choices``.

    Raises:
        ValueError: It is not.
    """
    if value not in choices:
        raise ValueError(f"{name!r} has a wrong value: {value!r}.")
    return value
