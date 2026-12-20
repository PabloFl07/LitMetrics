"""Column rules (domain rules): what the user knows about a dataset (``edad between 0 120``).

A column rule is an ``ops.Check`` on one column or between two (``fecha_baja >= fecha_alta``).
Unlike general rules they name columns: they are saved in the ``column_rules`` of a ruleset
(``ruleset.py``), and a ruleset used on another dataset keeps only those that dataset can check
(``applicable``). The engine checks them in their own stage, just before outliers, on the data
as the stages before left it: a rule is written for the columns as Types leaves them
(``Cleaner.rules_frame``), true/false or numbers where the file had text. Values that
break one are made missing unless the user picks another action for that rule (drop the rows,
move the value to the limit, or only report). Text is compared without its case, except in
``pattern`` (``ops.Check``).
"""

import math
import re
from collections.abc import Iterable
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

from litmetrics.core import values as vals
from litmetrics.core.clean.ops import CHECK_OPS, COMPARISONS, Check, Scalar
from litmetrics.core.quality import FALSE_WORDS, TRUE_WORDS

# Keys of a column rule in its JSON form.
_KEYS = ("column", "op", "value", "other")


class DomainError(ValueError):
    """A domain rule that cannot be checked. The message is shown as is."""


def check_of(data: dict[str, Any]) -> Check:
    """A column rule from its dict form (``to_dict``), whoever wrote it: a file, the editor.

    Raises:
        DomainError: An unknown key or operator, no column, or a value of the wrong shape.
    """
    if unknown := set(data) - set(_KEYS):
        raise DomainError(f"unknown keys {', '.join(sorted(unknown))}.")
    if "column" not in data:
        raise DomainError("missing column.")
    other = data.get("other")
    for key in ("column", "other"):
        if data.get(key) is not None and not (isinstance(data[key], str) and data[key]):
            raise DomainError(f"{key} must be the name of a column.")
    op = data.get("op")
    if other is not None:
        if op in CHECK_OPS and op not in COMPARISONS:
            raise DomainError(f"'{op}' cannot compare two columns; use {', '.join(COMPARISONS)}.")
        check_operator(op)
        return Check(data["column"], op, None, other)
    return Check(data["column"], op, check_value(op, data.get("value")))


def check_operator(op: Any) -> None:
    """Raise ``DomainError`` if ``op`` is not an operator of a rule (``CHECK_OPS``)."""
    if op not in CHECK_OPS:
        raise DomainError(f"Unknown operator '{op}' ({', '.join(CHECK_OPS)}).")


def check_value(op: Any, value: Any) -> Scalar | tuple[Scalar, ...]:
    """``value`` as ``Check`` holds it for operator ``op``: lists become tuples.

    Also the value of a ruleset condition on each value of a finding, which is no column rule.

    Raises:
        DomainError: An unknown operator, a value of the wrong shape for it, one no value can
            meet (an empty list, a range upside down, NaN) or a pattern that is not a regular
            expression.
    """
    check_operator(op)
    value = tuple(value) if isinstance(value, list) else value
    if op == "between" and not (isinstance(value, tuple) and len(value) == 2):
        raise DomainError("'between' needs two values: [low, high].")
    if op in ("in", "not_in") and not (isinstance(value, tuple) and value):
        raise DomainError(f"'{op}' needs a list with at least one value.")
    values = value if isinstance(value, tuple) else (value,)
    if any(isinstance(v, float) and not math.isfinite(v) for v in values):
        raise DomainError(f"'{op}' needs finite numbers.")
    if op == "between" and _upside_down(*values):
        low, high = map(_shown, values)
        raise DomainError(f"'between' takes the lowest value first: {high}, {low}.")
    if op == "pattern":
        _check_pattern(value)
    return value


def _upside_down(low: Any, high: Any) -> bool:
    """Whether ``low`` is over ``high``: two numbers, or two dates as text."""
    if isinstance(low, str) and isinstance(high, str):
        try:
            return pd.Timestamp(low) > pd.Timestamp(high)
        except ValueError:  # not dates: ``problems`` says it for the column
            return False
    return isinstance(low, int | float) and isinstance(high, int | float) and low > high


def _check_pattern(pattern: Any) -> None:
    if not isinstance(pattern, str):
        raise DomainError("pattern needs a regular expression as text.")
    try:
        re.compile(pattern)
    except re.error as error:
        raise DomainError(f"'{pattern}' is not a valid pattern ({error}).") from error


def to_dict(check: Check) -> dict[str, Any]:
    """``check`` in its JSON form (an item of a ruleset's ``column_rules``)."""
    out: dict[str, Any] = {"column": check.column, "op": check.op}
    if check.other is not None:
        out["other"] = check.other
    else:
        out["value"] = list(check.value) if isinstance(check.value, tuple) else check.value
    return out


def problems(check: Check, df: pd.DataFrame) -> list[str]:
    """Why ``check`` cannot be checked on ``df``: missing columns, mismatched types. [] if ok."""
    found = []
    for name in (check.column, check.other):
        if name is not None and name not in df.columns:
            found.append(f"'{name}' is not a column of this dataset.")
    if found:
        return found
    column = df[check.column]
    if check.other is not None:
        other = df[check.other]
        same = (vals.is_number(column) and vals.is_number(other)) or (
            vals.is_date(column) and vals.is_date(other)
        )
        if not same:
            found.append(f"'{check.column}' and '{check.other}' are not both numbers or dates.")
    elif check.op in (*COMPARISONS[:4], "between") and not (
        vals.is_number(column) or vals.is_date(column)
    ):
        found.append(f"'{check.column}' is not a number or a date: '{check.op}' needs one.")
    elif check.op == "pattern" and not (vals.is_text(column) or ptypes.is_integer_dtype(column)):
        # Whole numbers are written as read (a postcode); 5.0 is not the "5" of the file.
        found.append(f"'{check.column}' is not text or whole numbers: 'pattern' needs them.")
    elif check.op != "pattern" and (wrong := _value_problem(check, column)):
        found.append(wrong)
    return found


def _value_problem(check: Check, column: pd.Series) -> str | None:
    """Why the values of ``check`` do not fit ``column`` (true or false for a true/false
    column, a number for a number column, an ISO date for a date column, text for a text
    column), or None. A rule written for another dataset may not fit, nor one written for
    what Types made of the column once the user leaves the column as it is: no text equals
    ``True`` or 5, so every value would break it."""
    values = check.value if isinstance(check.value, tuple) else (check.value,)
    if ptypes.is_bool_dtype(column):
        if not all(isinstance(v, bool) for v in values):
            return f"'{check.column}' holds true/false: '{check.op}' needs true or false."
    elif vals.is_number(column):
        if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
            return f"'{check.column}' holds numbers: '{check.op}' needs numbers."
    elif vals.is_date(column):
        for value in values:
            try:
                pd.Timestamp(str(value))
            except ValueError:
                return f"'{check.column}' holds dates: '{value}' is not one (use 2024-12-31)."
    elif vals.is_text(column) and not all(isinstance(v, str) for v in values):
        return f"'{check.column}' holds text: '{check.op}' needs text."
    return None


def applicable(
    checks: Iterable[Check], df: pd.DataFrame
) -> tuple[tuple[Check, ...], tuple[str, ...]]:
    """The rules of ``checks`` that ``df`` can check, and why each other one is left out.

    Returns:
        (rules kept in their order, one message per rule left out naming it and the reason).
    """
    kept, left_out = [], []
    for check in checks:
        if found := problems(check, df):
            left_out.append(f"{describe(check)}: {' '.join(found)}")
        else:
            kept.append(check)
    return tuple(kept), tuple(left_out)


def describe(check: Check) -> str:
    """``check`` in one line, as the user wrote it: "edad between 0, 120"."""
    fields = check_fields(check)
    target = fields["other"] if check.other is not None else fields["value"]
    return f"{check.column} {check.op} {target}"


# What the user types in a table of rules: one row per rule, the value as text.


def check_from_text(
    column: str, op: str, value: str | None, other: str | None, df: pd.DataFrame
) -> Check:
    """The rule of one row of the editor: the value as typed, read for the column's type.

    ``between`` takes "low, high"; ``in`` / ``not_in`` a list separated by commas; ``pattern``
    the text as is. Numbers are read in number columns; dates stay ISO text (read when
    checked). With ``other`` (a column) the value is ignored.

    Raises:
        DomainError: The row is incomplete, a value does not fit, or ``problems`` finds one.
    """
    if not column or not op:
        raise DomainError("Pick a column and an operator.")
    other = other or None
    text = (value or "").strip()
    if other is None and not text:
        raise DomainError(f"'{column} {op}' needs a value or another column.")
    parsed: Any = None
    if other is None and column in df.columns:
        read = _reader(df[column], op)
        if op == "between":
            parts = [p.strip() for p in text.split(",")]
            if len(parts) != 2:
                raise DomainError("'between' takes two values: low, high.")
            parsed = tuple(read(p) for p in parts)
        elif op in ("in", "not_in"):
            parsed = tuple(read(p.strip()) for p in text.split(",") if p.strip())
        else:
            parsed = read(text)
    check = check_of({"column": column, "op": op, "value": parsed, "other": other})
    if found := problems(check, df):
        raise DomainError(" ".join(found))
    return check


def _reader(column: pd.Series, op: str) -> Any:
    """How to read one typed value for ``column``: a number, an ISO date or text."""
    if op == "pattern":
        return str

    def read(text: str) -> Any:
        if ptypes.is_bool_dtype(column):
            folded = text.strip().casefold()
            if folded not in TRUE_WORDS + FALSE_WORDS:
                raise DomainError(f"'{text}' is not true or false.") from None
            return folded in TRUE_WORDS
        if vals.is_number(column):
            try:
                return float(text)
            except ValueError:
                raise DomainError(f"'{text}' is not a number.") from None
        if vals.is_date(column):
            try:
                return pd.Timestamp(text).strftime("%Y-%m-%d")
            except ValueError:
                raise DomainError(f"'{text}' is not a date (use 2024-12-31).") from None
        return text

    return read


def check_fields(check: Check) -> dict[str, Any]:
    """The row of the editor for ``check``: column, op, value as text, other."""
    value = check.value
    if isinstance(value, tuple):
        shown = ", ".join(_shown(v) for v in value)
    else:
        shown = "" if value is None else _shown(value)
    return {"column": check.column, "op": check.op, "value": shown, "other": check.other}


def _shown(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)
