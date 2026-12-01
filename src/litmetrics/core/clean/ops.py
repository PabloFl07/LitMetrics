"""Operations a cleaning run applies: each one a frozen dataclass with ``apply(df) -> df``.

An operation returns a new DataFrame and never changes the one it gets (it may be the shared,
cached dataset). Its fields are plain values (text, numbers, tuples, a ``Check``), so it is
hashable, it has a stable JSON form (``to_json``) and that JSON is what the chained checkpoint
keys of the engine are made of: the same operations on the same dataset give the same key.

Values that depend on the data (a median, a bound) are computed by the detector and stored in
the operation, so replaying the operations gives exactly the same dataset.

``columns()`` names the columns an operation changes, so the engine recomputes only their
statistics; an operation with ``drops_rows`` changes every column.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from litmetrics.core.clean import values as vals

# A value an operation stores: numbers, text, booleans, dates as ISO text, or missing.
type Scalar = float | int | str | bool | None

# Comparison operators of a ``Check`` against a value or another column.
COMPARISONS = (">", ">=", "<", "<=", "==", "!=")
# Every operator of a ``Check``. ``between`` takes (low, high), both included; ``in`` /
# ``not_in`` a tuple of values; ``pattern`` a regular expression the whole text must match.
CHECK_OPS = (*COMPARISONS, "between", "in", "not_in", "pattern")
# Those that look for whole values: on text, a column rule ignores the case.
EQUALITY_OPS = ("==", "!=", "in", "not_in")


def _as_column_type(column: pd.Series, value: Scalar) -> Any:
    """A stored value in the type of ``column``: ISO text becomes a date in date columns."""
    if value is not None and vals.is_date(column):
        return pd.Timestamp(value)
    return value


def _replace(df: pd.DataFrame, name: str, column: pd.Series) -> pd.DataFrame:
    """A new frame with ``column`` in place of ``df[name]``. ``df`` is not changed.

    Shallow copy: with copy-on-write the other columns are shared, not copied, which is what
    keeps a checkpoint per step cheap in memory.
    """
    out = df.copy(deep=False)
    out[name] = column
    return out


def _keep_rows(df: pd.DataFrame, keep: pd.Series | np.ndarray) -> pd.DataFrame:
    mask = keep.to_numpy() if isinstance(keep, pd.Series) else keep
    if mask.all():
        return df
    return df[mask].reset_index(drop=True)


def _blank(column: pd.Series, bad: pd.Series) -> pd.Series:
    """``column`` missing where ``bad``.

    Integers stay integers: numpy ones become nullable (``Int64``, ``UInt8``...), which hold
    missing values, instead of floats. A postcode stays 15001, not 15001.0, so a column rule
    with a pattern still reads it as written, and ids above 2**53 keep every digit.
    """
    if isinstance(column.dtype, np.dtype) and ptypes.is_integer_dtype(column):
        column = column.astype(column.dtype.name.capitalize().replace("Ui", "UI"))
    return column.mask(bad)


def _holding(column: pd.Series, *values: Any) -> pd.Series:
    """``column`` in a type that can hold ``values``, as numpy integers would on their own.

    An integer column becomes a float one (nullable stays nullable) when one of them is not a
    whole number. A nullable one becomes ``Int64`` when one is out of its range (300 in
    ``UInt8``), or ``Float64`` when that cannot hold them all either. Values may be None
    (ignored), numbers or a Series (a column rule's bound).
    """
    if not ptypes.is_integer_dtype(column):
        return column
    nullable = not isinstance(column.dtype, np.dtype)
    limits: list[Any] = []
    for value in values:
        if isinstance(value, pd.Series):
            whole = ptypes.is_integer_dtype(value) or ptypes.is_bool_dtype(value)
            limits += [value.min(), value.max()] if whole and value.notna().any() else []
        else:
            whole = value is None or float(value).is_integer()
            limits += [value] if whole and value is not None else []
        if not whole:
            return column.astype("Float64" if nullable else "float64")
    if not nullable or _fits(column.dtype.numpy_dtype, limits):
        return column
    present = [column.min(), column.max()] if column.notna().any() else []
    return column.astype("Int64" if _fits(np.dtype("int64"), limits + present) else "Float64")


def _fits(dtype: np.dtype, values: list[Any]) -> bool:
    """Whether an integer ``dtype`` can hold all of these whole numbers."""
    info = np.iinfo(dtype)
    return all(info.min <= int(value) <= info.max for value in values)


@dataclass(frozen=True)
class Check:
    """A condition every value of ``column`` must meet: ``fecha_baja >= fecha_alta``.

    Compared with ``value``, or with column ``other`` when it is set (a rule between columns).
    Missing values never break a check: whether a value may be missing is another question.

    A column rule (``broken``) ignores the case of text in ``EQUALITY_OPS``: "VIGO" meets
    ``city == Vigo``. Accents and punctuation count, and so does the case in ``pattern``. The
    condition of a general rule on each value (``holds``) compares text as written.

    Attributes:
        column: The column checked.
        op: One of ``CHECK_OPS``.
        value: What it is compared with: a number, a date as ISO text, a tuple for
            ``between`` (low, high) and ``in`` / ``not_in``, a regular expression for
            ``pattern``. None when ``other`` is set.
        other: Column compared with, for a rule between two columns (comparisons only).
    """

    column: str
    op: str
    value: Scalar | tuple[Scalar, ...] = None
    other: str | None = None

    @property
    def text(self) -> str:
        """The check as the user would write it: ``edad between 0 120``."""
        if self.other is not None:
            return f"{self.column} {self.op} {self.other}"
        value = self.value
        if isinstance(value, tuple):
            shown = " ".join(str(v) for v in value) if self.op == "between" else str(list(value))
        else:
            shown = str(value)
        return f"{self.column} {self.op} {shown}"

    @property
    def clippable(self) -> bool:
        """Whether a breaking value has a nearest allowed value (a bound to move it to)."""
        return self.op in (">", ">=", "<", "<=", "between")

    @property
    def texts(self) -> frozenset[str]:
        """The texts an equality check looks for, casefolded; empty for any other check."""
        if self.other is not None or self.op not in EQUALITY_OPS:
            return frozenset()
        values = self.value if isinstance(self.value, tuple) else (self.value,)
        return frozenset(v.casefold() for v in values if isinstance(v, str))

    def broken(self, df: pd.DataFrame) -> pd.Series:
        """True on the rows whose value breaks the check (never on missing values)."""
        column = df[self.column]
        if self.other is not None:
            other = df[self.other]
            ok = _compare(column, self.op, other)
            present = column.notna() & other.notna()
        else:
            if self.op in EQUALITY_OPS and vals.is_text(column):  # on the distinct texts (R-P5)
                texts = self.texts
                found = vals.spread(
                    column, lambda u: u.str.casefold().isin(texts).astype("boolean")
                )
                ok = found if self.op in ("==", "in") else ~found
            else:
                ok = self._holds(column)
            present = column.notna()
        return present & ~ok.fillna(True).astype(bool)

    def holds(self, df: pd.DataFrame) -> pd.Series:
        """True on the rows whose value meets the check (never on missing values).

        Only for a check against a value: what a ruleset rule on each value tests.
        """
        column = df[self.column]
        return column.notna() & self._holds(column).fillna(False).astype(bool)

    def _holds(self, column: pd.Series) -> pd.Series:
        if self.op in COMPARISONS:
            return _compare(column, self.op, _as_column_type(column, self.value))
        if self.op == "between":
            low, high = (_as_column_type(column, v) for v in self.value)  # type: ignore[union-attr]
            return column.between(low, high)
        if self.op in ("in", "not_in"):
            listed = [_as_column_type(column, v) for v in self.value]  # type: ignore[union-attr]
            if vals.is_text(column):  # on the distinct texts (R-P5)
                inside = vals.spread(column, lambda u: u.isin(listed).astype("boolean"))
            else:
                inside = column.isin(listed)
            return inside if self.op == "in" else ~inside
        # pattern: on the distinct texts (R-P5), the same answer for every row of a value.
        pattern = str(self.value)
        text = column if vals.is_text(column) else column.astype("str")
        return vals.spread(text, lambda u: u.str.fullmatch(pattern).astype("boolean"))

    def bounds(self, df: pd.DataFrame) -> tuple[Any, Any]:
        """The (low, high) a breaking value is clipped to; one of them may be None."""
        column = df[self.column]
        if self.op == "between":
            low, high = self.value  # type: ignore[misc]
            return _as_column_type(column, low), _as_column_type(column, high)
        other = self.other
        bound = df[other] if other is not None else _as_column_type(column, self.value)  # type: ignore[arg-type]
        return (bound, None) if self.op in (">", ">=") else (None, bound)


def _compare(column: pd.Series, op: str, other: Any) -> pd.Series:
    match op:
        case ">":
            return column > other
        case ">=":
            return column >= other
        case "<":
            return column < other
        case "<=":
            return column <= other
        case "==":
            return column == other
        case _:
            return column != other


class Op:
    """Base of the operations: ``apply``, the columns changed and the JSON form."""

    registry: ClassVar[dict[str, type[Op]]] = {}
    # True when the operation removes rows: every column's statistics change.
    drops_rows: ClassVar[bool] = False
    # True when the operation may make values missing (how the page says what it did).
    makes_missing: ClassVar[bool] = False

    def __init_subclass__(cls) -> None:
        Op.registry[cls.__name__] = cls

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover (abstract)
        raise NotImplementedError

    def rows(self, df: pd.DataFrame) -> pd.Series:  # pragma: no cover (abstract)
        """True on the rows the operation changes or drops. Only operations on the values of
        one column have it: those a ruleset rule on each value can narrow (``Where``)."""
        raise NotImplementedError

    def columns(self) -> tuple[str, ...]:
        """Columns whose values change (after the operation, for a rename)."""
        column = getattr(self, "column", None)
        return (column,) if column is not None else ()

    def to_json(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)  # type: ignore[call-overload]
        return {"op": type(self).__name__, **data}

    def digest(self) -> str:
        """A stable hash of the operation: part of the checkpoint key of the step it is."""
        text = json.dumps(self.to_json(), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def from_json(data: dict[str, Any]) -> Op:
    """The operation written by ``Op.to_json``. Lists come back as tuples (hashable).

    Raises:
        KeyError: ``data["op"]`` is not a known operation.
    """
    cls = Op.registry[data["op"]]
    if cls is Where:
        return Where(
            from_json(data["inner"]), Check(**{k: _tuples(v) for k, v in data["check"].items()})
        )
    fields = {f.name: f.type for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    kwargs = {}
    for name, value in data.items():
        if name == "op":
            continue
        if fields.get(name) is Check and isinstance(value, dict):
            value = Check(**{k: _tuples(v) for k, v in value.items()})
        kwargs[name] = _tuples(value)
    return cls(**kwargs)


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


# ---------------------------------------------------------------------------------------------
# Columns


@dataclass(frozen=True)
class DropColumns(Op):
    names: tuple[str, ...]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=[c for c in self.names if c in df.columns])


@dataclass(frozen=True)
class RenameColumns(Op):
    pairs: tuple[tuple[str, str], ...]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.rename(columns=dict(self.pairs))

    def columns(self) -> tuple[str, ...]:
        return tuple(new for _, new in self.pairs)


# ---------------------------------------------------------------------------------------------
# Text (on distinct values: ``values.map_text``)


@dataclass(frozen=True)
class StripText(Op):
    """Remove spaces at both ends and collapse repeated spaces inside."""

    column: str

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        stripped = vals.map_text(
            df[self.column], lambda u: u.str.strip().str.replace(r"\s+", " ", regex=True)
        )
        return _replace(df, self.column, stripped)


@dataclass(frozen=True)
class MapValues(Op):
    """Replace whole values: ``(old, new)`` pairs; ``new`` None makes the value missing."""

    column: str
    pairs: tuple[tuple[str, str | None], ...]

    @property
    def makes_missing(self) -> bool:  # type: ignore[override]
        return any(new is None for _, new in self.pairs)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        mapping = dict(self.pairs)
        mapped = vals.map_text(
            df[self.column], lambda u: u.map(lambda v: mapping.get(v, v)).astype("str")
        )
        return _replace(df, self.column, mapped)

    def rows(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column].isin([old for old, _ in self.pairs])


@dataclass(frozen=True)
class ToBoolean(Op):
    """Text to ``boolean``: ``true`` / ``false`` words (casefolded), anything else missing."""

    column: str
    true: tuple[str, ...]
    false: tuple[str, ...]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        def convert(uniques: pd.Series) -> pd.Series:
            folded = uniques.str.strip().str.casefold()
            out = pd.Series(pd.NA, index=uniques.index, dtype="boolean")
            out[folded.isin(self.true)] = True
            out[folded.isin(self.false)] = False
            return out

        return _replace(df, self.column, vals.spread(df[self.column], convert))


@dataclass(frozen=True)
class ToNumber(Op):
    """Text to number after removing the characters in ``remove`` ("10 %" -> 10).

    Values that are not numbers then become missing.
    """

    column: str
    remove: str = ""
    makes_missing: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        remove = self.remove

        def convert(uniques: pd.Series) -> pd.Series:
            text = uniques
            for char in remove:
                text = text.str.replace(char, "", regex=False)
            return pd.to_numeric(text.str.strip(), errors="coerce").astype("Float64")

        numbers = vals.spread(df[self.column], convert).astype("float64")
        return _replace(df, self.column, numbers)


# ---------------------------------------------------------------------------------------------
# Values


@dataclass(frozen=True)
class SetMissing(Op):
    """Make these exact values missing (sentinels: 999, "1899-12-31")."""

    column: str
    values: tuple[Scalar, ...]
    makes_missing: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        bad = self.rows(df)
        if not bad.any():
            return df
        return _replace(df, self.column, _blank(df[self.column], bad))

    def rows(self, df: pd.DataFrame) -> pd.Series:
        column = df[self.column]
        return column.isin([_as_column_type(column, v) for v in self.values])


@dataclass(frozen=True)
class SetMissingOutside(Op):
    """Make missing the values outside [``low``, ``high``] (either may be None: open)."""

    column: str
    low: Scalar = None
    high: Scalar = None
    makes_missing: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        column = df[self.column]
        bad = _outside(column, self.low, self.high)
        if not bad.any():
            return df
        return _replace(df, self.column, _blank(column, bad))

    def rows(self, df: pd.DataFrame) -> pd.Series:
        return _outside(df[self.column], self.low, self.high)


def _outside(column: pd.Series, low: Scalar, high: Scalar) -> pd.Series:
    bad = pd.Series(False, index=column.index)
    if low is not None:
        bad |= (column < _as_column_type(column, low)).fillna(False)
    if high is not None:
        bad |= (column > _as_column_type(column, high)).fillna(False)
    return bad


@dataclass(frozen=True)
class Clip(Op):
    """Move values outside [``low``, ``high``] to the nearest bound (winsorize)."""

    column: str
    low: float | None = None
    high: float | None = None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        column = _holding(df[self.column], self.low, self.high)
        return _replace(df, self.column, column.clip(self.low, self.high))

    def rows(self, df: pd.DataFrame) -> pd.Series:
        return _outside(df[self.column], self.low, self.high)


@dataclass(frozen=True)
class DropRowsOutside(Op):
    """Drop the rows whose value of ``column`` is outside [``low``, ``high``]."""

    column: str
    low: Scalar = None
    high: Scalar = None
    drops_rows: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return _keep_rows(df, ~self.rows(df))

    def rows(self, df: pd.DataFrame) -> pd.Series:
        return _outside(df[self.column], self.low, self.high)


@dataclass(frozen=True)
class DropRowsIn(Op):
    """Drop the rows whose value of ``column`` is one of ``values`` (rare categories)."""

    column: str
    values: tuple[Scalar, ...]
    drops_rows: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return _keep_rows(df, ~self.rows(df))

    def rows(self, df: pd.DataFrame) -> pd.Series:
        column = df[self.column]
        return column.isin([_as_column_type(column, v) for v in self.values])


@dataclass(frozen=True)
class FillValue(Op):
    """Fill the missing values with one value computed when the run was made (a median)."""

    column: str
    value: Scalar

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        column = df[self.column]
        value = _as_column_type(column, self.value)
        if vals.is_category(column) and value not in column.cat.categories:
            column = column.cat.add_categories([value])
        elif vals.is_number(column) and column.hasnans:
            column = _holding(column, value)
        return _replace(df, self.column, column.fillna(value))


@dataclass(frozen=True)
class DropRowsMissing(Op):
    """Drop the rows where ``column`` is missing."""

    column: str
    drops_rows: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return _keep_rows(df, df[self.column].notna())


@dataclass(frozen=True)
class DropDuplicates(Op):
    """Drop the rows equal to an earlier one, ignoring case and spaces in text."""

    drops_rows: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return _keep_rows(df, ~duplicated_rows(df))


def duplicated_rows(df: pd.DataFrame) -> np.ndarray:
    """True on each row equal to an earlier one, ignoring case and spaces in text.

    Compared on integer codes per column (``values.normalized_codes``), not on the values, in
    two passes: rows equal on the cheap columns (all but text with many distinct values) are
    the only candidates, since comparing fewer columns can only find more duplicates. The
    costly normalization of a text column of 1 M distinct values then runs on a few rows.
    """
    if df.shape[1] == 0 or df.empty:
        return np.zeros(len(df), dtype=bool)
    cheap = [n for n in df.columns if not _costly_text(df[n])]
    if len(cheap) == df.shape[1] or not cheap:
        return _duplicated_codes(df).to_numpy()
    candidates = _duplicated_codes(df[cheap], keep=False).to_numpy()
    out = np.zeros(len(df), dtype=bool)
    if candidates.any():
        positions = np.flatnonzero(candidates)
        out[positions] = _duplicated_codes(df.iloc[positions]).to_numpy()
    return out


def _costly_text(column: pd.Series) -> bool:
    """A text column not stored as categories: its distinct values may be as many as its rows."""
    return vals.is_text(column) and not vals.is_category(column)


def _duplicated_codes(df: pd.DataFrame, keep: str | bool = "first") -> pd.Series:
    codes = pd.DataFrame({i: vals.normalized_codes(df[n]) for i, n in enumerate(df.columns)})
    return codes.duplicated(keep=keep)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------
# Domain rules (a ``Check`` the user wrote for this dataset)


@dataclass(frozen=True)
class SetMissingWhere(Op):
    """Make ``check.column`` missing on the rows that break ``check``."""

    check: Check
    makes_missing: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        bad = self.check.broken(df)
        if not bad.any():
            return df
        return _replace(df, self.check.column, _blank(df[self.check.column], bad))

    def columns(self) -> tuple[str, ...]:
        return (self.check.column,)


@dataclass(frozen=True)
class DropRowsWhere(Op):
    """Drop the rows that break ``check``."""

    check: Check
    drops_rows: ClassVar[bool] = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return _keep_rows(df, ~self.check.broken(df))


@dataclass(frozen=True)
class ClipWhere(Op):
    """Move each value that breaks ``check`` to the bound it breaks (a value or a column)."""

    check: Check

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        bad = self.check.broken(df)
        if not bad.any():
            return df
        low, high = self.check.bounds(df)
        column = df[self.check.column]
        if vals.is_number(column):
            column = _holding(column, low, high)
        clipped = column
        if low is not None:
            clipped = clipped.mask(bad & (column < low).fillna(False), low)
        if high is not None:
            clipped = clipped.mask(bad & (column > high).fillna(False), high)
        return _replace(df, self.check.column, clipped)

    def columns(self) -> tuple[str, ...]:
        return (self.check.column,)


# ---------------------------------------------------------------------------------------------
# Ruleset rules on each value


@dataclass(frozen=True)
class Where(Op):
    """``inner`` only on the rows where ``check`` holds: a ruleset rule on each value
    ("outliers whose value > 1000: drop their rows"). The other rows are left as they are.

    ``inner`` is an operation on the values of one column with ``rows`` (the operation of a
    finding); ``check`` is on that column.
    """

    inner: Op
    check: Check

    @property
    def drops_rows(self) -> bool:  # type: ignore[override]
        return self.inner.drops_rows

    @property
    def makes_missing(self) -> bool:  # type: ignore[override]
        return self.inner.makes_missing

    def rows(self, df: pd.DataFrame) -> pd.Series:
        return self.inner.rows(df) & self.check.holds(df)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        chosen = self.rows(df)
        if not chosen.any():
            return df
        if self.inner.drops_rows:
            return _keep_rows(df, ~chosen)
        name = self.check.column
        old, new = df[name], self.inner.apply(df)[name]
        if isinstance(old.dtype, pd.CategoricalDtype) and isinstance(
            new.dtype, pd.CategoricalDtype
        ):
            # The inner operation may drop or add categories: both sides keep all of them.
            union = old.cat.categories.union(new.cat.categories)
            old, new = old.cat.set_categories(union), new.cat.set_categories(union)
        elif old.dtype != new.dtype:
            old = old.astype(new.dtype)  # Int64 to hold missing values, or floats for a bound
        return _replace(df, name, new.where(chosen, old))

    def columns(self) -> tuple[str, ...]:
        return self.inner.columns()

    def to_json(self) -> dict[str, Any]:
        return {
            "op": "Where",
            "inner": self.inner.to_json(),
            "check": dataclasses.asdict(self.check),
        }
