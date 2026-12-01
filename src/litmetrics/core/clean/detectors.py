"""Detectors: each looks at one state of the dataset and returns the ``Finding``s of one kind.

A finding says what is wrong (with numbers and examples), the ways to solve it (``choices``,
each an action id with its operation) and the action taken when nobody decides
(``default``). Who decides among the choices is the engine's job (``engine.resolve``): the
user, then the ruleset rules, then this default. Detectors never decide and never apply.

Every detector is generic: it reads dtypes and ``ColumnStats``, never a column name. Text
detectors read ``ColumnStats.counts`` (distinct values and their counts), not the rows.

``ACTIONS`` lists the actions each kind of finding can offer: rulesets are validated against
it, so a ruleset naming an action a finding never has fails when it is read, not silently.
"""

import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.domain import problems as rule_problems
from litmetrics.core.clean.stats import ColumnStats, StatsBook

# The action that leaves a finding without an operation: nothing changes, it is only reported.
SKIP = "skip"

# Texts that mean "no value", compared casefolded and without spaces at the ends.
MISSING_MARKERS = frozenset(
    {"", "?", "-", "--", "n/a", "na", "n.a.", "null", "none", "nan", "#n/a", "unknown",
     "desconocido", "sin dato", "sin datos", "s/d", "nd"}
)  # fmt: skip
# Words of a yes/no column, casefolded. "1"/"0" too: forms export checkboxes so.
TRUE_WORDS = ("true", "t", "yes", "y", "si", "sí", "s", "1", "verdadero", "v", "x")
FALSE_WORDS = ("false", "f", "no", "n", "0", "falso")
# Characters removed before reading a text as a number: units and thousands spaces.
NUMBER_DECORATION = "%€$ "
# Share of the distinct texts that must read as numbers for a text column to be "numbers
# stored as text". Below 1 the rest become missing, so it is proposed but not applied.
NUMBERS_MIN_SHARE = 0.95
# Distinct values looked at first (the most frequent): a column where clearly fewer of them
# are numbers is not looked at further.
NUMBERS_PROBE = 1_000
# Distinct values above which a text column is free text (names, emails), not a category, and
# spelling variants are not merged: two people may share a name written differently.
CATEGORY_MAX_DISTINCT = 1_000
# Share of distinct values (distinct / present) above which a text column is mostly free text:
# its spellings are reported but not unified by default (two people may share a name).
SPELLING_FREE_TEXT_SHARE = 0.5
# A category is infrequent when it holds less than this share of the present values.
INFREQUENT_SHARE = 0.01
# Most distinct values of a column whose rare categories are looked for: more, and the
# column is not a short list of categories.
INFREQUENT_MAX_DISTINCT = 100
# Most share of the present values the infrequent categories may hold together: more, and the
# column has a long tail (every value rare), not a few odd ones.
INFREQUENT_MAX_TOTAL = 0.1
# What infrequent categories become when grouped.
OTHER = "Other"
# Share of the values at zero or above from which the negative ones are taken as typos or
# codes (-1 = unknown). Lower, and a column that is sometimes negative (a balance) is flagged.
NONNEGATIVE_SHARE = 0.95
# Share of future dates up to which they are typos; more, and the column is about the future.
FUTURE_MAX_SHARE = 0.05
# Values this many robust standard deviations (MAD x 1.4826) from the median are outliers.
OUTLIER_Z = 4.5
# Skewness of the center above which a positive column is judged on a log scale (incomes).
LOG_SKEW = 0.75
# Fewest distinct values for outliers to make sense (not on a 1-5 scale).
OUTLIER_MIN_DISTINCT = 20
# Dates systems write for "no date".
PLACEHOLDER_DATES = tuple(
    pd.Timestamp(d)
    for d in ("1899-12-30", "1899-12-31", "1900-01-01", "1970-01-01", "2099-12-31", "9999-12-31")
)
# Whole parts made only of nines (999 ... 999 999 999 999 999): sentinel numbers.
_NINES = np.array([10**k - 1 for k in range(3, 16)], dtype="float64")
# Examples shown per finding.
EXAMPLES = 5


@dataclass(frozen=True)
class Choice:
    """One way to solve a finding: a stable action id, a label and the operation."""

    action: str
    label: str
    op: ops.Op | None


@dataclass(frozen=True)
class Finding:
    """A problem found in one state of the dataset, and how it can be solved.

    Attributes:
        kind: The detector that found it ("outliers"): what ruleset rules name in ``finding``.
        column: The column it is about, or None for the whole dataset (duplicate rows).
        title: Short, for a list.
        reason: Why the detector thinks it is a problem, with its evidence.
        affected: How many ``unit`` it changes.
        unit: "cells" (values changed or made missing: what ``max_cells_changed`` counts),
            "values" (values kept but converted to another type), "rows" or "columns".
        examples: A few values or changes as text.
        choices: The ways to solve it. ``SKIP`` is always possible and is not listed.
        default: Action id taken when neither the user nor a rule decides.
        subject: What tells two findings of one kind and column apart (a domain rule).
        emphasis: Parts of ``reason`` shown in bold where it is drawn as Markdown (the limits
            of the range of an outlier finding and its threshold). Each one appears in
            ``reason`` as written, as a whole word or number.
        changes: Every value the finding would change, what it becomes and the rows that hold
            it, most frequent first: all of them, where ``examples`` only shows a few
            (spelling variants).
        reads: The columns the finding depends on, when they are not just ``column``: a column
            rule between two columns reads both. Empty: ``column``, or every column when
            ``column`` is None. What tells the engine which earlier steps may have changed it.
    """

    kind: str
    column: str | None
    title: str
    reason: str
    affected: int
    unit: str
    examples: tuple[str, ...] = ()
    choices: tuple[Choice, ...] = ()
    default: str = SKIP
    subject: str = ""
    emphasis: tuple[str, ...] = ()
    changes: tuple[tuple[str, str, int], ...] = ()
    reads: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        """Stable id of the finding ("outliers/edad"): the user's decision is stored by it."""
        parts = [self.kind, self.column, self.subject]
        return "/".join(p for p in parts if p)

    @property
    def actions(self) -> tuple[str, ...]:
        return (*(c.action for c in self.choices), SKIP)

    @property
    def unchecked(self) -> bool:
        """Whether it only says that a column rule could not be checked."""
        return not self.choices and not self.affected

    def choice(self, action: str) -> Choice | None:
        return next((c for c in self.choices if c.action == action), None)


@dataclass(frozen=True, eq=False)
class Context:
    """What detectors need besides the data.

    Attributes:
        today: Dates after it are in the future.
        domain: The domain rules of this dataset (checked in the "domain" stage).
    """

    today: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.today().normalize())
    domain: tuple[ops.Check, ...] = ()


type DetectFn = Callable[[pd.DataFrame, StatsBook, Context], list[Finding]]


@dataclass(frozen=True)
class Detector:
    """A detector and what its result depends on besides the state of the dataset.

    Attributes:
        kind: The kind of its findings.
        fn: The function.
        uses: Fields of ``Context`` it reads: they are part of its cache key.
    """

    kind: str
    fn: DetectFn
    uses: tuple[str, ...] = ()

    def cache_key(self, ctx: Context) -> str:
        return self.kind + "".join(f"|{name}={getattr(ctx, name)!r}" for name in self.uses)


def _q(value: object) -> str:
    """A value quoted for a message: text in quotes, whole floats without ".0", ISO dates."""
    if isinstance(value, str):
        return f"'{value}'"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _counted(counts: pd.Series) -> tuple[str, ...]:
    """The most frequent values of a ``value -> count`` Series: "'Vigo ' (12)"."""
    top = counts.sort_values(ascending=False).head(EXAMPLES)
    return tuple(f"{_q(v)} ({n:,})" for v, n in top.items())


def _changes(pairs: Mapping[str, str | None], counts: pd.Series) -> tuple[str, ...]:
    """The most frequent changes "'A CORUÑA' -> 'A Coruña'", by the rows they touch."""
    ordered = sorted(pairs, key=lambda v: -int(counts.get(v, 0)))[:EXAMPLES]
    return tuple(f"{_q(v)} -> {_q(pairs[v]) if pairs[v] is not None else 'missing'}"
                 for v in ordered)  # fmt: skip


def _texts(stats: StatsBook) -> list[ColumnStats]:
    return [s for s in stats.values() if s.kind in ("text", "category") and s.counts is not None]


def _plain(text: str) -> str:
    """A spelling without accents, case, punctuation or extra spaces: " A CORUÑA" -> "a coruna"."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", ascii_text.casefold()).split())


# ---------------------------------------------------------------------------------------------
# Stage: text


def extra_spaces(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in _texts(stats):
        values = pd.Series(s.counts.index, dtype="str")
        clean = values.str.strip().str.replace(r"\s+", " ", regex=True)
        changed = s.counts[(values != clean).to_numpy()]
        if len(changed):
            findings.append(Finding(
                "spaces", s.name, f"Extra spaces in '{s.name}'",
                "Spaces at the ends or repeated inside.",
                int(changed.sum()), "cells", _counted(changed),
                (Choice("apply", "Remove them", ops.StripText(s.name)),), "apply",
            ))  # fmt: skip
    return findings


def missing_markers(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in _texts(stats):
        values = pd.Series(s.counts.index, dtype="str")
        markers = s.counts[values.str.strip().str.casefold().isin(MISSING_MARKERS).to_numpy()]
        if len(markers):
            pairs = tuple((str(v), None) for v in markers.index)
            findings.append(Finding(
                "markers", s.name, f"'No value' written as text in '{s.name}'",
                "Text meaning 'no value' ('?', 'n/a', 'unknown').",
                int(markers.sum()), "cells", _counted(markers),
                (Choice("apply", "Make them missing", ops.MapValues(s.name, pairs)),), "apply",
            ))  # fmt: skip
    return findings


def spelling_variants(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """One category written with different case, accents or punctuation: "A CORUÑA", "a coruna"."""
    findings = []
    for s in _texts(stats):
        if s.distinct > CATEGORY_MAX_DISTINCT:
            continue
        groups: dict[str, list[str]] = {}
        for value in s.counts.index:  # most frequent first: the first of a group wins
            groups.setdefault(_plain(str(value)), []).append(str(value))
        pairs = {v: g[0] for key, g in groups.items() if key for v in g[1:]}
        if pairs:
            free_text = s.present and s.distinct / s.present > SPELLING_FREE_TEXT_SHARE
            ordered = sorted(pairs, key=lambda v: -int(s.counts[v]))
            title = (
                f"Possible spelling variants in '{s.name}'"
                if free_text
                else f"Same value written differently in '{s.name}'"
            )
            findings.append(Finding(
                "spelling", s.name, title,
                "Equal but for case, accents or punctuation. Kept: the most frequent spelling."
                + (" Mostly distinct texts: two spellings may be two different things."
                   if free_text else ""),
                int(s.counts[list(pairs)].sum()), "cells", _changes(pairs, s.counts),
                (Choice("apply", "Unify", ops.MapValues(s.name, tuple(pairs.items()))),),
                SKIP if free_text else "apply",
                changes=tuple((v, pairs[v], int(s.counts[v])) for v in ordered),
            ))  # fmt: skip
    return findings


# ---------------------------------------------------------------------------------------------
# Stage: types


def yes_no(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in _texts(stats):
        if not 2 <= s.distinct <= 2 * len(TRUE_WORDS + FALSE_WORDS):
            continue
        folded = {str(v).strip().casefold() for v in s.counts.index}
        true, false = folded & set(TRUE_WORDS), folded & set(FALSE_WORDS)
        if not true or not false or folded - true - false:
            continue
        findings.append(Finding(
            "boolean", s.name, f"'{s.name}' is yes/no written {len(folded)} ways",
            f"Every value says yes ({', '.join(sorted(true))}) or no "
            f"({', '.join(sorted(false))}).",
            s.present, "values", _counted(s.counts),
            (Choice("apply", "To true/false", ops.ToBoolean(s.name, TRUE_WORDS, FALSE_WORDS)),),
            "apply",
        ))  # fmt: skip
    return findings


def _numbers(values: pd.Series) -> np.ndarray:
    """True for each text that is a number once ``NUMBER_DECORATION`` is removed."""
    plain = values
    for char in NUMBER_DECORATION:
        plain = plain.str.replace(char, "", regex=False)
    return pd.to_numeric(plain.str.strip(), errors="coerce").notna().to_numpy()


def numbers_as_text(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """A text column of numbers, some with units ("10 %", "1 200 €")."""
    findings = []
    for s in _texts(stats):
        values = pd.Series(s.counts.index, dtype="str")
        # A first look at a few distinct values: free text with 1 M distinct values is
        # dismissed without trying to read every one of them as a number.
        if len(values) > NUMBERS_PROBE and _numbers(values.head(NUMBERS_PROBE)).mean() < (
            NUMBERS_MIN_SHARE - 0.05
        ):
            continue
        readable = _numbers(values)
        share = readable.mean() if len(values) else 0.0
        if share < NUMBERS_MIN_SHARE:
            continue
        unreadable = s.counts[~readable]
        findings.append(Finding(
            "numbers", s.name, f"Numbers stored as text in '{s.name}'",
            f"{share:.0%} of the distinct values are numbers, some with units."
            + (f" {int(unreadable.sum()):,} are not and become missing." if len(unreadable)
               else ""),
            s.present, "values", _counted(unreadable if len(unreadable) else s.counts),
            (Choice("apply", "Make it a number", ops.ToNumber(s.name, NUMBER_DECORATION)),),
            "apply" if unreadable.empty else SKIP,
        ))  # fmt: skip
    return findings


# ---------------------------------------------------------------------------------------------
# Stage: invalid values


def sentinels(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Numbers made of nines (999, -9999, 99999.99) and placeholder dates."""
    findings = []
    for s in stats.values():
        column = df[s.name]
        if s.kind == "number" and s.present and s.max is not None:
            if max(abs(s.min), abs(s.max)) < _NINES[0]:  # type: ignore[arg-type]
                continue
            values = column.to_numpy(dtype="float64", na_value=np.nan)
            size = np.abs(values)
            whole = np.floor(size)
            cents = np.round(size - whole, 2)
            # Vectorized over the rows (R-P5): no Python loop over the distinct values.
            hit = np.isin(whole, _NINES) & ((cents == 0) | (cents == 0.99))
            # Far from the column: outside 3 IQR, or negative in a column of positives.
            q1, q3 = np.nanquantile(values, [0.25, 0.75])
            far = (values < q1 - 3 * (q3 - q1)) | (values > q3 + 3 * (q3 - q1))
            if (s.nonnegative_share or 0) >= NONNEGATIVE_SHARE:
                far |= values < 0
            found = pd.Series(values[hit & far]).value_counts()
            what = "Numbers made of nines (999), far from the rest"
        elif s.kind == "date" and s.present:
            dates = column.dropna()
            odd = dates.isin(PLACEHOLDER_DATES) | (dates.dt.year < 1900) | (dates.dt.year > 2100)
            found = dates[odd].value_counts()
            what = "Dates written for 'no date' (1900-01-01, 9999-12-31)"
        else:
            continue
        if found.empty:
            continue
        stored = tuple(
            v.strftime("%Y-%m-%d") if isinstance(v, pd.Timestamp) else float(v) for v in found.index
        )
        findings.append(Finding(
            "sentinels", s.name, f"Placeholder values in '{s.name}'",
            f"{what}: they mean 'unknown'.",
            int(found.sum()), "cells", _counted(found),
            (Choice("set_missing", "Make them missing", ops.SetMissing(s.name, stored)),),
            "set_missing",
        ))  # fmt: skip
    return findings


def negatives(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in stats.values():
        share = s.nonnegative_share
        if s.kind != "number" or share is None or share == 1 or share < NONNEGATIVE_SHARE:
            continue
        column = df[s.name]
        found = column[(column < 0).fillna(False).to_numpy(dtype=bool)].value_counts()
        findings.append(Finding(
            "negatives", s.name, f"Negative values in '{s.name}'",
            f"{share:.1%} of the values are 0 or more: negatives are likely typos or codes.",
            int(found.sum()), "cells", _counted(found),
            (
                Choice("set_missing", "Make them missing", ops.SetMissingOutside(s.name, low=0.0)),
                Choice("drop_rows", "Drop their rows", ops.DropRowsOutside(s.name, low=0.0)),
            ),
            "set_missing",
        ))  # fmt: skip
    return findings


def future_dates(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in stats.values():
        if s.kind != "date" or not s.present or s.max is None or s.max <= ctx.today:
            continue
        column = df[s.name]
        found = column[column > ctx.today].value_counts()
        if found.sum() > FUTURE_MAX_SHARE * s.present:
            continue
        today = ctx.today.strftime("%Y-%m-%d")
        findings.append(Finding(
            "future", s.name, f"Dates in the future in '{s.name}'",
            f"After {today}, in a column of past dates.",
            int(found.sum()), "cells", _counted(found),
            (Choice("set_missing", "Make missing", ops.SetMissingOutside(s.name, high=today)),),
            "set_missing",
        ))  # fmt: skip
    return findings


# ---------------------------------------------------------------------------------------------
# Stage: domain rules (written by the user for this dataset)


def domain(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Values that break a domain rule. By default they are made missing.

    A rule is checked against the dataset as the stages before left it, not as loaded: the
    Types stage may have made a text column numbers or true/false, and a rule written for the
    text ("activo in si, no") would then find every value broken; so would one written for
    true/false when the user leaves the column as text. Such a rule is not checked:
    it gives a finding with no action that says why (``Finding.unchecked``).
    """
    findings = []
    for check in ctx.domain:
        reads = (check.column,) if check.other is None else (check.column, check.other)
        if found := rule_problems(check, df):
            findings.append(Finding(
                "domain", check.column, f"'{check.text}' not checked",
                f"Not checked: {' '.join(found)} Write the rule for what the column holds "
                "after the steps before it.",
                0, "cells", (), (), SKIP, subject=check.text, reads=reads,
            ))  # fmt: skip
            continue
        broken = check.broken(df)
        n = int(broken.sum())
        if n == 0:
            continue
        shown = df.loc[broken.to_numpy(), check.column].value_counts()
        choices = [
            Choice("set_missing", f"Make '{check.column}' missing", ops.SetMissingWhere(check)),
            Choice("drop_rows", "Drop the rows", ops.DropRowsWhere(check)),
        ]
        if check.clippable:
            choices.append(Choice("clip", "Move to the limit", ops.ClipWhere(check)))
        findings.append(Finding(
            "domain", check.column, f"Values that break '{check.text}'",
            f"Breaks your rule {check.text}.", n, "cells", _counted(shown),
            tuple(choices), "set_missing", subject=check.text, reads=reads,
        ))  # fmt: skip
    return findings


# ---------------------------------------------------------------------------------------------
# Stage: outliers


def outliers(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Values far from the median in robust units; on a log scale for skewed positives."""
    findings = []
    for s in stats.values():
        if s.kind != "number" or s.distinct < OUTLIER_MIN_DISTINCT or s.median is None:
            continue
        log = (s.min or 0) >= 0 and (s.skew or 0) > LOG_SKEW
        values = df[s.name].to_numpy(dtype="float64", na_value=np.nan)
        values = values[~np.isnan(values)]
        scaled = np.log1p(values) if log else values
        median = float(np.median(scaled)) if log else s.median
        spread = 1.4826 * (float(np.median(np.abs(scaled - median))) if log else s.mad or 0.0)
        if spread == 0:
            continue
        low, high = median - OUTLIER_Z * spread, median + OUTLIER_Z * spread
        if log:
            low, high = float(np.expm1(low)), float(np.expm1(high))
        if (s.min or 0) >= 0:
            low = max(low, 0.0)
        low, high = round(low, 2), round(high, 2)
        far = values[(values < low) | (values > high)]
        if far.size == 0:
            continue
        findings.append(Finding(
            "outliers", s.name, f"Outliers in '{s.name}'",
            f"Outside {_q(low)} to {_q(high)}. More than {OUTLIER_Z} robust deviations from the "
            f"median{' (log scale)' if log else ''}.",
            int(far.size), "cells", _counted(pd.Series(far).value_counts()),
            (
                Choice("set_missing", "Make missing", ops.SetMissingOutside(s.name, low, high)),
                Choice("drop_rows", "Drop their rows", ops.DropRowsOutside(s.name, low, high)),
                Choice("clip", "Move to the limit", ops.Clip(s.name, low, high)),
            ),
            SKIP,
            emphasis=(_q(low), _q(high), str(OUTLIER_Z)),
        ))  # fmt: skip
    return findings


def infrequent(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Categories that almost never appear: typos that survived, or codes with no meaning.

    Only in short lists of categories, and only when the rare ones are a few odd values, not a
    long tail. Nothing by default: ruleset rules or the user decide.
    """
    findings = []
    for s in _texts(stats):
        if not 3 <= s.distinct <= INFREQUENT_MAX_DISTINCT or not s.present:
            continue
        rare = s.counts[(s.counts / s.present < INFREQUENT_SHARE).to_numpy()]
        if rare.empty or rare.sum() > INFREQUENT_MAX_TOTAL * s.present:
            continue
        values = tuple(str(v) for v in rare.index)
        findings.append(Finding(
            "infrequent", s.name, f"Infrequent values in '{s.name}'",
            f"Each in less than {INFREQUENT_SHARE:.0%} of the rows.",
            int(rare.sum()), "cells", _counted(rare),
            (
                Choice("set_missing", "Make missing", ops.SetMissing(s.name, values)),
                Choice("drop_rows", "Drop their rows", ops.DropRowsIn(s.name, values)),
                Choice("group", f"Group as '{OTHER}'",
                       ops.MapValues(s.name, tuple((v, OTHER) for v in values))),
            ),
            SKIP,
        ))  # fmt: skip
    return findings


# ---------------------------------------------------------------------------------------------
# Stage: duplicates


def duplicate_rows(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    repeated = ops.duplicated_rows(df)
    n = int(repeated.sum())
    if n == 0:
        return []
    return [Finding(
        "duplicates", None, "Duplicate rows",
        "Equal to an earlier row, ignoring case and spaces. The first is kept.",
        n, "rows", tuple(f"row {i + 1}" for i in np.flatnonzero(repeated)[:EXAMPLES]),
        (Choice("drop_rows", "Drop them", ops.DropDuplicates()),), "drop_rows",
    )]  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Stage: columns


def useless_columns(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Columns with no value, or with one value in every row."""
    findings = []
    for s in stats.values():
        if s.rows == 0:
            continue
        if s.present == 0:
            title, reason = f"Drop '{s.name}' (empty)", "Every value is missing."
        elif s.distinct == 1 and s.missing == 0:
            only = s.counts.index[0] if s.counts is not None else s.min
            title, reason = f"Drop '{s.name}' (always {_q(only)})", "The same value in every row."
        else:
            continue
        findings.append(Finding(
            "useless", s.name, title, reason, 1, "columns", (),
            (Choice("drop_column", "Drop it", ops.DropColumns((s.name,))),), "drop_column",
        ))  # fmt: skip
    return findings


# ---------------------------------------------------------------------------------------------
# Stage: missing values


def missing(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Whatever is still missing. Nothing by default: ruleset rules or the user decide."""
    findings = []
    for s in stats.values():
        if s.missing == 0 or s.present == 0:
            continue
        choices = []
        if s.kind == "number" and s.mean is not None and s.median is not None:
            whole = bool(np.all(np.mod(df[s.name].dropna().to_numpy(dtype="float64"), 1) == 0))
            mean = round(s.mean) if whole else round(s.mean, 6)
            median = round(s.median) if whole else s.median
            choices += [
                Choice("fill_mean", f"Fill with the mean ({_q(float(mean))})",
                       ops.FillValue(s.name, float(mean))),
                Choice("fill_median", f"Fill with the median ({_q(float(median))})",
                       ops.FillValue(s.name, float(median))),
            ]  # fmt: skip
        elif s.counts is not None and len(s.counts):
            mode = str(s.counts.index[0])
            value: ops.Scalar = mode == "True" if s.kind == "boolean" else mode
            choices.append(
                Choice("fill_mode", f"Fill with the most frequent ({_q(value)})",
                       ops.FillValue(s.name, value))
            )  # fmt: skip
        choices.append(Choice("drop_rows", "Drop the rows", ops.DropRowsMissing(s.name)))
        findings.append(Finding(
            "missing", s.name, f"Missing values in '{s.name}' ({s.missing / s.rows:.1%})",
            f"{s.missing / s.rows:.1%} of the rows have no value.",
            s.missing, "cells", (), tuple(choices), SKIP,
        ))  # fmt: skip
    return findings


# ---------------------------------------------------------------------------------------------
# Stage: column names


def column_names(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Names with spaces at the ends or repeated inside: invisible in tables, break code.

    A name is not cleaned when another column already has the clean one or takes it first
    (" a" and "a " are both "a"): two columns never end with one name.
    """
    taken = {str(n) for n in df.columns}
    pairs: list[tuple[str, str]] = []
    for name in map(str, df.columns):
        clean = " ".join(name.split())
        if clean and clean not in taken:  # a clean name is always taken, by itself
            taken.add(clean)
            pairs.append((name, clean))
    if not pairs:
        return []
    return [Finding(
        "names", None, "Clean column names",
        "Spaces at the ends of the name.",
        len(pairs), "columns", tuple(f"'{a}' -> '{b}'" for a, b in pairs[:EXAMPLES]),
        (Choice("apply", "Rename", ops.RenameColumns(tuple(pairs))),), "apply",
    )]  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Stages, in the order the engine always runs them


STAGES: tuple[tuple[str, tuple[Detector, ...]], ...] = (
    ("text", (
        Detector("spaces", extra_spaces), Detector("markers", missing_markers),
        Detector("spelling", spelling_variants),
    )),
    ("types", (Detector("boolean", yes_no), Detector("numbers", numbers_as_text))),
    ("invalid", (
        Detector("sentinels", sentinels), Detector("negatives", negatives),
        Detector("future", future_dates, uses=("today",)),
    )),
    ("domain", (Detector("domain", domain, uses=("domain",)),)),
    ("outliers", (Detector("outliers", outliers), Detector("infrequent", infrequent))),
    ("duplicates", (Detector("duplicates", duplicate_rows),)),
    ("columns", (Detector("useless", useless_columns),)),
    ("missing", (Detector("missing", missing),)),
    # Last: every stage before, and the column rules, use the names of the dataset as loaded.
    ("names", (Detector("names", column_names),)),
)  # fmt: skip

# Title of each stage, for the user.
STAGE_TITLES: Mapping[str, str] = {
    "text": "Text",
    "types": "Types",
    "invalid": "Impossible values",
    "domain": "Column rules",
    "outliers": "Outliers and rare values",
    "duplicates": "Duplicates",
    "columns": "Useless columns",
    "missing": "Missing values",
    "names": "Column names",
}

# Actions each kind of finding may offer (besides ``SKIP``): what rulesets are checked against.
ACTIONS: Mapping[str, tuple[str, ...]] = {
    "names": ("apply",),
    "spaces": ("apply",),
    "markers": ("apply",),
    "spelling": ("apply",),
    "boolean": ("apply",),
    "numbers": ("apply",),
    "sentinels": ("set_missing",),
    "negatives": ("set_missing", "drop_rows"),
    "future": ("set_missing",),
    "domain": ("set_missing", "drop_rows", "clip"),
    "outliers": ("set_missing", "drop_rows", "clip"),
    "infrequent": ("set_missing", "drop_rows", "group"),
    "duplicates": ("drop_rows",),
    "useless": ("drop_column",),
    "missing": ("fill_mean", "fill_median", "fill_mode", "drop_rows"),
}
