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
# Distinct values above which a text column is not looked at for spelling variants: comparing
# them all is slow, and so many is free text (emails, addresses). Fewer may still be names, so
# a spelling finding never changes anything by default and its reason warns about it.
CATEGORY_MAX_DISTINCT = 1_000
# Characters that keep their meaning in a spelling, besides letters, digits and symbols
# (Unicode category S: "+", "$", "€"): "C#" is not "C", "50%" is not "50".
SPELLING_KEEPS = frozenset("#%&@*")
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
# Fewest distinct values for the median and MAD to make sense (not on a 1-5 scale). Below it,
# or when the MAD is 0, outliers are values behind a gap (``_gap_limits``).
OUTLIER_MIN_DISTINCT = 20
# A gap sets values apart when it is wider than this many times the range of the rest...
GAP_RANGES = 3
# ...and at most this share of the values is beyond it, at each end.
GAP_MAX_SHARE = 0.05
# First and last moment of an acceptable date, both included (ISO text, as operations store
# it). 1900-01-01 is out: it is what many systems write for "no date".
DATE_MIN = "1900-01-02"
DATE_MAX = "2100-12-31T23:59:59.999999"
# Examples shown per finding.
EXAMPLES = 5


@dataclass(frozen=True)
class Choice:
    """One way to solve a finding.

    Attributes:
        action: Stable action id.
        label: For the user.
        op: The operation.
        affected: How many of the finding's ``unit`` it changes, when not as many as
            ``Finding.affected`` (a letter case rewrites the whole column).
    """

    action: str
    label: str
    op: ops.Op | None
    affected: int | None = None


@dataclass(frozen=True)
class Respelling:
    """One value of a column with spelling variants, and what each choice writes instead.

    Attributes:
        written: The value as it is.
        rows: Rows that hold it.
        variant: Whether it is one of several spellings of one value.
        becomes: The value each of ``Finding.choices`` writes, in their order.
    """

    written: str
    rows: int
    variant: bool
    becomes: tuple[str, ...]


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
            of the range of an outlier finding and its threshold, the value of a constant
            column). Each one appears in ``reason`` as written, as a whole word or number.
        respellings: For spelling variants, every value some choice would change or that has
            variants: those with variants first, the spellings of one value together.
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
    respellings: tuple[Respelling, ...] = ()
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


def _texts(stats: StatsBook) -> list[ColumnStats]:
    return [s for s in stats.values() if s.kind in ("text", "category") and s.counts is not None]


def _plain(text: str) -> str:
    """A spelling without accents, case, punctuation or extra spaces: " A CORUÑA" -> "a coruna".

    Signs and symbols that carry meaning stay: "-5" is not "5", "C++" is not "C", "+34" is not
    "34". A minus is a sign before a digit, not after a letter or digit ("2-5" is a range).
    """
    signed = re.sub(r"(?<![^\W_])[-\u2212](?=\d)", "\u2212", text.casefold())
    kept = []
    for char in unicodedata.normalize("NFKD", signed):
        category = unicodedata.category(char)
        if category == "Mn":  # an accent stored apart from its letter
            continue
        meaningful = char.isalnum() or category[0] == "S" or char in SPELLING_KEEPS
        kept.append(char if meaningful else " ")
    return " ".join("".join(kept).split())


def _accents(text: str) -> int:
    """How many accents ``text`` has: "Coruña" 1, "Coruna" 0."""
    return sum(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFKD", text))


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


def _title_case(text: str) -> str:
    """Each word capitalized, but not a letter after a digit or alone after an apostrophe:
    "O'BRIEN" -> "O'Brien", "DON'T" -> "Don't", "3RD" -> "3rd" (``str.title`` gives "Don'T")."""
    words = re.sub(r"(?<!\w)[^\W\d_]", lambda m: m[0].title(), text.lower())
    apostrophe = r"(?<=\w['’])\w\b"  # noqa: RUF001 (the curly apostrophe is meant)
    return re.sub(apostrophe, lambda m: m[0].lower(), words)


# Letter cases a column with spelling variants can be written in: action id, label, function.
LETTER_CASES: tuple[tuple[str, str, Callable[[str], str]], ...] = (
    ("title_case", "To Title Case", _title_case),
    ("sentence_case", "To Sentence case", str.capitalize),
    ("lower_case", "To lower case", str.lower),
    ("upper_case", "To UPPER CASE", str.upper),
)


def _base_spelling(spellings: list[str], counts: Mapping[str, int]) -> str:
    """The accents and punctuation most rows of a group use, whatever their case: a letter
    case cannot tell "Coruña" from "Coruna". In a tie the one with more accents wins (an
    accent is dropped by keyboards, seldom added), then the first (most frequent) one."""
    rows: dict[str, int] = {}
    for value in spellings:
        folded = value.casefold()
        rows[folded] = rows.get(folded, 0) + counts[value]
    best = max(rows, key=lambda folded: (rows[folded], _accents(folded)))
    return next(v for v in spellings if v.casefold() == best)


def spelling_variants(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """One category written with different case, accents or punctuation: "A CORUÑA", "a coruna".

    Each choice writes the whole column in one letter case, values without variants too, and
    each group of variants with one spelling (``_base_spelling``). Nothing by default: no case
    is right for every column (names, country codes), so the user picks it.

    Columns with many distinct values are left out (``CATEGORY_MAX_DISTINCT``), and so are
    values with no letter ("-5", "1,5"): numbers are the Types stage's, and their
    punctuation is their meaning.
    """
    findings = []
    for s in _texts(stats):
        if s.distinct > CATEGORY_MAX_DISTINCT:
            continue
        # A dict: each value is looked up several times, slow in a Series.
        counts = {str(v): int(n) for v, n in s.counts.items()}
        groups: dict[str, list[str]] = {}
        for value in counts:  # most frequent first
            # No letter to compare ("?", "-5", "1,5"): a group of its own. The space keeps it
            # apart from the plain spellings, which never start with one.
            plain = _plain(value)
            letters = any(c.isalpha() for c in plain)
            groups.setdefault(plain if letters else f" {value}", []).append(value)
        variants = [g for g in groups.values() if len(g) > 1]
        if not variants:
            continue
        # NFC: an accent stored apart from its letter would start a new word in Title Case.
        base = {
            value: unicodedata.normalize("NFC", _base_spelling(group, counts))
            for group in groups.values()
            for value in group
        }
        choices = []
        for action, label, write in LETTER_CASES:
            pairs = tuple((v, new) for v, b in base.items() if (new := write(b)) != v)
            choices.append(Choice(
                action, label, ops.MapValues(s.name, pairs),
                affected=sum(counts[v] for v, _ in pairs),
            ))  # fmt: skip
        variants.sort(key=lambda g: -sum(counts[v] for v in g))
        several = {v for g in variants for v in g}
        rows = [
            Respelling(v, counts[v], v in several, tuple(w(base[v]) for _, _, w in LETTER_CASES))
            for v in [*(v for g in variants for v in g), *(v for v in base if v not in several)]
        ]
        findings.append(Finding(
            "spelling", s.name, f"Possible spelling variants in '{s.name}'",
            "Equal but for case, accents or punctuation, but they may still be different "
            "things, such as two people's names. Choosing a case writes the whole column in it.",
            sum(counts[v] for g in variants for v in g[1:]), "cells",
            tuple(" / ".join(map(_q, g)) for g in variants[:EXAMPLES]),
            tuple(choices), SKIP,
            respellings=tuple(r for r in rows if r.variant or set(r.becomes) != {r.written}),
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


def date_range(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Dates outside ``DATE_MIN`` to ``DATE_MAX``, however many there are.

    Nothing by default: they may be typos, but also historical data or "never expires"
    (9999-12-31), so the user decides.
    """
    findings = []
    low, high = pd.Timestamp(DATE_MIN), pd.Timestamp(DATE_MAX)
    for s in stats.values():
        if s.kind != "date" or not s.present or (s.min >= low and s.max <= high):
            continue
        op = ops.SetMissingOutside(s.name, DATE_MIN, DATE_MAX)
        found = df.loc[op.rows(df).to_numpy(), s.name].value_counts()
        findings.append(Finding(
            "date_range", s.name, f"Dates out of range in '{s.name}'",
            "On or before 1900-01-01, or after 2100: typos, codes for 'no date' or 'no end', "
            "or historical dates.",
            int(found.sum()), "cells", _counted(found),
            (Choice("set_missing", "Make missing", op),),
            SKIP,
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
    """Dates from tomorrow to ``DATE_MAX``, when they are few. Later ones are only found, and
    changed, by ``date_range``: its choice to leave them holds here too."""
    findings = []
    end_of_today = ctx.today.normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    for s in stats.values():
        if s.kind != "date" or not s.present or s.max is None or s.max <= end_of_today:
            continue
        op = ops.Where(
            ops.SetMissingOutside(s.name, high=end_of_today.isoformat()),
            ops.Check(s.name, "<=", DATE_MAX),
        )
        found = df.loc[op.rows(df).to_numpy(), s.name].value_counts()
        if found.empty or found.sum() > FUTURE_MAX_SHARE * s.present:
            continue
        findings.append(Finding(
            "future", s.name, f"Dates in the future in '{s.name}'",
            f"After {_q(ctx.today)}, in a column of past dates.",
            int(found.sum()), "cells", _counted(found),
            (Choice("set_missing", "Make missing", op),),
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


def _gap_limits(values: np.ndarray) -> tuple[float, float] | None:
    """The lowest and highest of ``values`` once those behind a gap at either end are left
    out, or None when there is no such gap.

    A gap is wider than ``GAP_RANGES`` times the range of the rest, which keeps at least two
    distinct values, and has at most ``GAP_MAX_SHARE`` of the values beyond it. Vectorized
    over the distinct values (R-P5).
    """
    unique, counts = np.unique(values, return_counts=True)
    if unique.size < 3:
        return None
    last = unique.size - 1
    gaps = np.diff(unique)
    upto = np.cumsum(counts)
    allowed = GAP_MAX_SHARE * values.size
    # The narrowest rest: the last position with few values before and the first with few after.
    first = int(np.flatnonzero(np.append(0, upto[:-1]) <= allowed)[-1])
    final = int(np.flatnonzero(values.size - upto <= allowed)[0])

    def widen(inner_start: int, inner_end: int) -> tuple[int, int]:
        starts = np.arange(1, inner_start + 1)
        ends = np.arange(inner_end, last)
        # Each end is judged without what is left out at the other: a -999 widens the range
        # and would hide a 999. From the narrowest rest, each turn can only widen it.
        start, end = inner_start, inner_end
        while True:
            fits = ends[gaps[ends] > GAP_RANGES * (unique[ends] - unique[start])]
            new_end = int(fits[0]) if fits.size else last
            fits = starts[gaps[starts - 1] > GAP_RANGES * (unique[new_end] - unique[starts])]
            new_start = int(fits[-1]) if fits.size else 0
            if (new_start, new_end) == (start, end):
                return start, end
            start, end = new_start, new_end

    # One value with almost every row is the whole narrowest rest: it takes a neighbor.
    cores = [(first, final)] if first < final else [(first - 1, first), (first, first + 1)]
    start, end = min(
        (widen(i, j) for i, j in cores if i >= 0 and j <= last),
        key=lambda found: unique[found[1]] - unique[found[0]],
    )
    if (start, end) == (0, last):
        return None
    return float(unique[start]), float(unique[end])


def outliers(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Values far from the median in robust units; on a log scale for skewed positives.

    Where that says nothing (few distinct values, or a MAD of 0 because most rows share one
    value), values set apart by a gap (``_gap_limits``).
    """
    findings = []
    for s in stats.values():
        if s.kind != "number" or s.median is None:
            continue
        values = df[s.name].to_numpy(dtype="float64", na_value=np.nan)
        values = values[~np.isnan(values)]
        spread = 0.0
        if s.distinct >= OUTLIER_MIN_DISTINCT:
            log = (s.min or 0) >= 0 and (s.skew or 0) > LOG_SKEW
            scaled = np.log1p(values) if log else values
            median = float(np.median(scaled)) if log else s.median
            spread = 1.4826 * (float(np.median(np.abs(scaled - median))) if log else s.mad or 0.0)
        if spread == 0:
            limits = _gap_limits(values)
            if limits is None:
                continue
            low, high = limits  # values of the column: rounded, they could leave themselves out
            threshold = f"{GAP_RANGES} times"
            why = f"Separated from the rest by more than {threshold} its range."
        else:
            low, high = median - OUTLIER_Z * spread, median + OUTLIER_Z * spread
            if log:
                low, high = float(np.expm1(low)), float(np.expm1(high))
            if (s.min or 0) >= 0:
                low = max(low, 0.0)
            low, high = round(low, 2), round(high, 2)
            threshold = str(OUTLIER_Z)
            why = (
                f"More than {threshold} robust deviations from the median"
                f"{' (log scale)' if log else ''}."
            )
        far = values[(values < low) | (values > high)]
        if far.size == 0:
            continue
        findings.append(Finding(
            "outliers", s.name, f"Outliers in '{s.name}'",
            f"Outside {_q(low)} to {_q(high)}. {why}",
            int(far.size), "cells", _counted(pd.Series(far).value_counts()),
            (
                Choice("set_missing", "Make missing", ops.SetMissingOutside(s.name, low, high)),
                Choice("drop_rows", "Drop their rows", ops.DropRowsOutside(s.name, low, high)),
                Choice("clip", "Move to the limit", ops.Clip(s.name, low, high)),
            ),
            SKIP,
            emphasis=(_q(low), _q(high), threshold),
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
            what, reason, emphasis = "Empty", "Every value is missing.", ()
        elif s.distinct == 1 and s.missing == 0:
            only = _q(s.counts.index[0] if s.counts is not None else s.min)
            what, reason, emphasis = "Constant", f"The same value in every row: {only}.", (only,)
        else:
            continue
        findings.append(Finding(
            "useless", s.name, f"Drop '{s.name}': {what}", reason, 1, "columns", (),
            (Choice("drop_column", "Drop it", ops.DropColumns((s.name,))),), "drop_column",
            emphasis=emphasis,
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
        Detector("date_range", date_range), Detector("negatives", negatives),
        Detector("future", future_dates, uses=("today",)),
    )),
    ("domain", (Detector("domain", domain, uses=("domain",)),)),
    ("outliers", (Detector("outliers", outliers), Detector("infrequent", infrequent))),
    ("columns", (Detector("useless", useless_columns),)),
    ("missing", (Detector("missing", missing),)),
    ("duplicates", (Detector("duplicates", duplicate_rows),)),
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
    "spelling": tuple(action for action, _, _ in LETTER_CASES),
    "boolean": ("apply",),
    "numbers": ("apply",),
    "date_range": ("set_missing",),
    "negatives": ("set_missing", "drop_rows"),
    "future": ("set_missing",),
    "domain": ("set_missing", "drop_rows", "clip"),
    "outliers": ("set_missing", "drop_rows", "clip"),
    "infrequent": ("set_missing", "drop_rows", "group"),
    "duplicates": ("drop_rows",),
    "useless": ("drop_column",),
    "missing": ("fill_mean", "fill_median", "fill_mode", "drop_rows"),
}
