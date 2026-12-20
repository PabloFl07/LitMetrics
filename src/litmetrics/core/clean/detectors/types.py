"""Stage "types": text columns that hold true/false or numbers."""

import numpy as np
import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.findings import Choice, Context, Finding, counted, text_columns
from litmetrics.core.clean.stats import StatsBook
from litmetrics.core.clean.vocabulary import Action, Kind
from litmetrics.core.quality import FALSE_WORDS, TRUE_WORDS
from litmetrics.core.values import EXACT_DIGITS, are_codes

# Characters removed before reading a text as a number: units and thousands spaces.
NUMBER_DECORATION = "%€$ "
# Share of the distinct texts that must read as numbers for a text column to be "numbers
# stored as text". Below 1 the rest become missing, so it is proposed but not applied.
NUMBERS_MIN_SHARE = 0.95
# Distinct values looked at first (the most frequent): a column where clearly fewer of them
# are numbers is not looked at further.
NUMBERS_PROBE = 1_000


def yes_no(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in text_columns(stats):
        if not 2 <= s.distinct <= 2 * len(TRUE_WORDS + FALSE_WORDS):
            continue
        folded = {str(v).strip().casefold() for v in s.counts.index}
        true, false = folded & set(TRUE_WORDS), folded & set(FALSE_WORDS)
        if not true or not false or folded - true - false:
            continue
        to_boolean = ops.ToBoolean(s.name, TRUE_WORDS, FALSE_WORDS)
        findings.append(Finding(
            Kind.BOOLEAN, s.name, f"'{s.name}' is yes/no written {len(folded)} ways",
            f"Every value says yes ({', '.join(sorted(true))}) or no "
            f"({', '.join(sorted(false))}).",
            s.present, "values", counted(s.counts),
            (Choice(Action.APPLY, "To true/false", to_boolean),),
            Action.APPLY,
        ))  # fmt: skip
    return findings


def _numbers(values: pd.Series) -> np.ndarray:
    """True for each text that is a number once ``NUMBER_DECORATION`` is removed."""
    plain = values
    for char in NUMBER_DECORATION:
        plain = plain.str.replace(char, "", regex=False)
    return pd.to_numeric(plain.str.strip(), errors="coerce").notna().to_numpy()


def numbers_as_text(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """A text column of numbers, some with units ("10 %", "1 200 €"). Codes written with digits
    (postal codes, phones, long ids) are offered but left as they are by default."""
    findings = []
    for s in text_columns(stats):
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
        codes = are_codes(values[readable])
        findings.append(Finding(
            Kind.NUMBERS, s.name, f"Numbers stored as text in '{s.name}'",
            f"{share:.0%} of the distinct values are numbers, some with units."
            + (f" {int(unreadable.sum()):,} are not and become missing." if len(unreadable)
               else "")
            + (" They look like codes (leading zeros, phone numbers or more than "
               f"{EXACT_DIGITS} digits), which a number does not keep as written." if codes
               else ""),
            s.present, "values", counted(unreadable if len(unreadable) else s.counts),
            (Choice(Action.APPLY, "Make it a number", ops.ToNumber(s.name, NUMBER_DECORATION)),),
            Action.APPLY if unreadable.empty and not codes else Action.SKIP,
        ))  # fmt: skip
    return findings
