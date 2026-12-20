"""Stage "text": how values are written, before anything reads what they say."""

import re
import unicodedata
from collections.abc import Callable, Mapping

import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.findings import (
    EXAMPLES,
    Choice,
    Context,
    Finding,
    Respelling,
    counted,
    quoted,
    text_columns,
)
from litmetrics.core.clean.stats import StatsBook
from litmetrics.core.clean.vocabulary import Action, Kind
from litmetrics.core.quality import SPELLING_MAX_DISTINCT, spelling_groups

# Texts that mean "no value", compared casefolded and without spaces at the ends.
MISSING_MARKERS = frozenset(
    {"", "?", "-", "--", "n/a", "na", "n.a.", "null", "none", "nan", "#n/a", "unknown",
     "desconocido", "sin dato", "sin datos", "s/d", "nd"}
)  # fmt: skip


def extra_spaces(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in text_columns(stats):
        values = pd.Series(s.counts.index, dtype="str")
        clean = values.str.strip().str.replace(r"\s+", " ", regex=True)
        changed = s.counts[(values != clean).to_numpy()]
        if len(changed):
            findings.append(Finding(
                Kind.SPACES, s.name, f"Extra spaces in '{s.name}'",
                "Spaces at the ends or repeated inside.",
                int(changed.sum()), "cells", counted(changed),
                (Choice(Action.APPLY, "Remove them", ops.StripText(s.name)),), Action.APPLY,
            ))  # fmt: skip
    return findings


def missing_markers(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in text_columns(stats):
        values = pd.Series(s.counts.index, dtype="str")
        markers = s.counts[values.str.strip().str.casefold().isin(MISSING_MARKERS).to_numpy()]
        if len(markers):
            pairs = tuple((str(v), None) for v in markers.index)
            findings.append(Finding(
                Kind.MARKERS, s.name, f"'No value' written as text in '{s.name}'",
                "Text meaning 'no value' ('?', 'n/a', 'unknown').",
                int(markers.sum()), "cells", counted(markers),
                (Choice(Action.APPLY, "Make them missing", ops.MapValues(s.name, pairs)),),
                Action.APPLY,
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
    (Action.TITLE_CASE, "To Title Case", _title_case),
    (Action.SENTENCE_CASE, "To Sentence case", str.capitalize),
    (Action.LOWER_CASE, "To lower case", str.lower),
    (Action.UPPER_CASE, "To UPPER CASE", str.upper),
)


def _accents(text: str) -> int:
    """How many accents ``text`` has: "Coruña" 1, "Coruna" 0."""
    return sum(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFKD", text))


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

    Columns with many distinct values are left out (``SPELLING_MAX_DISTINCT``), and so are
    values with no letter ("-5", "1,5"): numbers are the Types stage's, and their
    punctuation is their meaning.
    """
    findings = []
    for s in text_columns(stats):
        if s.distinct > SPELLING_MAX_DISTINCT:
            continue
        # A dict: each value is looked up several times, slow in a Series.
        counts = {str(v): int(n) for v, n in s.counts.items()}
        groups = spelling_groups(counts)  # most frequent first
        variants = [g for g in groups if len(g) > 1]
        if not variants:
            continue
        # NFC: an accent stored apart from its letter would start a new word in Title Case.
        base = {
            value: unicodedata.normalize("NFC", _base_spelling(group, counts))
            for group in groups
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
            Kind.SPELLING, s.name, f"Possible spelling variants in '{s.name}'",
            "Equal but for case, accents or punctuation, but they may still be different "
            "things, such as two people's names. Choosing a case writes the whole column in it.",
            sum(counts[v] for g in variants for v in g[1:]), "cells",
            tuple(" / ".join(map(quoted, g)) for g in variants[:EXAMPLES]),
            tuple(choices), Action.SKIP,
            respellings=tuple(r for r in rows if r.variant or set(r.becomes) != {r.written}),
        ))  # fmt: skip
    return findings
