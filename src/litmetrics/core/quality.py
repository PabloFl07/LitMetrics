"""What counts as a data quality problem: one definition per concept, used by every page.

Profile describes a dataset, Cleaning changes it and Visualization draws it; the same column
must not be constant in one and fine in another. What each page does about it is its own:

| Concept | Definition | Profile | Cleaning |
|---|---|---|---|
| Duplicate rows | ``duplicated_rows``: equal but for letter case and spaces | counts them | drops them |
| Constant column | ``is_constant``: one distinct value, missing values aside | an issue | drops it when no value is missing, else only reports it |
| Rare category | less than ``RARE_SHARE`` of the values present | counts them | a finding, only in short lists of categories |
| Spelling variants | ``spelling_groups``: equal but for case, accents, punctuation or spaces | counts them | a finding |
| Outliers | two rules, on purpose | ``tukey_fences``, also in Visualization | ``detectors.outliers`` |

Outliers keep two rules because they answer two questions. A boxplot and the measures of
Profile *describe* a distribution with Tukey's fences, which flag 0.7 % of a perfectly normal
column and far more of a skewed one. Cleaning offers to *change* the values it finds, so its rule
is stricter (robust deviations, on a log scale for skewed columns, or a gap). Cleaning finds
fewer than Profile counts; both pages say which rule they use.
"""  # noqa: E501 (the table)

import re
import unicodedata
from collections.abc import Iterable

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from litmetrics.core import values as vals

# Tukey's fences: values beyond TUKEY_K * IQR from the quartiles are outliers.
TUKEY_K = 1.5
# A category is rare when it holds less than this share of the values present.
RARE_SHARE = 0.01
# Words that say yes or no in any column, casefolded.
CLEAR_TRUE = ("true", "t", "yes", "y", "si", "sí", "verdadero")
CLEAR_FALSE = ("false", "f", "no", "n", "falso")
# Every word of a yes/no column, casefolded: also those that say it only next to their opposite
# ("1"/"0" in an exported checkbox, "x" for a tick), which alone may be a number or a code.
TRUE_WORDS = (*CLEAR_TRUE, "s", "1", "v", "x")
FALSE_WORDS = (*CLEAR_FALSE, "0")
# Distinct values above which a text column is not looked at for spelling variants: comparing
# them all is slow, and so many is free text (emails, addresses). Fewer may still be names: a
# group is a possible mistake, never a sure one.
SPELLING_MAX_DISTINCT = 1_000
# Characters that keep their meaning in a spelling, besides letters, digits and symbols
# (Unicode category S: "+", "$", "€"): "C#" is not "C", "50%" is not "50".
_SPELLING_KEEPS = frozenset("#%&@*")


def tukey_fences(q1: float, q3: float) -> tuple[float, float]:
    """Lowest and highest value that is not an outlier, from the quartiles of a column."""
    margin = TUKEY_K * (q3 - q1)
    return q1 - margin, q3 + margin


def is_constant(distinct: int) -> bool:
    """Whether a column with ``distinct`` values, missing ones aside, always says the same."""
    return distinct == 1


# Duplicate rows


def duplicated_rows(df: pd.DataFrame) -> np.ndarray:
    """True on each row equal to an earlier one, ignoring case and spaces in text.

    In two passes (R-P4). A hash of each row over its cheap columns (all but text with many
    distinct values) finds the candidates: comparing fewer columns can only find more
    duplicates. Only those rows are then compared for real, on integer codes per column
    (``values.normalized_codes``), so the costly normalization of a text column of 1 M distinct
    values runs on a few rows. On 3 M rows and 17 columns: 0.7 s, against 3.6 s with codes alone.
    """
    if df.shape[1] == 0 or df.empty:
        return np.zeros(len(df), dtype=bool)
    # By position: a file may repeat a column name.
    cheap = {
        i: _hashable(column)
        for i in range(df.shape[1])
        if not _costly_text(column := df.iloc[:, i])
    }
    if not cheap:
        return _duplicated_codes(df)
    hashes = pd.util.hash_pandas_object(pd.DataFrame(cheap), index=False)
    candidates = np.flatnonzero(hashes.duplicated(keep=False))
    out = np.zeros(len(df), dtype=bool)
    if candidates.size:
        out[candidates] = _duplicated_codes(df.iloc[candidates])
    return out


def _hashable(column: pd.Series) -> np.ndarray | pd.api.extensions.ExtensionArray:
    """Values of ``column`` whose hashes are equal whenever its values are the same to a user:
    text by what it says, 0.0 and -0.0 alike, and every NaN the same one."""
    if vals.is_text(column):
        return vals.normalized_codes(column)
    if ptypes.is_float_dtype(column):
        values = column.to_numpy(dtype="float64", na_value=np.nan) + 0.0
        values[np.isnan(values)] = np.nan
        return values
    return column.array


def _costly_text(column: pd.Series) -> bool:
    """A text column not stored as categories: its distinct values may be as many as its rows."""
    return vals.is_text(column) and not vals.is_category(column)


def _duplicated_codes(df: pd.DataFrame) -> np.ndarray:
    codes = {i: vals.normalized_codes(df.iloc[:, i]) for i in range(df.shape[1])}
    return pd.DataFrame(codes).duplicated().to_numpy()


# Spelling variants


def spelling_groups(values: Iterable[str]) -> list[list[str]]:
    """``values`` (distinct) grouped by what they say: each group is one value and its spellings.

    Groups and their spellings keep the order of ``values``, so counts sorted by frequency give
    the most frequent spelling first. A value with no letter ("-5", "1,5", "?") is a group of
    its own: the punctuation of a number is its meaning.
    """
    groups: dict[str, list[str]] = {}
    for value in values:
        plain = plain_spelling(value)
        letters = any(c.isalpha() for c in plain)
        # The space keeps it apart from the plain spellings, which never start with one.
        groups.setdefault(plain if letters else f" {value}", []).append(value)
    return list(groups.values())


def plain_spelling(text: str) -> str:
    """``text`` without accents, case, punctuation or extra spaces: " A CORUÑA" -> "a coruna".

    Signs and symbols that carry meaning stay: "-5" is not "5", "C++" is not "C", "+34" is not
    "34". A minus is a sign before a digit, not after a letter or digit ("2-5" is a range).
    """
    signed = re.sub(r"(?<![^\W_])[-\u2212](?=\d)", "\u2212", text.casefold())
    kept = []
    for char in unicodedata.normalize("NFKD", signed):
        category = unicodedata.category(char)
        if category == "Mn":  # an accent stored apart from its letter
            continue
        meaningful = char.isalnum() or category[0] == "S" or char in _SPELLING_KEEPS
        kept.append(char if meaningful else " ")
    return " ".join("".join(kept).split())
