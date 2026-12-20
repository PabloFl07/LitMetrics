"""Rules of the Cleaning page as plain English: "Drop the rows with missing values when they
are less than 5% of the column", "edad must be between 0 and 120".

A sentence is a tuple of ``Part``s, each with a role (the verb of the action, a value, a column
name, plain text), so the UI can draw each role its own way without parsing the text back;
``plain`` joins them. The vocabulary is closed (``SUBJECTS``, ``MEASURES``, the operators), so
every rule a ruleset can hold has its sentence; a measure or action added later without a
phrase here still reads, in the technical form of the editor.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from litmetrics.core.clean.detectors import OTHER
from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import ALL, Condition, Rule
from litmetrics.core.clean.vocabulary import Action, Kind

type Role = Literal["text", "verb", "value", "column"]


@dataclass(frozen=True)
class Part:
    """A piece of a sentence.

    Attributes:
        text: What it says.
        role: ``verb`` (the word that says what the action does), ``value`` (a number or text
            of a condition), ``column`` (a column name) or ``text`` (the words around them).
    """

    text: str
    role: Role = "text"


type Sentence = tuple[Part, ...]

# What a rule decides, as the noun of its sentence, by subject.
_NOUNS: Mapping[str, str] = {
    Kind.MISSING: "missing values",
    Kind.OUTLIERS: "outliers",
    Kind.NEGATIVES: "negative values",
    Kind.DUPLICATES: "duplicate rows",
    Kind.INFREQUENT: "infrequent categories",
}
# Kinds of column of a scope, as in "in number columns"; "other" reads better spelled out.
_SCOPES: Mapping[str, str] = {"other": "columns of other types"}
# Operator before the value of a condition on each value ("outliers above 1000").
_VALUE_OPS: Mapping[str, str] = {
    ">": "above", ">=": "of at least", "<": "below", "<=": "of at most",
    "==": "equal to", "!=": "other than", "in": "among", "not_in": "other than",
    "pattern": "matching the pattern",
}  # fmt: skip
# Operator before an amount ("more than 2%"), in the conditions on a whole finding or column.
_AMOUNT_OPS: Mapping[str, str] = {
    ">": "more than", ">=": "at least", "<": "less than", "<=": "at most",
    "==": "exactly", "!=": "other than",
}  # fmt: skip
# Operator of a column rule ("must be at least 0", "must be one of a, b").
_CHECK_OPS: Mapping[str, str] = {
    ">": "greater than", ">=": "at least", "<": "less than", "<=": "at most",
    "==": "equal to", "!=": "different from", "in": "one of", "not_in": "none of",
    "pattern": "matching the pattern",
}  # fmt: skip
# Conditions on a whole finding or its column: the words before and after the amount. The
# shares (0-1) are shown as percentages (``_SHARES``).
_MEASURES: Mapping[str, tuple[str, str]] = {
    "column_share": ("they are", "of the column"),
    "total_share": ("they are", "of the dataset"),
    "rows": ("the dataset has", "rows"),
    "missing": ("the column has", "missing values"),
    "missing_share": ("", "of the column is missing"),
    "distinct": ("the column has", "distinct values"),
    "distinct_share": ("", "of its values are distinct"),
    "top_share": ("its most frequent value is", "of the values"),
    "skew": ("its skewness is", ""),
    "nonnegative_share": ("", "of its values are 0 or more"),
}
# Measures that are shares (0-1), shown as percentages.
_SHARES = frozenset(
    {"column_share", "total_share", "missing_share", "distinct_share", "top_share",
     "nonnegative_share"}
)  # fmt: skip
# Rows of a finding on whole rows (duplicates) are a share "of the rows", not of a column.
_ROW_SUBJECTS = frozenset({Kind.DUPLICATES})
# Dates are written as ISO text in conditions: shown as they are, not quoted as text.
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}([ T][\d:.]+)?")


def plain(sentence: Sentence) -> str:
    """The sentence as plain text."""
    return "".join(part.text for part in sentence)


def rule_sentence(rule: Rule) -> Sentence:
    """``rule`` as an English sentence: the action first, then what it applies to, the
    condition and the kind of column.

    "Make outliers above 1000 missing in number columns"; "Leave negative values as they are
    when they are more than 2% of the column".
    """
    noun: list[Part] = [Part(_NOUNS.get(rule.subject, rule.subject))]
    when: list[Part] = []
    if rule.when is not None and rule.when.per_value:
        noun += _per_value(rule.when)
    elif rule.when is not None:
        when = [Part(" when "), *_on_finding(rule.when, rule.subject)]
    parts = _action(rule.action, rule.subject, noun)
    if rule.scope != ALL:
        parts.append(Part(f" in {_SCOPES.get(rule.scope, f'{rule.scope} columns')}"))
    return (*parts, *when)


def check_sentence(check: Check) -> Sentence:
    """A column rule as an English sentence: "edad must be between 0 and 120",
    "fecha_baja must be at least fecha_alta"."""
    head = [Part(check.column, "column"), Part(" must be ")]
    if check.other is not None:
        return (*head, Part(f"{_CHECK_OPS.get(check.op, check.op)} "), Part(check.other, "column"))
    if check.op == "between":
        return (*head, Part("between "), *_pair(check.value))
    if check.op == "pattern":
        return (*head[:1], Part(" must match the pattern "), Part(_value(check.value), "value"))
    return (*head, Part(f"{_CHECK_OPS.get(check.op, check.op)} "), *_values(check.value))


# Pieces of a rule


def _action(action: str, subject: str, noun: list[Part]) -> list[Part]:
    """The action with the thing it is done to: "Drop the rows with" + noun."""
    match action:
        case Action.SKIP:
            return [Part("Leave", "verb"), Part(" "), *noun, Part(" as they are")]
        case Action.DROP_ROWS if subject in _ROW_SUBJECTS:
            return [Part("Drop", "verb"), Part(" "), *noun]
        case Action.DROP_ROWS:
            return [Part("Drop", "verb"), Part(" the rows with "), *noun]
        case Action.SET_MISSING:
            return [Part("Make", "verb"), Part(" "), *noun, Part(" missing")]
        case Action.CLIP:
            return [Part("Move", "verb"), Part(" "), *noun, Part(" to the nearest limit")]
        case Action.GROUP:
            return [Part("Group", "verb"), Part(" "), *noun, Part(f' as "{OTHER}"')]
        case Action.FILL_MEAN | Action.FILL_MEDIAN:
            return [Part("Fill", "verb"), Part(" "), *noun, Part(f" with the {action[5:]}")]
        case Action.FILL_MODE:
            return [Part("Fill", "verb"), Part(" "), *noun, Part(" with the most frequent value")]
        case _:
            return [Part(action, "verb"), Part(" "), *noun]


def _per_value(when: Condition) -> list[Part]:
    """The condition on each value, after the noun: " above 1000", " between 0 and 10"."""
    if when.op == "between":
        return [Part(" between "), *_pair(when.value)]
    return [Part(f" {_VALUE_OPS.get(when.op, when.op)} "), *_values(when.value)]


def _on_finding(when: Condition, subject: str) -> list[Part]:
    """The condition on the whole finding or its column, after "when"."""
    if when.measure == "mean_representative":
        close = when.value is True if when.op == "==" else when.value is not True
        return [Part(f"its mean is {'close to' if close else 'far from'} the median")]
    if when.measure not in _MEASURES:
        return [Part(f"{when.measure} {when.op} "), *_values(when.value)]
    before, after = _MEASURES[when.measure]
    if when.measure == "column_share" and subject in _ROW_SUBJECTS:
        after = "of the rows"
    share = when.measure in _SHARES
    if when.op == "between":
        amount = [Part("between "), *_pair(when.value, share)]
    else:
        amount = [Part(f"{_AMOUNT_OPS.get(when.op, when.op)} "), *_values(when.value, share)]
    return [
        *([Part(f"{before} ")] if before else []),
        *amount,
        *([Part(f" {after}")] if after else []),
    ]


# Values


def _pair(value: object, share: bool = False) -> list[Part]:
    """``(low, high)`` as "low and high"."""
    low, high = value if isinstance(value, tuple | list) else (value, value)
    return [Part(_value(low, share), "value"), Part(" and "), Part(_value(high, share), "value")]


def _values(value: object, share: bool = False) -> list[Part]:
    """One value, or a list as "a, b or c"."""
    if not isinstance(value, tuple | list):
        return [Part(_value(value, share), "value")]
    parts: list[Part] = []
    for i, item in enumerate(value):
        if i:
            parts.append(Part(" or " if i == len(value) - 1 else ", "))
        parts.append(Part(_value(item, share), "value"))
    return parts


def _value(value: object, share: bool = False) -> str:
    """A value as read: shares as percentages, whole floats without ``.0``, text quoted
    (dates not)."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int | float):
        number = value * 100 if share else value
        text = f"{number:g}" if isinstance(number, float) else str(number)
        return f"{text}%" if share else text
    if isinstance(value, str) and not _ISO_DATE.fullmatch(value):
        return f'"{value}"'
    return str(value)
