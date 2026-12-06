"""Cleaning rulesets: one JSON file with general rules, column rules and limits.

A general rule (``rules``) reads as a sentence: *apply rule to* ``subject`` *whose*
``when`` *is true, do* ``action`` *to* ``scope``. It never names a column, so it works on any
dataset:

- ``subject``: the kind of finding it decides (``SUBJECTS``: missing, outliers, negatives,
  duplicates, infrequent). Other findings take their detector's default.
- ``when`` (optional): one condition, ``measure op value``. The measure is the value itself
  (``value``, only for subjects about values) or a number measured on the finding or its
  column (``column_share``, ``total_share``, ``distinct_share``... see ``MEASURES``); the
  operators are those of column rules (``ops.CHECK_OPS``).
- ``action``: one of the actions of the subject (``SUBJECTS[subject]``) or ``skip``.
- ``scope``: the kind of column it applies to (``SCOPES``): ``all``, or one of ``stats.KINDS``.

A condition on a measure decides the whole finding: every value of it, or none. A condition
on ``value`` decides each value: the action is applied only to the values of the finding that
meet it (``ops.Where``), and the others are left as they are. Example::

    {
      "format": "litmetrics-ruleset",
      "version": 1,
      "name": "survey",
      "description": "Fixes for survey exports",
      "limits": {"max_rows_dropped": 0.05, "max_cells_changed": 0.2},
      "rules": [
        {
          "subject": "missing",
          "when": {"measure": "column_share", "op": "<", "value": 0.05},
          "action": "drop_rows",
          "scope": "all",
          "why": "Few gaps: drop their rows"
        },
        {
          "subject": "outliers",
          "when": {"measure": "value", "op": ">", "value": 1000},
          "action": "set_missing",
          "scope": "number"
        }
      ],
      "column_rules": [
        {"column": "edad", "op": "between", "value": [0, 120]},
        {"column": "fecha_baja", "op": ">=", "other": "fecha_alta"}
      ]
    }

Who decides each finding (``engine.resolve``): the user's decision, then the first rule of the
list that matches, then the detector's default. ``limits`` (the stop-loss) are shares (0-1) of
the rows the rules may drop and of the cells they may change, all together.

The file is written by the app (``ruleset_json``) and read back by one validation
(``ruleset_of``), used by files, uploads, the rules editor and the built-in ruleset. ``format``
and ``version`` identify it: a later format adds a step to ``_MIGRATIONS``.
"""

import json
import operator
import os
import re
import tempfile
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from litmetrics.core.clean import domain
from litmetrics.core.clean.detectors import ACTIONS, SKIP, Finding
from litmetrics.core.clean.ops import CHECK_OPS, COMPARISONS, Check, Scalar
from litmetrics.core.clean.stats import FLAG_METRICS, KINDS, METRICS, ColumnStats

# What ``format`` says in every ruleset file, and the version this code writes.
FORMAT = "litmetrics-ruleset"
VERSION = 1
# Kinds of finding a general rule can decide, with the actions each one offers (besides
# ``SKIP``). Every other finding takes its detector's default.
SUBJECTS: Mapping[str, tuple[str, ...]] = {
    name: ACTIONS[name] for name in ("missing", "outliers", "negatives", "duplicates", "infrequent")
}
# Scope of a rule that applies to columns of any kind (and to findings about whole rows).
ALL = "all"
# Kinds of column a rule can apply to.
SCOPES = (ALL, *KINDS)
# The measure of a condition on each value of the finding.
VALUE = "value"
# Subjects whose findings are values of one column: the only ones a condition on ``value``
# can narrow.
VALUE_SUBJECTS = frozenset({"outliers", "negatives", "infrequent"})
# Measures a condition can test, with what they mean (the editor's help).
MEASURES: Mapping[str, str] = {
    VALUE: "each value of the finding (outliers, negatives, infrequent): only those that meet "
    "the condition get the action",
    "column_share": "cells (or rows) the finding affects / rows (0-1)",
    "total_share": "cells the finding affects / cells of the dataset; rows / rows for "
    "duplicates (0-1)",
    **METRICS,
}
# Operators of a condition on a number measured on the column or the finding.
NUMBER_OPS = (*COMPARISONS, "between")
# Operators of a condition on ``value`` for infrequent categories (text).
_TEXT_OPS = ("==", "!=", "in", "not_in", "pattern")
# Operators of a condition on a true/false measure (``FLAG_METRICS``).
FLAG_OPS = ("==", "!=")
# Comparisons and their functions, for conditions on a measure.
_COMPARE: Mapping[str, Callable[[Any, Any], bool]] = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
    "==": operator.eq, "!=": operator.ne,
}  # fmt: skip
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
# Keys of each part of the file, in the order they are written.
_TOP_KEYS = ("format", "version", "name", "description", "limits", "rules", "column_rules")
_RULE_KEYS = ("subject", "when", "action", "scope", "why")
_CONDITION_KEYS = ("measure", "op", "value")
_COLUMN_RULE_KEYS = ("column", "op", "value", "other")
# Steps that turn a file of one version into the next: version -> function. Empty while
# version 1 is the only one.
_MIGRATIONS: Mapping[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


class RulesetError(ValueError):
    """A ruleset that cannot be used. The message lists every problem, one per line."""


def operators(measure: str) -> tuple[str, ...]:
    """The operators a condition on ``measure`` may use."""
    if measure == VALUE:
        return CHECK_OPS
    return FLAG_OPS if measure in FLAG_METRICS else NUMBER_OPS


@dataclass(frozen=True)
class Totals:
    """Size of the dataset as loaded: what ``total_share`` divides by.

    Attributes:
        rows: Rows.
        cells: Rows x columns.
    """

    rows: int = 0
    cells: int = 0


# Totals of an unknown dataset: ``total_share`` never matches.
NO_TOTALS = Totals()


@dataclass(frozen=True)
class Condition:
    """``measure op value``: ``column_share < 0.05``, ``value > 1000``.

    Attributes:
        measure: One of ``MEASURES``.
        op: One of ``operators(measure)``.
        value: A number or true/false; a (low, high) pair for ``between``; for ``value``,
            what a column rule takes (a tuple for ``in``, a regular expression for
            ``pattern``).
    """

    measure: str
    op: str
    value: Scalar | tuple[Scalar, ...]

    @property
    def per_value(self) -> bool:
        """Whether it tests each value (``value``) instead of the whole finding."""
        return self.measure == VALUE

    @property
    def text(self) -> str:
        """The condition as written in the editor: ``column_share between 0, 0.1``."""
        return f"{self.measure} {self.op} {shown(self.value)}"

    def check(self, column: str) -> Check:
        """The condition on each value of ``column``, as a column rule (``per_value`` only)."""
        return Check(column, self.op, self.value)

    def holds(self, finding: Finding, stats: ColumnStats | None, totals: Totals) -> bool:
        """Whether the measure of ``finding`` meets it. Always true on ``value``: that one is
        tested on each value when the action is applied. False when the measure does not
        apply (a skew of a text column)."""
        if self.per_value:
            return True
        measured = _measure(self.measure, finding, stats, totals)
        if measured is None:
            return False
        if self.op == "between":
            low, high = self.value  # type: ignore[misc]
            return low <= measured <= high
        return _COMPARE[self.op](measured, self.value)


def _measure(
    measure: str, finding: Finding, stats: ColumnStats | None, totals: Totals
) -> float | bool | None:
    rows = stats.rows if stats is not None else totals.rows
    match measure:
        case "column_share":
            return finding.affected / rows if rows else None
        case "total_share":
            whole = totals.rows if finding.unit == "rows" else totals.cells
            if finding.unit == "columns" and totals.rows:
                whole = totals.cells // totals.rows
            return finding.affected / whole if whole else None
        case _:
            return stats.metric(measure) if stats is not None else None


def shown(value: object) -> str:
    """A condition value as typed in the editor: "0, 120", "true", "1000"."""
    if isinstance(value, tuple | list):
        return ", ".join(shown(v) for v in value)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return "" if value is None else str(value)


@dataclass(frozen=True)
class Rule:
    """One general rule of a ruleset. See the module docstring for its JSON form.

    Attributes:
        subject: The kind of finding it decides (one of ``SUBJECTS``).
        action: The action it picks (one of ``SUBJECTS[subject]`` or ``SKIP``).
        scope: Kind of column it applies to (``SCOPES``); ``ALL`` = any.
        when: The condition that must hold, or None (always).
        why: The reason, for the report.
    """

    subject: str
    action: str
    scope: str = ALL
    when: Condition | None = None
    why: str = ""

    @property
    def text(self) -> str:
        """The rule as a sentence: "outliers whose value > 1000: drop_rows (number)"."""
        when = f" whose {self.when.text}" if self.when is not None else ""
        scope = f" in {self.scope} columns" if self.scope != ALL else ""
        return f"{self.subject}{when}: {self.action}{scope}"

    def matches(self, finding: Finding, stats: ColumnStats | None, totals: Totals) -> bool:
        """Whether this rule decides ``finding`` (whose column has ``stats``, if any)."""
        if finding.kind != self.subject or self.action not in finding.actions:
            return False
        if self.scope != ALL and (stats is None or stats.kind != self.scope):
            return False
        return self.when is None or self.when.holds(finding, stats, totals)

    def narrowed(self, finding: Finding) -> Check | None:
        """The check each value of ``finding`` must meet to get the action, or None when the
        rule decides the whole finding."""
        if self.when is None or not self.when.per_value or finding.column is None:
            return None
        return self.when.check(finding.column)


@dataclass(frozen=True)
class Limits:
    """How much the rules and defaults may change, all together, as shares (0-1).

    Decisions the user made count towards them but are never blocked.
    """

    max_rows_dropped: float = 1.0
    max_cells_changed: float = 1.0


@dataclass(frozen=True)
class Ruleset:
    """A parsed ruleset: general rules in order, limits and column rules.

    The engine reads ``rules`` and ``limits``; ``column_rules`` are checked on a dataset only
    after ``domain.applicable`` keeps those it can use.

    ``rules_off`` and ``checks_off`` are the general and the column rules turned off, by their
    text (``Rule.text``, ``Check.text``): rules written the same go together, otherwise the
    next one would do just what the one turned off did. They say how a run uses the ruleset
    and are not part of its file.
    """

    name: str
    rules: tuple[Rule, ...] = ()
    limits: Limits = field(default_factory=Limits)
    description: str = ""
    column_rules: tuple[Check, ...] = ()
    rules_off: frozenset[str] = frozenset()
    checks_off: frozenset[str] = frozenset()

    def decide(
        self, finding: Finding, stats: ColumnStats | None, totals: Totals = NO_TOTALS
    ) -> Rule | None:
        """The first rule that decides ``finding``, or None when none matches. Rules turned
        off decide nothing."""
        return next(
            (
                r
                for r in self.rules
                if r.text not in self.rules_off and r.matches(finding, stats, totals)
            ),
            None,
        )

    def if_on(
        self, finding: Finding, stats: ColumnStats | None, totals: Totals = NO_TOTALS
    ) -> tuple[Rule, ...]:
        """The rules turned off that would decide ``finding``, each if only it were turned
        on: those that match before the first rule in use that does."""
        found: dict[str, Rule] = {}
        for rule in self.rules:
            if not rule.matches(finding, stats, totals):
                continue
            if rule.text not in self.rules_off:
                break
            found.setdefault(rule.text, rule)
        return tuple(found.values())


# Reading


def parse_ruleset(text: str, source: str = "ruleset") -> Ruleset:
    """Read a ruleset from the text of a JSON file.

    Raises:
        RulesetError: The text is not JSON, not a ruleset, or any part of it is invalid (all
            the problems at once).
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise RulesetError(
            f"{source}: not valid JSON (line {error.lineno}: {error.msg})."
        ) from error
    return ruleset_of(data, source)


def ruleset_of(data: Any, source: str = "ruleset") -> Ruleset:
    """Read a ruleset from its JSON form, already parsed (what ``ruleset_dict`` writes).

    Raises:
        RulesetError: As ``parse_ruleset``.
    """
    data = _current_version(data, source)
    problems: list[str] = []
    if unknown := set(data) - set(_TOP_KEYS):
        problems.append(f"Unknown keys: {', '.join(sorted(unknown))}.")
    rules = tuple(
        rule
        for i, raw in enumerate(_listed(data, "rules", problems))
        if (rule := _rule(raw, i, problems)) is not None
    )
    limits = _limits(data.get("limits", {}), problems)
    column_rules = tuple(
        check
        for i, raw in enumerate(_listed(data, "column_rules", problems))
        if (check := _column_rule(raw, i, problems)) is not None
    )
    name, description = data.get("name", source), data.get("description", "")
    for key, value in (("name", name), ("description", description)):
        if not isinstance(value, str):
            problems.append(f"{key} must be text.")
    if problems:
        raise RulesetError(f"{source}:\n" + "\n".join(f"- {p}" for p in problems))
    return Ruleset(name, rules, limits, description, column_rules)


def _current_version(data: Any, source: str) -> dict[str, Any]:
    """``data`` as a ruleset of ``VERSION``, migrated if older.

    Raises:
        RulesetError: It is not a litmetrics ruleset, or one from a newer version.
    """
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise RulesetError(
            f'{source}: not a litmetrics ruleset (no "format": "{FORMAT}"). Rulesets are the '
            "JSON files the Cleaning page saves or downloads."
        )
    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise RulesetError(f"{source}: version must be a whole number from 1, not {version!r}.")
    if version > VERSION:
        raise RulesetError(
            f"{source}: written by a newer litmetrics (version {version}; this one reads up "
            f"to {VERSION})."
        )
    while version < VERSION:
        data = _MIGRATIONS[version](data)
        version += 1
    return data


def _listed(data: Mapping[str, Any], key: str, problems: list[str]) -> list[Any]:
    value = data.get(key, [])
    if not isinstance(value, list):
        problems.append(f"{key} must be a list.")
        return []
    return value


def _rule(raw: Any, index: int, problems: list[str]) -> Rule | None:
    label = f"Rule {index + 1}"
    if not isinstance(raw, dict):
        problems.append(f"{label}: must be an object.")
        return None
    found_before = len(problems)
    missing = [k for k in ("subject", "action") if k not in raw]
    if missing:
        problems.append(f"{label}: missing {', '.join(missing)}.")
        return None
    if unknown := set(raw) - set(_RULE_KEYS):
        problems.append(f"{label}: unknown keys {', '.join(sorted(unknown))}.")
    subject, action, scope = raw["subject"], raw["action"], raw.get("scope", ALL)
    if subject not in SUBJECTS:
        problems.append(f"{label}: unknown subject '{subject}' ({', '.join(SUBJECTS)}).")
    elif action != SKIP and action not in SUBJECTS[subject]:
        allowed = ", ".join((*SUBJECTS[subject], SKIP))
        problems.append(f"{label}: '{subject}' has no action '{action}' ({allowed}).")
    if scope not in SCOPES:
        problems.append(f"{label}: unknown scope '{scope}' ({', '.join(SCOPES)}).")
    elif subject == "duplicates" and scope != ALL:
        problems.append(f"{label}: duplicates are whole rows, not one column: use scope {ALL}.")
    when = None
    if raw.get("when") is not None:
        when = _condition(label, subject, raw["when"], problems)
    why = raw.get("why", "")
    if not isinstance(why, str):
        problems.append(f"{label}: why must be text.")
    if len(problems) > found_before:
        return None
    return Rule(subject, action, scope, when, why)


def _condition(label: str, subject: str, raw: Any, problems: list[str]) -> Condition | None:
    if not isinstance(raw, dict) or set(raw) != set(_CONDITION_KEYS):
        problems.append(f"{label}: the condition has measure, op and value.")
        return None
    measure, op, value = raw["measure"], raw["op"], raw["value"]
    if measure not in MEASURES:
        problems.append(f"{label}: unknown measure '{measure}' ({', '.join(MEASURES)}).")
        return None
    if op not in operators(measure):
        problems.append(f"{label}: {measure} takes {', '.join(operators(measure))}, not '{op}'.")
        return None
    if measure == VALUE:
        if subject not in VALUE_SUBJECTS:
            problems.append(
                f"{label}: {subject} has no value to test; '{VALUE}' is for "
                f"{', '.join(sorted(VALUE_SUBJECTS))}."
            )
            return None
        if value is None or value == "" or value == []:
            problems.append(f"{label}: {VALUE} {op} needs a value.")
            return None
        if subject == "infrequent":
            # Categories are text: compared as text, and only for equality or a pattern.
            if op not in _TEXT_OPS:
                problems.append(f"{label}: infrequent values are text: use {', '.join(_TEXT_OPS)}.")
                return None
            if op != "pattern":
                value = [shown(v) for v in value] if isinstance(value, list) else shown(value)
        elif op != "pattern" and not all(
            map(_number, value if isinstance(value, list | tuple) else [value])
        ):
            problems.append(f"{label}: {subject} are numbers: {VALUE} {op} needs numbers.")
            return None
        try:
            check = domain.check_of({"column": subject, "op": op, "value": value})
        except domain.DomainError as error:
            problems.append(f"{label}: {error}")
            return None
        if op == "pattern" and (wrong := _bad_pattern(check.value)):
            problems.append(f"{label}: {wrong}")
            return None
        return Condition(measure, op, check.value)
    if measure in FLAG_METRICS:
        if not isinstance(value, bool):
            problems.append(f"{label}: {measure} is true or false, not {value!r}.")
            return None
        return Condition(measure, op, value)
    if op == "between":
        if not (isinstance(value, list | tuple) and len(value) == 2 and all(map(_number, value))):
            problems.append(f"{label}: {measure} between needs two numbers: [low, high].")
            return None
        return Condition(measure, op, (float(value[0]), float(value[1])))
    if not _number(value):
        problems.append(f"{label}: {measure} {op} needs a number, not {value!r}.")
        return None
    return Condition(measure, op, float(value))


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _bad_pattern(pattern: Any) -> str:
    """Why ``pattern`` is not a regular expression, or ""."""
    if not isinstance(pattern, str):
        return "pattern needs a regular expression as text."
    try:
        re.compile(pattern)
    except re.error as error:
        return f"'{pattern}' is not a valid pattern ({error})."
    return ""


def condition_value(measure: str, op: str, typed: str) -> Any:
    """The value of a condition, in its JSON form, from what the user typed in the editor.

    ``between`` takes "low, high"; ``in`` / ``not_in`` a list separated by commas;
    ``pattern`` the text as is. A number is read as a number; on ``value``, anything else
    stays text (a category, an ISO date). ``ruleset_of`` then checks it.

    Raises:
        RulesetError: A number was needed and the text is not one.
    """
    text = typed.strip()
    if op == "pattern":
        return text
    parts = [p.strip() for p in text.split(",")] if op in ("between", "in", "not_in") else [text]
    parts = [p for p in parts if p]
    read = [_read_number(p, measure != VALUE) for p in parts]
    if op in ("between", "in", "not_in"):
        return read
    return read[0] if read else None


def _read_number(text: str, strict: bool) -> Any:
    try:
        return float(text)
    except ValueError:
        if strict:
            raise RulesetError(f"'{text}' is not a number.") from None
        return text


def _limits(raw: Any, problems: list[str]) -> Limits:
    if not isinstance(raw, dict):
        problems.append("limits must be an object.")
        return Limits()
    values = {}
    for name in ("max_rows_dropped", "max_cells_changed"):
        value = raw.get(name, 1.0)
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
            problems.append(f"limits: {name} must be a share from 0 to 1, not {value!r}.")
            value = 1.0
        values[name] = float(value)
    if unknown := set(raw) - set(values):
        problems.append(f"limits: unknown keys {', '.join(sorted(unknown))}.")
    return Limits(**values)


def _column_rule(raw: Any, index: int, problems: list[str]) -> Check | None:
    label = f"Column rule {index + 1}"
    if not isinstance(raw, dict):
        problems.append(f"{label}: must be an object.")
        return None
    if unknown := set(raw) - set(_COLUMN_RULE_KEYS):
        problems.append(f"{label}: unknown keys {', '.join(sorted(unknown))}.")
        return None
    for key in ("column", "other"):
        if key in raw and (not isinstance(raw[key], str) or not raw[key]):
            problems.append(f"{label}: {key} must be the name of a column.")
            return None
    if "column" not in raw:
        problems.append(f"{label}: missing column.")
        return None
    try:
        return domain.check_of(raw)
    except domain.DomainError as error:
        problems.append(f"{label} ({raw['column']}): {error}")
        return None


# Writing


def ruleset_dict(ruleset: Ruleset) -> dict[str, Any]:
    """``ruleset`` in its JSON form, keys in a fixed order: what ``ruleset_of`` reads back."""
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": ruleset.name,
        "description": ruleset.description,
        "limits": {
            "max_rows_dropped": ruleset.limits.max_rows_dropped,
            "max_cells_changed": ruleset.limits.max_cells_changed,
        },
        "rules": [rule_dict(rule) for rule in ruleset.rules],
        "column_rules": [domain.to_dict(check) for check in ruleset.column_rules],
    }


def rule_dict(rule: Rule) -> dict[str, Any]:
    """One general rule in its JSON form (an item of ``rules``)."""
    when = rule.when
    return {
        "subject": rule.subject,
        "when": None
        if when is None
        else {
            "measure": when.measure,
            "op": when.op,
            "value": list(when.value) if isinstance(when.value, tuple) else when.value,
        },
        "action": rule.action,
        "scope": rule.scope,
        "why": rule.why,
    }


def ruleset_json(ruleset: Ruleset) -> str:
    """``ruleset`` as the text of its file: indented, so it reads and compares well."""
    return json.dumps(ruleset_dict(ruleset), ensure_ascii=False, indent=2) + "\n"


def file_stem(name: str) -> str:
    """The file name (without ``.json``) of a ruleset called ``name``: "Mi receta" ->
    "mi-receta". Accents are dropped and anything but letters and digits becomes "-".

    Raises:
        RulesetError: Nothing is left of the name, or it is a built-in ruleset's.
    """
    stem = _stem_of(name)
    if not stem:
        raise RulesetError("Give the ruleset a name with some letters or digits.")
    if _reserved(stem):
        raise RulesetError(f"'{stem}' is a ruleset included in litmetrics: pick another name.")
    return stem


def _reserved(stem: str) -> bool:
    """Whether ``stem`` is the file stem of a built-in ruleset, shipped or to come."""
    return stem == _stem_of(EMPTY) or _BUILT_IN_NAME.fullmatch(stem) is not None


def _stem_of(name: str) -> str:
    """``name`` as a file stem, without the check of reserved names (``file_stem``)."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", plain.casefold()).strip("-")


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
    """Write ``ruleset`` to ``path`` (its folder created if needed) through a temporary file
    in the same folder, renamed at the end: a failure never leaves half a ruleset where a good
    one was.

    Raises:
        RulesetError: The file cannot be written.
    """
    folder = path.parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=folder, prefix=f".{path.stem}-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                out.write(ruleset_json(ruleset))
            os.replace(temporary, path)
        finally:
            # Gone after the rename; left only when writing failed.
            Path(temporary).unlink(missing_ok=True)
    except OSError as error:
        raise RulesetError(f"{path}: cannot be written ({error.strerror}).") from error


# Files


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


def delete_ruleset(folder: Path, stem: str) -> None:
    """Delete the saved ruleset ``<stem>.json`` of ``folder`` (a key of ``user_rulesets``).
    Already gone (deleted from another tab) is not an error.

    Raises:
        RulesetError: ``stem`` is a built-in ruleset's or not a file stem (a path), or the
            file cannot be deleted.
    """
    # Any stem a file in the folder may have ("My-ruleset", put there by hand), but no path.
    if not stem or Path(stem).name != stem or stem.startswith(".") or _reserved(_stem_of(stem)):
        raise RulesetError(f"'{stem}' is not a saved ruleset.")
    path = folder / f"{stem}.json"
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        raise RulesetError(f"{path}: cannot be deleted ({error.strerror}).") from error


def user_rulesets(folder: Path) -> dict[str, Path]:
    """Ruleset files in ``folder`` (``CleanConfig.rulesets_dir``) by file stem; {} if none."""
    if not folder.is_dir():
        return {}
    return {p.stem: p for p in sorted(folder.glob("*.json")) if not _reserved(p.stem)}
