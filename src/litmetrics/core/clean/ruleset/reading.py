"""JSON -> ``Ruleset``, checked in full: files, uploads, the rules editor and the built-in rulesets
all go through ``ruleset_of``, which reports every problem at once.
"""

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from litmetrics.core.clean import domain
from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset.model import (
    ALL,
    MEASURES,
    SCOPES,
    SUBJECTS,
    VALUE,
    VALUE_SUBJECTS,
    Condition,
    Limits,
    Rule,
    Ruleset,
    operators,
    shown,
)
from litmetrics.core.clean.stats import FLAG_METRICS
from litmetrics.core.clean.vocabulary import Action, Kind
from litmetrics.core.jsondata import Migrations, at_version

# What ``format`` says in every ruleset file, and the version this code writes.
FORMAT = "litmetrics-ruleset"
VERSION = 1
# Keys of each part of the file, in the order they are written.
_TOP_KEYS = ("format", "version", "name", "description", "limits", "rules", "column_rules")
_RULE_KEYS = ("subject", "when", "action", "scope", "why")
_CONDITION_KEYS = ("measure", "op", "value")
# Operators of a condition on ``value`` for infrequent categories (text).
_TEXT_OPS = ("==", "!=", "in", "not_in", "pattern")
# Steps that turn a file of one version into the next: version -> function. Empty while
# version 1 is the only one.
_MIGRATIONS: Migrations = {}


class RulesetError(ValueError):
    """A ruleset that cannot be used. The message lists every problem, one per line.

    Attributes:
        problems: The problems on their own, when the ruleset was read and parts of it are
            invalid; () when it could not be read at all.
    """

    def __init__(self, message: str, problems: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.problems = problems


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
        listed = "\n".join(f"- {p}" for p in problems)
        raise RulesetError(f"{source}:\n{listed}", tuple(problems))
    return Ruleset(name, rules, limits, description, column_rules)


def with_rules(ruleset: Ruleset, rules: list[Any], limits: dict[str, Any]) -> Ruleset:
    """``ruleset`` with other general rules and limits, given in their JSON form (what an
    editor builds) and checked as those of a file. The rest of it stays.

    Raises:
        RulesetError: As ``parse_ruleset``; its ``problems`` number the rules from 1.
    """
    data = {"format": FORMAT, "version": VERSION, "rules": rules, "limits": limits}
    edited = ruleset_of(data, ruleset.name)
    return replace(ruleset, rules=edited.rules, limits=edited.limits)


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
    try:
        return at_version(data, VERSION, _MIGRATIONS)
    except ValueError as error:
        raise RulesetError(f"{source}: {error}") from error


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
    elif action != Action.SKIP and action not in SUBJECTS[subject]:
        allowed = ", ".join((*SUBJECTS[subject], Action.SKIP))
        problems.append(f"{label}: '{subject}' has no action '{action}' ({allowed}).")
    if scope not in SCOPES:
        problems.append(f"{label}: unknown scope '{scope}' ({', '.join(SCOPES)}).")
    elif subject == Kind.DUPLICATES and scope != ALL:
        problems.append(f"{label}: duplicates are whole rows, not one column: use scope {ALL}.")
    when = None
    if raw.get("when") is not None:
        when = _condition(label, subject, raw["when"], problems)
    why = raw.get("why", "")
    if not isinstance(why, str):
        problems.append(f"{label}: why must be text.")
    if len(problems) > found_before:
        return None
    return Rule(Kind(subject), Action(action), scope, when, why)


def _condition(label: str, subject: str, raw: Any, problems: list[str]) -> Condition | None:
    """The condition of a rule, or None with its problem added to ``problems``."""
    try:
        return _condition_of(subject, raw)
    except domain.DomainError as error:
        problems.append(f"{label}: {error}")
        return None


def _condition_of(subject: str, raw: Any) -> Condition:
    """A condition from its JSON form, with its value as ``Condition`` holds it.

    Raises:
        domain.DomainError: It has other keys, an unknown measure or operator, or a value the
            measure does not take.
    """
    if not isinstance(raw, dict) or set(raw) != set(_CONDITION_KEYS):
        raise domain.DomainError("the condition has measure, op and value.")
    measure, op, value = raw["measure"], raw["op"], raw["value"]
    if measure not in MEASURES:
        raise domain.DomainError(f"unknown measure '{measure}' ({', '.join(MEASURES)}).")
    if op not in operators(measure):
        raise domain.DomainError(f"{measure} takes {', '.join(operators(measure))}, not '{op}'.")
    if measure == VALUE:
        return Condition(measure, op, _tested_value(subject, op, value))
    return Condition(measure, op, _measured_value(measure, op, value))


def _tested_value(subject: str, op: str, value: Any) -> Any:
    """The value of a condition on each value of the finding: what a column rule takes."""
    if subject not in VALUE_SUBJECTS:
        raise domain.DomainError(
            f"{subject} has no value to test; '{VALUE}' is for {', '.join(sorted(VALUE_SUBJECTS))}."
        )
    if value is None or value in ("", []):
        raise domain.DomainError(f"{VALUE} {op} needs a value.")
    listed = value if isinstance(value, list | tuple) else [value]
    if subject == Kind.INFREQUENT:
        # Categories are text: compared as text, and only for equality or a pattern.
        if op not in _TEXT_OPS:
            raise domain.DomainError(f"infrequent values are text: use {', '.join(_TEXT_OPS)}.")
        if op != "pattern":
            value = [shown(v) for v in value] if isinstance(value, list) else shown(value)
    elif op != "pattern" and not all(map(_number, listed)):
        raise domain.DomainError(f"{subject} are numbers: {VALUE} {op} needs numbers.")
    return domain.check_value(op, value)


def _measured_value(measure: str, op: str, value: Any) -> Any:
    """The value a number or true/false measured on the finding is compared with."""
    if measure in FLAG_METRICS:
        if not isinstance(value, bool):
            raise domain.DomainError(f"{measure} is true or false, not {value!r}.")
        return value
    if op == "between":
        if not (isinstance(value, list | tuple) and len(value) == 2 and all(map(_number, value))):
            raise domain.DomainError(f"{measure} between needs two numbers: [low, high].")
        return float(value[0]), float(value[1])
    if not _number(value):
        raise domain.DomainError(f"{measure} {op} needs a number, not {value!r}.")
    return float(value)


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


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
    try:
        return domain.check_of(raw)
    except domain.DomainError as error:
        name = raw.get("column")
        problems.append(f"{label} ({name}): {error}" if name else f"{label}: {error}")
        return None
