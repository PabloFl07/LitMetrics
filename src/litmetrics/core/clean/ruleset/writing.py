"""``Ruleset`` -> JSON, with its keys in a fixed order: what ``reading.ruleset_of`` reads back."""

import json
from typing import Any

from litmetrics.core.clean import domain
from litmetrics.core.clean.ruleset.model import Rule, Ruleset
from litmetrics.core.clean.ruleset.reading import FORMAT, VERSION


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
