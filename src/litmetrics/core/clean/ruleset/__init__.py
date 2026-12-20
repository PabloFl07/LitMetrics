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
- ``scope``: the kind of column it applies to (``SCOPES``): ``all``, or one of ``values.KINDS``.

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
and ``version`` identify it: a later format adds a step to ``reading._MIGRATIONS``.

Modules: ``model`` (``Ruleset``, ``Rule``, ``Condition`` and what they decide), ``reading`` (JSON ->
ruleset, with every problem at once), ``writing`` (ruleset -> JSON) and ``saved`` (the built-in
rulesets and the folder of the ones the user saves).
"""

from litmetrics.core.clean.ruleset.model import (
    ALL,
    FLAG_OPS,
    MEASURES,
    NO_TOTALS,
    NUMBER_OPS,
    SCOPES,
    SUBJECTS,
    VALUE,
    VALUE_SUBJECTS,
    Condition,
    Limits,
    Rule,
    Ruleset,
    Totals,
    operators,
    shown,
)
from litmetrics.core.clean.ruleset.reading import (
    RulesetError,
    condition_value,
    parse_ruleset,
    ruleset_of,
    with_rules,
)
from litmetrics.core.clean.ruleset.saved import (
    DEFAULT,
    EMPTY,
    built_in_ruleset,
    built_in_rulesets,
    delete_ruleset,
    empty_ruleset,
    file_stem,
    load_ruleset,
    ruleset_path,
    save_ruleset,
    update_ruleset,
    user_rulesets,
)
from litmetrics.core.clean.ruleset.writing import (
    rule_dict,
    ruleset_dict,
    ruleset_json,
)

__all__ = [
    "ALL",
    "DEFAULT",
    "EMPTY",
    "FLAG_OPS",
    "MEASURES",
    "NO_TOTALS",
    "NUMBER_OPS",
    "SCOPES",
    "SUBJECTS",
    "VALUE",
    "VALUE_SUBJECTS",
    "Condition",
    "Limits",
    "Rule",
    "Ruleset",
    "RulesetError",
    "Totals",
    "built_in_ruleset",
    "built_in_rulesets",
    "condition_value",
    "delete_ruleset",
    "empty_ruleset",
    "file_stem",
    "load_ruleset",
    "operators",
    "parse_ruleset",
    "rule_dict",
    "ruleset_dict",
    "ruleset_json",
    "ruleset_of",
    "ruleset_path",
    "save_ruleset",
    "shown",
    "update_ruleset",
    "user_rulesets",
    "with_rules",
]
