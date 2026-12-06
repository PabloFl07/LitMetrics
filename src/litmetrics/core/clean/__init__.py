"""Cleaning: detect what is wrong in a dataset and fix it, decided by the user and rulesets.

Modules, from the bottom up:

    values.py       work on distinct values and category codes instead of rows
    ops.py          operations (frozen, JSON, hashable) and ``Check`` (domain conditions)
    stats.py        ``ColumnStats`` per column, updated only where an operation changed data
    detectors.py    ``Finding``s per kind, the fixed ``STAGES`` and the ``ACTIONS`` of each kind
    domain.py       column rules (``Check``): read from the editor, kept when a dataset fits
    ruleset.py       rulesets as JSON: general rules (subject, condition, action, scope),
                    column rules and limits; read, validated, written and saved
    checkpoints.py  chained state keys; memory and disk stores
    engine.py       ``Cleaner.run``: stages, decisions (user > rules > default), limits
    report.py       report of a run as JSON, Markdown and HTML

Nothing here imports streamlit.
"""

from litmetrics.core.clean.engine import Cleaner, CleanRun, Step, replay
from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import (
    Ruleset,
    RulesetError,
    built_in_ruleset,
    empty_ruleset,
    parse_ruleset,
    ruleset_json,
)

__all__ = [
    "Check",
    "CleanRun",
    "Cleaner",
    "Ruleset",
    "RulesetError",
    "Step",
    "built_in_ruleset",
    "empty_ruleset",
    "parse_ruleset",
    "replay",
    "ruleset_json",
]
