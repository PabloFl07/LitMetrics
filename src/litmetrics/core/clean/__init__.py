"""Cleaning: detect what is wrong in a dataset and fix it, decided by the user and rulesets.

Modules, from the bottom up:

    vocabulary.py   the closed lists of ids: stages, kinds of finding, actions, outcomes
    ops.py          operations (frozen, JSON, hashable) and ``Check`` (domain conditions)
    stats.py        ``ColumnStats`` per column, updated only where an operation changed data
    findings.py     ``Finding``, what a detector returns, and the ``Choice``s to solve it
    detectors/      the detectors by stage, the fixed ``STAGES`` and the ``ACTIONS`` of each kind
    domain.py       column rules (``Check``): read from the editor, kept when a dataset fits
    ruleset/        rulesets as JSON: general rules (subject, condition, action, scope),
                    column rules and limits; read, validated, written and saved
    checkpoints.py  chained state keys, and the store of states and findings
    steps.py        ``Step``: one finding of a run and what was done about it
    engine.py       ``Cleaner.run``: stages, decisions (user > rules > default), limits
    result.py       the result of a run as a dataset, to use or export
    report.py       report of a run as JSON, Markdown and HTML
    history.py      reports kept to look at again

Nothing here imports streamlit.
"""

from litmetrics.core.clean.engine import Cleaner, CleanRun, replay
from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import (
    Ruleset,
    RulesetError,
    built_in_ruleset,
    empty_ruleset,
    parse_ruleset,
    ruleset_json,
)
from litmetrics.core.clean.steps import Step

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
