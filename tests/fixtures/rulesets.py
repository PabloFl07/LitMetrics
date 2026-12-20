"""Rulesets for the cleaning tests, built as the JSON the app writes (``core/clean/ruleset/``).

``rule`` and ``ruleset`` give dicts with every key filled, so a test changes only the part it is
about. ``FILL_RULES`` are two rules that fill the missing values of number columns two ways:
both match a column with few gaps and a representative mean, so their order decides. They are
the subject of the tests on who decides.
"""

from typing import Any

from litmetrics.core.clean.ruleset.reading import FORMAT, VERSION


def rule(**fields: Any) -> dict[str, Any]:
    """A valid general rule (missing values filled with the mean), with ``fields`` changed."""
    base: dict[str, Any] = {
        "subject": "missing",
        "when": None,
        "action": "fill_mean",
        "scope": "all",
        "why": "",
    }
    return base | fields


def ruleset(**fields: Any) -> dict[str, Any]:
    """A valid ruleset file with no rules and no limits, with ``fields`` changed."""
    base: dict[str, Any] = {
        "format": FORMAT,
        "version": VERSION,
        "name": "test",
        "description": "",
        "limits": {"max_rows_dropped": 1.0, "max_cells_changed": 1.0},
        "rules": [],
        "column_rules": [],
    }
    return base | fields


def when(measure: str, op: str, value: Any) -> dict[str, Any]:
    """The condition of a rule."""
    return {"measure": measure, "op": op, "value": value}


# Two rules for the missing values of number columns: the mean when it describes the column,
# else the median. Both match a column whose mean is representative: the first one decides.
FILL_RULES = (
    rule(
        scope="number",
        when=when("mean_representative", "==", True),
        action="fill_mean",
        why="The mean describes the column",
    ),
    rule(scope="number", when=when("column_share", "<", 0.05), action="fill_median"),
)
