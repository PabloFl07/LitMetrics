"""Report of a cleaning run: what was found, what was applied, who decided it and why, and how
each column was before and after. As JSON, Markdown and HTML.

The report is for reviewing a result. It is not a ruleset: it names this dataset's columns and
values, so it is never applied to another dataset (that is what rulesets are for).
"""

import json
import math
from typing import Any

from litmetrics.core import rendering
from litmetrics.core.clean.engine import CleanRun
from litmetrics.core.clean.stats import ColumnStats
from litmetrics.core.clean.steps import Step
from litmetrics.core.clean.vocabulary import Status
from litmetrics.core.measures import rounded


def _plain(value: object) -> Any:
    """A JSON value: numbers as numbers; dates, infinity (JSON has none) and the rest as text."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return rounded(value, value, decimals=6, digits=6)
    return str(value)


def _column(stats: ColumnStats | None) -> dict[str, Any] | None:
    if stats is None:
        return None
    return {
        "kind": stats.kind,
        "rows": stats.rows,
        "missing": stats.missing,
        "distinct": stats.distinct,
        "min": _plain(stats.min),
        "max": _plain(stats.max),
        "mean": _plain(stats.mean),
    }


def build(run: CleanRun) -> dict[str, Any]:
    """The report as plain data (what ``render_json`` writes and the templates read)."""
    names = list(run.before) + [n for n in run.after if n not in run.before]
    rows_before = next(iter(run.before.values())).rows if run.before else 0
    applied = [s for s in run.steps if s.applied]
    return {
        "dataset_id": run.dataset_id,
        "ruleset": run.ruleset,
        "limits": {
            "max_rows_dropped": run.limits.max_rows_dropped,
            "max_cells_changed": run.limits.max_cells_changed,
        },
        "summary": {
            "rows_before": rows_before,
            "rows_after": len(run.df),
            "columns_before": len(run.before),
            "columns_after": run.df.shape[1],
            "findings": len(run.steps),
            "applied": len(applied),
            "rows_dropped": run.rows_dropped,
            "cells_changed": run.cells_changed,
            "seconds": round(run.timings.get("total", 0.0), 3),
        },
        "steps": [
            {
                "stage": s.stage,
                "finding": s.finding.key,
                "title": s.finding.title,
                "reason": s.finding.reason,
                "affected": s.finding.affected,
                "unit": s.finding.unit,
                "action": s.action,
                "action_label": _label(s),
                "status": s.status,
                "decided_by": s.decided_by,
                "rule": s.rule,
                "why": s.why,
                # Numbers (from 1, as listed) of the earlier steps that changed its result.
                "after": [influence.step + 1 for influence in s.after],
            }
            for s in run.steps
        ],
        "columns": [
            {"name": n, "before": _column(run.before.get(n)), "after": _column(run.after.get(n))}
            for n in names
        ],
    }


def _label(step: Step) -> str:
    """What was done, for the report: the action applied, or why nothing was."""
    if step.status == Status.APPLIED:
        choice = step.finding.choice(step.action)
        return choice.label if choice is not None else step.action
    other = {
        Status.LEFT: "Left as it is",
        Status.PENDING: "Nothing: not decided",
        Status.OFF: "Nothing: rule turned off",
        Status.UNCHECKED: "Not checked",
    }
    if step.status in other:
        return other[step.status]
    choice = step.finding.choice(step.chosen)
    label = choice.label if choice is not None else step.chosen
    return f"Not applied ({label})"


# From the report's data (``build``): what a saved report (``history``) is rendered from, so
# it can be downloaded in any format without the run, whose DataFrames are gone.


def render_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1)


def render_markdown(data: dict[str, Any]) -> str:
    """The report as Markdown, with the filters of the data quality report (``code``...)."""
    env = rendering.markdown_environment()
    return env.get_template("clean_report.md.j2").render(report=data)


def render_html(data: dict[str, Any]) -> str:
    """The report as a standalone HTML page."""
    return rendering.html_environment().get_template("clean_report.html.j2").render(report=data)
