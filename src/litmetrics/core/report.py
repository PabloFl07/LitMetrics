"""Data quality report of a dataset, as a Markdown file: what the Issues tab of Profile shows,
with why each issue matters and what to do about it.

``issues_report`` renders ``templates/issues_report.md.j2`` from results the Profile page has
already computed (the base pass, the schema and the issues): it reads no row of the data, so it
is cheap (R-P6). The words that describe each kind of issue come from ``profile.ISSUE_INFO``.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from litmetrics.core import files, rendering
from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.profile import (
    ISSUE_INFO,
    SEVERITIES,
    BaseProfile,
    CorrelationMethod,
    Issue,
    IssueKind,
)
from litmetrics.core.schema import IDENTIFIER_MIN_DISTINCT, IDENTIFIER_MIN_ROWS, Schema

# Template of the report, in ``core/templates/``.
_TEMPLATE = "issues_report.md.j2"
# MIME type of the report, for the download.
MIME = "text/markdown"


@dataclass(frozen=True)
class ReportSettings:
    """How the issues were found, written in the "Method" section.

    Attributes:
        high_missing_pct: A column with more missing values than this (%) is an issue.
        high_correlation: A pair with a larger absolute correlation is an issue.
        correlation_method: Method of the correlation the issues come from.
        sample_rows: Rows of the sample the correlation was computed on; None if it used
            every row.
        seed: Seed of that sample.
        correlation_columns: Numeric columns the correlation compared.
        numeric_columns: Numeric non-constant columns of the dataset, compared or not.
    """

    high_missing_pct: float
    high_correlation: float
    correlation_method: CorrelationMethod
    sample_rows: int | None
    seed: int
    correlation_columns: int
    numeric_columns: int


@dataclass(frozen=True)
class ReportHeader:
    """What the report says of itself and of the dataset as a whole.

    Attributes:
        memory: Memory used by the dataset, already written for the user ("12.4 MB").
        generated_at: When the report is made.
        version: Version of LitMetrics.
        part: Table or sheet of a file with several, added to the title.
        skipped: Columns the user left out of the profile.
    """

    memory: str
    generated_at: datetime
    version: str
    part: str | None = None
    skipped: tuple[str, ...] = ()


def issues_report(
    dataset: LoadedDataset,
    base: BaseProfile,
    schema: Schema,
    issues: Sequence[Issue],
    settings: ReportSettings,
    header: ReportHeader,
) -> str:
    """The data quality report of ``dataset`` as Markdown.

    Args:
        dataset: The dataset described, without the skipped columns.
        base: ``base_profile`` of ``dataset``.
        schema: Schema of ``dataset``.
        issues: ``detect_issues`` of the same data, in any order: the report sorts them by
            severity and groups those of one kind, keeping their order within it.
        settings: Thresholds and sampling the issues were found with.
    """
    kinds = list(ISSUE_INFO)
    ranked = sorted(issues, key=lambda i: (SEVERITIES.index(i.info.severity), kinds.index(i.kind)))
    by_severity = Counter(issue.info.severity for issue in ranked)
    unparsed = {c: n for c, n in dataset.unparsed.items() if c in dataset.df.columns}
    changed = {c: text for c, text in dataset.changed.items() if c in dataset.df.columns}
    context: dict[str, Any] = {
        "version": header.version,
        "generated_at": header.generated_at.strftime("%Y-%m-%d %H:%M"),
        "dataset": {
            "title": f"{dataset.name} ({header.part})" if header.part else dataset.name,
            "name": dataset.name,
            "format": dataset.format,
            "details": dict(dataset.details),
        },
        "base": base,
        "n_columns": len(schema.columns),
        "memory": header.memory,
        "skipped": header.skipped,
        "rows_with_missing_pct": (
            100 * base.rows_with_missing / base.n_rows if base.n_rows else 0.0
        ),
        "counts": [f"{by_severity[s]} {s}" for s in SEVERITIES if by_severity[s]],
        "issues": ranked,
        "groups": _by_kind(ranked),
        "unparsed": unparsed,
        "changed": changed,
        "sections": _sections(issues=bool(ranked), changes=bool(unparsed or changed)),
        "columns": _columns(base, schema, ranked),
        "settings": settings,
        "identifier": {
            "min_rows": IDENTIFIER_MIN_ROWS,
            "min_distinct_pct": IDENTIFIER_MIN_DISTINCT * 100,
        },
    }
    return rendering.markdown_environment().get_template(_TEMPLATE).render(context)


def _by_kind(ranked: Sequence[Issue]) -> list[dict[str, Any]]:
    """One group per kind found, in the order of ``ranked``: what the kind means is written
    once, then every case of it."""
    groups: dict[IssueKind, list[Issue]] = {}
    for issue in ranked:
        groups.setdefault(issue.kind, []).append(issue)
    return [{"info": ISSUE_INFO[kind], "cases": cases} for kind, cases in groups.items()]


def _sections(*, issues: bool, changes: bool) -> dict[str, int]:
    """Number of each section. "Issues" and "Values changed on load" are only there when they
    have something: the sections after them are numbered by what the report has."""
    shown = {
        "dataset": True,
        "summary": True,
        "issues": issues,
        "changes": changes,
        "columns": True,
        "method": True,
    }
    return {name: i for i, name in enumerate((n for n, there in shown.items() if there), start=1)}


def _columns(base: BaseProfile, schema: Schema, issues: Sequence[Issue]) -> list[dict[str, Any]]:
    """Rows of the table of columns: type, missing and distinct values, and issues of each."""
    found = Counter(name for issue in issues for name in issue.columns)
    return [
        {
            "name": c.name,
            "semantic_type": str(c.semantic_type),
            "missing_pct": float(base.by_column.loc[c.name, "missing_pct"]),
            "unique": int(base.by_column.loc[c.name, "unique"]),
            "issue_count": found[c.name],
        }
        for c in schema.columns
    ]


def report_file_name(source_name: str, part: str | None = None) -> str:
    """File name of the report: ``titanic.csv`` gives ``titanic_issues.md``, and the table
    ``orders`` of ``shop.db`` gives ``shop_orders_issues.md``.
    """
    return f"{files.source_stem(source_name, part)}_issues.md"
