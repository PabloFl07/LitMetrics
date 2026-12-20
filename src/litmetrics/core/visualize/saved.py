"""A chart configuration as a JSON file: what a chart shows (``DataSpec``) and how it looks
(``StyleSpec``). ``chart_json`` writes it, ``parse_chart`` reads it, and ``fit_to_dataset`` adapts
one saved from another dataset to the current one.
"""

import datetime as dt
import json
from collections.abc import Collection, Mapping
from dataclasses import asdict, fields, replace
from enum import StrEnum
from typing import Any

from litmetrics.core import files
from litmetrics.core.jsondata import Migrations, at_version, optional, typed, whole
from litmetrics.core.visualize.hints import ColumnHints
from litmetrics.core.visualize.spec import (
    FILTER_TYPES,
    HISTOGRAM_BINS,
    MIN_ROWS,
    ROLES,
    Agg,
    ChartKind,
    DataSpec,
    DateFilter,
    RangeFilter,
    RowFilter,
    TimeUnit,
    ValuesFilter,
)
from litmetrics.core.visualize.style import StyleSpec, style_from_dict, style_to_dict

# Version of the file this code writes, and the steps from each older one. Empty while version 1
# is the only one.
VERSION = 1
_MIGRATIONS: Migrations = {}
# Highest count a file can ask for (bins, categories shown, rows per interval).
_MOST = 1_000


def chart_json(spec: DataSpec, style: StyleSpec, *, auto_title: str = "") -> str:
    """The text of the file of a chart (``auto_title``: see ``style_to_dict``)."""
    config = {
        "version": VERSION,
        "data": spec_to_dict(spec),
        "style": style_to_dict(style, spec.kind, auto_title=auto_title),
    }
    return json.dumps(config, indent=2, ensure_ascii=False)


def parse_chart(data: str | bytes) -> tuple[DataSpec, StyleSpec]:
    """The chart of a file ``chart_json`` wrote.

    Raises:
        ValueError: It is not JSON, not a chart configuration, or one from a newer litmetrics;
            or a value is wrong (``spec_from_dict``, ``style_from_dict``).
    """
    raw = json.loads(data)
    if not isinstance(raw, dict):
        raise ValueError("it is not a chart configuration")
    # Files always had a version, but it was not read: one without it is the first.
    raw = at_version({"version": 1, **raw}, VERSION, _MIGRATIONS)
    return spec_from_dict(raw.get("data")), style_from_dict(raw.get("style", {}))


def config_file_name(name: str, kind: ChartKind) -> str:
    """File name of a saved configuration: ``name`` as typed, made safe, with ``.json``.

    An empty name gives ``chart_<kind>.json``; a name that already ends in ``.json`` does not
    get it twice; characters some systems refuse (``/``, ``:``...) become ``_``.
    """
    return f"{files.safe_stem(name, ('.json',)) or f'chart_{kind}'}.json"


def spec_to_dict(spec: DataSpec) -> dict[str, Any]:
    """``spec`` as plain JSON values; each filter carries its ``type`` (``FILTER_TYPES``)."""
    out: dict[str, Any] = {
        f.name: _plain(getattr(spec, f.name)) for f in fields(spec) if f.name != "filters"
    }
    names = {cls: name for name, cls in FILTER_TYPES.items()}
    out["filters"] = [
        {"type": names[type(f)], **{k: _plain(v) for k, v in asdict(f).items()}}
        for f in spec.filters
    ]
    return out


def _plain(value: Any) -> Any:
    """``value`` as a JSON value: enums as their text, tuples as lists."""
    if isinstance(value, StrEnum):
        return str(value)
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def spec_from_dict(raw: Any) -> DataSpec:
    """The ``DataSpec`` that ``spec_to_dict`` wrote. Unknown keys are ignored.

    Raises:
        ValueError: A value has the wrong type or is not one of the allowed ones (unknown
            chart kind, aggregation, filter type, malformed date...).
    """
    if not isinstance(raw, Mapping):
        raise ValueError("The chart data must be an object.")
    try:
        kind = ChartKind(raw["kind"])
    except KeyError:
        raise ValueError("The configuration has no chart kind.") from None
    columns = {name: optional(raw.get(name), str, name) for name in ("x", "y", "value", "group")}
    filters = raw.get("filters", [])
    if not isinstance(filters, list):
        raise ValueError("'filters' must be a list.")
    return DataSpec(
        kind,
        **columns,
        agg=Agg(raw.get("agg", Agg.COUNT)),
        bins=whole(raw.get("bins", HISTOGRAM_BINS), "bins", 1, _MOST),
        top_k=whole(raw.get("top_k", DataSpec.top_k), "top_k", 1, _MOST),
        time_unit=TimeUnit(raw.get("time_unit", TimeUnit.AUTO)),
        trim=typed(raw.get("trim", True), bool, "trim"),
        min_rows=whole(raw.get("min_rows", MIN_ROWS), "min_rows", 1, _MOST),
        filters=tuple(_filter_from_dict(f) for f in filters),
    )


def _filter_from_dict(raw: Any) -> RowFilter:
    """One filter of ``spec_from_dict``.

    Raises:
        ValueError: Unknown type, missing column or values of the wrong type.
    """
    if not isinstance(raw, Mapping) or raw.get("type") not in FILTER_TYPES:
        raise ValueError(f"Unknown filter: {raw!r}.")
    column = typed(raw.get("column"), str, "column")
    cls = FILTER_TYPES[raw["type"]]
    if cls is DateFilter:
        start, end = (optional(raw.get(k), str, k) for k in ("start", "end"))
        for day in (start, end):
            if day is not None:
                dt.date.fromisoformat(day)
        return DateFilter(column, start, end)
    if cls is ValuesFilter:
        values = raw.get("values", [])
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError("The values of a filter must be a list of text.")
        return ValuesFilter(column, tuple(values))
    low, high = (optional(raw.get(k), (int, float), k) for k in ("low", "high"))
    return RangeFilter(
        column, None if low is None else float(low), None if high is None else float(high)
    )


def fit_to_dataset(
    spec: DataSpec,
    columns: Collection[str],
    hints: ColumnHints,
    skipped: Collection[str] = (),
) -> tuple[DataSpec, tuple[str, ...]]:
    """``spec`` (saved from any dataset) with only what the current one can draw.

    A column that does not exist, or cannot take its role here, is removed (a required role is
    then filled by the editor with another column), and so is a filter on such a column.
    Columns of roles the kind does not have are dropped silently.

    Args:
        spec: Loaded configuration.
        columns: Every column of the current dataset.
        hints: Its usable columns (``column_hints`` of the dataset without ``skipped``).
        skipped: Columns the person chose to skip ("Skip columns", shared with Profile):
            they exist but are not offered, and the message says so.

    Returns:
        The adapted spec, and one message per column or filter that was removed.
    """
    messages: list[str] = []
    changes: dict[str, str | None] = {}
    roles = {role.field: role for role in ROLES[spec.kind]}
    for name in ("x", "y", "value", "group"):
        column = getattr(spec, name)
        if column is None:
            continue
        role = roles.get(name)
        if role is None:
            changes[name] = None
        elif column not in columns:
            messages.append(f"{role.label}: there is no column {column!r} in this dataset.")
            changes[name] = None
        elif column in skipped:
            messages.append(f"{role.label}: {column!r} is skipped (Skip columns).")
            changes[name] = None
        elif column not in hints.columns_for(role.accepts):
            messages.append(f"{role.label}: {column!r} cannot be used here.")
            changes[name] = None
    filters = []
    for f in spec.filters:
        if f.column not in columns:
            messages.append(f"Filter: there is no column {f.column!r} in this dataset.")
        elif f.column in skipped:
            messages.append(f"Filter: {f.column!r} is skipped (Skip columns).")
        elif not hints.accepts(f):
            messages.append(f"Filter: {f.column!r} cannot be filtered this way.")
        else:
            filters.append(f)
    return replace(spec, **changes, filters=tuple(filters)), tuple(messages)
