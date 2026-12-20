"""Stages "columns", "missing", "duplicates" and "names": whole columns and rows, once the values
are clean.
"""

import numpy as np
import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.findings import EXAMPLES, Choice, Context, Finding, quoted
from litmetrics.core.clean.stats import StatsBook
from litmetrics.core.clean.vocabulary import Action, Kind
from litmetrics.core.measures import finite_values, rounded
from litmetrics.core.quality import duplicated_rows, is_constant


def useless_columns(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Columns with no value, or with one value in every row.

    A column with one value and missing ones is constant too (``quality.is_constant``, what
    Profile reports), but whether a row has the value may mean something (a tick or nothing):
    it is only reported, unless the user or a rule decides.
    """
    findings = []
    for s in stats.values():
        if s.rows == 0:
            continue
        if s.present == 0:
            what, reason, emphasis = "Empty", "Every value is missing.", ()
        elif is_constant(s.distinct):
            only = quoted(s.counts.index[0] if s.counts is not None else s.min)
            where = "every row" if s.missing == 0 else "every row that has one"
            what, reason, emphasis = "Constant", f"The same value in {where}: {only}.", (only,)
        else:
            continue
        findings.append(Finding(
            Kind.USELESS, s.name, f"Drop '{s.name}': {what}", reason, 1, "columns", (),
            (Choice(Action.DROP_COLUMN, "Drop it", ops.DropColumns((s.name,))),),
            Action.DROP_COLUMN if s.missing in (0, s.rows) else Action.SKIP,
            emphasis=emphasis,
        ))  # fmt: skip
    return findings


def missing(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Whatever is still missing. Nothing by default: ruleset rules or the user decide."""
    findings = []
    for s in stats.values():
        if s.missing == 0 or s.present == 0:
            continue
        choices = []
        if s.kind == "number" and s.mean is not None and s.median is not None:
            whole = bool(np.all(np.mod(finite_values(df[s.name]), 1) == 0))
            mean = round(s.mean) if whole else rounded(s.mean, s.mean, decimals=6, digits=6)
            median = round(s.median) if whole else s.median
            choices += [
                Choice(Action.FILL_MEAN, f"Fill with the mean ({quoted(float(mean))})",
                       ops.FillValue(s.name, float(mean))),
                Choice(Action.FILL_MEDIAN, f"Fill with the median ({quoted(float(median))})",
                       ops.FillValue(s.name, float(median))),
            ]  # fmt: skip
        elif s.counts is not None and len(s.counts):
            mode = str(s.counts.index[0])
            value: ops.Scalar = mode == "True" if s.kind == "boolean" else mode
            choices.append(
                Choice(Action.FILL_MODE, f"Fill with the most frequent ({quoted(value)})",
                       ops.FillValue(s.name, value))
            )  # fmt: skip
        choices.append(Choice(Action.DROP_ROWS, "Drop the rows", ops.DropRowsMissing(s.name)))
        findings.append(Finding(
            Kind.MISSING, s.name, f"Missing values in '{s.name}' ({s.missing / s.rows:.1%})",
            f"{s.missing / s.rows:.1%} of the rows have no value.",
            s.missing, "cells", (), tuple(choices), Action.SKIP,
        ))  # fmt: skip
    return findings


def duplicate_rows(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    repeated = duplicated_rows(df)
    n = int(repeated.sum())
    if n == 0:
        return []
    return [Finding(
        Kind.DUPLICATES, None, "Duplicate rows",
        "Equal to an earlier row, ignoring case and spaces. The first is kept.",
        n, "rows", tuple(f"row {i + 1}" for i in np.flatnonzero(repeated)[:EXAMPLES]),
        (Choice(Action.DROP_ROWS, "Drop them", ops.DropDuplicates()),), Action.DROP_ROWS,
    )]  # fmt: skip


def column_names(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Names with spaces at the ends or repeated inside: invisible in tables, break code.

    A name is not cleaned when another column already has the clean one or takes it first
    (" a" and "a " are both "a"): two columns never end with one name.
    """
    taken = {str(n) for n in df.columns}
    pairs: list[tuple[str, str]] = []
    for name in map(str, df.columns):
        clean = " ".join(name.split())
        if clean and clean not in taken:  # a clean name is always taken, by itself
            taken.add(clean)
            pairs.append((name, clean))
    if not pairs:
        return []
    return [Finding(
        Kind.NAMES, None, "Clean column names",
        "Spaces at the ends of the name.",
        len(pairs), "columns", tuple(f"'{a}' -> '{b}'" for a, b in pairs[:EXAMPLES]),
        (Choice(Action.APPLY, "Rename", ops.RenameColumns(tuple(pairs))),), Action.APPLY,
    )]  # fmt: skip
