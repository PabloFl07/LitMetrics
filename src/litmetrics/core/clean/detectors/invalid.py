"""Stages "invalid" and "domain": values that cannot be right, in any dataset or by the rules of
this one.
"""

import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.domain import problems as rule_problems
from litmetrics.core.clean.findings import Choice, Context, Finding, counted, quoted
from litmetrics.core.clean.stats import StatsBook
from litmetrics.core.clean.vocabulary import Action, Kind

# First and last moment of an acceptable date, both included (ISO text, as operations store
# it). 1900-01-01 is out: it is what many systems write for "no date".
DATE_MIN = "1900-01-02"
DATE_MAX = "2100-12-31T23:59:59.999999"
# Share of the values at zero or above from which the negative ones are taken as typos or
# codes (-1 = unknown). Lower, and a column that is sometimes negative (a balance) is flagged.
NONNEGATIVE_SHARE = 0.95
# Share of future dates up to which they are typos; more, and the column is about the future.
FUTURE_MAX_SHARE = 0.05


def date_range(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Dates outside ``DATE_MIN`` to ``DATE_MAX``, however many there are.

    Nothing by default: they may be typos, but also historical data or "never expires"
    (9999-12-31), so the user decides.
    """
    findings = []
    low, high = pd.Timestamp(DATE_MIN), pd.Timestamp(DATE_MAX)
    for s in stats.values():
        if s.kind != "date" or not s.present or (s.min >= low and s.max <= high):
            continue
        op = ops.SetMissingOutside(s.name, DATE_MIN, DATE_MAX)
        found = df.loc[op.rows(df).to_numpy(), s.name].value_counts()
        findings.append(Finding(
            Kind.DATE_RANGE, s.name, f"Dates out of range in '{s.name}'",
            "On or before 1900-01-01, or after 2100: typos, codes for 'no date' or 'no end', "
            "or historical dates.",
            int(found.sum()), "cells", counted(found),
            (Choice(Action.SET_MISSING, "Make missing", op),),
            Action.SKIP,
        ))  # fmt: skip
    return findings


def negatives(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    findings = []
    for s in stats.values():
        share = s.nonnegative_share
        if s.kind != "number" or share is None or share == 1 or share < NONNEGATIVE_SHARE:
            continue
        column = df[s.name]
        found = column[(column < 0).fillna(False).to_numpy(dtype=bool)].value_counts()
        findings.append(Finding(
            Kind.NEGATIVES, s.name, f"Negative values in '{s.name}'",
            f"{share:.1%} of the values are 0 or more: negatives are likely typos or codes.",
            int(found.sum()), "cells", counted(found),
            (
                Choice(
                    Action.SET_MISSING, "Make them missing", ops.SetMissingOutside(s.name, low=0.0)
                ),
                Choice(Action.DROP_ROWS, "Drop their rows", ops.DropRowsOutside(s.name, low=0.0)),
            ),
            Action.SET_MISSING,
        ))  # fmt: skip
    return findings


def future_dates(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Dates from tomorrow to ``DATE_MAX``, when they are few. Later ones are only found, and
    changed, by ``date_range``: its choice to leave them holds here too."""
    findings = []
    end_of_today = ctx.today.normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    for s in stats.values():
        if s.kind != "date" or not s.present or s.max is None or s.max <= end_of_today:
            continue
        op = ops.Where(
            ops.SetMissingOutside(s.name, high=end_of_today.isoformat()),
            ops.Check(s.name, "<=", DATE_MAX),
        )
        found = df.loc[op.rows(df).to_numpy(), s.name].value_counts()
        if found.empty or found.sum() > FUTURE_MAX_SHARE * s.present:
            continue
        findings.append(Finding(
            Kind.FUTURE, s.name, f"Dates in the future in '{s.name}'",
            f"After {quoted(ctx.today)}, in a column of past dates.",
            int(found.sum()), "cells", counted(found),
            (Choice(Action.SET_MISSING, "Make missing", op),),
            Action.SET_MISSING,
        ))  # fmt: skip
    return findings


def domain(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Values that break a domain rule. By default they are made missing.

    A rule is checked against the dataset as the stages before left it, not as loaded: the
    Types stage may have made a text column numbers or true/false, and a rule written for the
    text ("activo in si, no") would then find every value broken; so would one written for
    true/false when the user leaves the column as text. Such a rule is not checked:
    it gives a finding with no action that says why (``Finding.unchecked``).
    """
    findings = []
    for check in ctx.domain:
        reads = (check.column,) if check.other is None else (check.column, check.other)
        if found := rule_problems(check, df):
            findings.append(Finding(
                Kind.DOMAIN, check.column, f"'{check.text}' not checked",
                f"Not checked: {' '.join(found)} Write the rule for what the column holds "
                "after the steps before it.",
                0, "cells", (), (), Action.SKIP, subject=check.text, reads=reads,
            ))  # fmt: skip
            continue
        broken = check.broken(df)
        n = int(broken.sum())
        if n == 0:
            continue
        shown = df.loc[broken.to_numpy(), check.column].value_counts()
        choices = [
            Choice(
                Action.SET_MISSING, f"Make '{check.column}' missing", ops.SetMissingWhere(check)
            ),
            Choice(Action.DROP_ROWS, "Drop the rows", ops.DropRowsWhere(check)),
        ]
        if check.clippable:
            choices.append(Choice(Action.CLIP, "Move to the limit", ops.ClipWhere(check)))
        findings.append(Finding(
            Kind.DOMAIN, check.column, f"Values that break '{check.text}'",
            f"Breaks your rule {check.text}.", n, "cells", counted(shown),
            tuple(choices), Action.SET_MISSING, subject=check.text, reads=reads,
        ))  # fmt: skip
    return findings
