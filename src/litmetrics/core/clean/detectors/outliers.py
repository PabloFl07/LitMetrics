"""Stage "outliers": numbers far from the rest, and categories that almost never appear."""

import numpy as np
import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.findings import Choice, Context, Finding, counted, quoted, text_columns
from litmetrics.core.clean.stats import StatsBook
from litmetrics.core.clean.vocabulary import Action, Kind
from litmetrics.core.measures import rounded
from litmetrics.core.quality import RARE_SHARE

# Values this many robust standard deviations (MAD x 1.4826) from the median are outliers.
OUTLIER_Z = 4.5
# Skewness of the center above which a positive column is judged on a log scale (incomes).
LOG_SKEW = 0.75
# Fewest distinct values for the median and MAD to make sense (not on a 1-5 scale). Below it,
# or when the MAD is 0, outliers are values behind a gap (``_gap_limits``).
OUTLIER_MIN_DISTINCT = 20
# A gap sets values apart when it is wider than this many times the range of the rest...
GAP_RANGES = 3
# ...and at most this share of the values is beyond it, at each end.
GAP_MAX_SHARE = 0.05
# Most distinct values of a column whose rare categories are looked for: more, and the
# column is not a short list of categories.
INFREQUENT_MAX_DISTINCT = 100
# Decimals of the limits of an outlier range, and significant digits of its width they keep when
# the column is too narrow for those decimals.
_LIMIT_DECIMALS = 2
_LIMIT_DIGITS = 3
# Most share of the present values the infrequent categories may hold together: more, and the
# column has a long tail (every value rare), not a few odd ones.
INFREQUENT_MAX_TOTAL = 0.1
# What infrequent categories become when grouped.
OTHER = "Other"


def _gap_limits(values: np.ndarray) -> tuple[float, float] | None:
    """The lowest and highest of ``values`` once those behind a gap at either end are left
    out, or None when there is no such gap.

    A gap is wider than ``GAP_RANGES`` times the range of the rest, which keeps at least two
    distinct values, and has at most ``GAP_MAX_SHARE`` of the values beyond it. Vectorized
    over the distinct values (R-P5).
    """
    unique, counts = np.unique(values, return_counts=True)
    if unique.size < 3:
        return None
    last = unique.size - 1
    gaps = np.diff(unique)
    upto = np.cumsum(counts)
    allowed = GAP_MAX_SHARE * values.size
    # The narrowest rest: the last position with few values before and the first with few after.
    first = int(np.flatnonzero(np.append(0, upto[:-1]) <= allowed)[-1])
    final = int(np.flatnonzero(values.size - upto <= allowed)[0])

    def widen(inner_start: int, inner_end: int) -> tuple[int, int]:
        starts = np.arange(1, inner_start + 1)
        ends = np.arange(inner_end, last)
        # Each end is judged without what is left out at the other: a -999 widens the range
        # and would hide a 999. From the narrowest rest, each turn can only widen it.
        start, end = inner_start, inner_end
        while True:
            fits = ends[gaps[ends] > GAP_RANGES * (unique[ends] - unique[start])]
            new_end = int(fits[0]) if fits.size else last
            fits = starts[gaps[starts - 1] > GAP_RANGES * (unique[new_end] - unique[starts])]
            new_start = int(fits[-1]) if fits.size else 0
            if (new_start, new_end) == (start, end):
                return start, end
            start, end = new_start, new_end

    # One value with almost every row is the whole narrowest rest: it takes a neighbor.
    cores = [(first, final)] if first < final else [(first - 1, first), (first, first + 1)]
    start, end = min(
        (widen(i, j) for i, j in cores if i >= 0 and j <= last),
        key=lambda found: unique[found[1]] - unique[found[0]],
    )
    if (start, end) == (0, last):
        return None
    return float(unique[start]), float(unique[end])


def outliers(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Values far from the median in robust units; on a log scale for skewed positives.

    Where that says nothing (few distinct values, or a MAD of 0 because most rows share one
    value), values set apart by a gap (``_gap_limits``). An infinite value is always one, and is
    never looked at to set the limits.
    """
    findings = []
    for s in stats.values():
        if s.kind != "number" or s.median is None:
            continue
        values = df[s.name].to_numpy(dtype="float64", na_value=np.nan)
        values = values[~np.isnan(values)]
        finite = values[np.isfinite(values)]
        spread = 0.0
        if s.distinct >= OUTLIER_MIN_DISTINCT:
            log = (s.min or 0) >= 0 and (s.skew or 0) > LOG_SKEW
            scaled = np.log1p(finite) if log else finite
            median = float(np.median(scaled)) if log else s.median
            spread = 1.4826 * (float(np.median(np.abs(scaled - median))) if log else s.mad or 0.0)
        if spread == 0:
            limits = _gap_limits(finite)
            threshold = f"{GAP_RANGES} times"
            why = f"Separated from the rest by more than {threshold} its range."
            if limits is None:
                if finite.size == values.size:
                    continue
                limits = float(finite.min()), float(finite.max())
                threshold = "infinite"
                why = "The values outside are infinite."
            low, high = limits  # values of the column: rounded, they could leave themselves out
        else:
            low, high = median - OUTLIER_Z * spread, median + OUTLIER_Z * spread
            if log:
                low, high = float(np.expm1(low)), float(np.expm1(high))
            if (s.min or 0) >= 0:
                low = max(low, 0.0)
            width = high - low
            # On a log scale the low limit may be far smaller than the width: it keeps its own.
            low = rounded(low, min(width, low) if log else width, _LIMIT_DECIMALS, _LIMIT_DIGITS)
            high = rounded(high, width, _LIMIT_DECIMALS, _LIMIT_DIGITS)
            threshold = str(OUTLIER_Z)
            why = (
                f"More than {threshold} robust deviations from the median"
                f"{' (log scale)' if log else ''}."
            )
        far = values[(values < low) | (values > high)]
        if far.size == 0:
            continue
        findings.append(Finding(
            Kind.OUTLIERS, s.name, f"Outliers in '{s.name}'",
            f"Outside {quoted(low)} to {quoted(high)}. {why}",
            int(far.size), "cells", counted(pd.Series(far).value_counts()),
            (
                Choice(
                    Action.SET_MISSING, "Make missing", ops.SetMissingOutside(s.name, low, high)
                ),
                Choice(Action.DROP_ROWS, "Drop their rows", ops.DropRowsOutside(s.name, low, high)),
                Choice(Action.CLIP, "Move to the limit", ops.Clip(s.name, low, high)),
            ),
            Action.SKIP,
            emphasis=(quoted(low), quoted(high), threshold),
        ))  # fmt: skip
    return findings


def infrequent(df: pd.DataFrame, stats: StatsBook, ctx: Context) -> list[Finding]:
    """Categories that almost never appear: typos that survived, or codes with no meaning.

    Only in short lists of categories, and only when the rare ones are a few odd values, not a
    long tail. Nothing by default: ruleset rules or the user decide.
    """
    findings = []
    for s in text_columns(stats):
        if not 3 <= s.distinct <= INFREQUENT_MAX_DISTINCT or not s.present:
            continue
        rare = s.counts[(s.counts / s.present < RARE_SHARE).to_numpy()]
        if rare.empty or rare.sum() > INFREQUENT_MAX_TOTAL * s.present:
            continue
        values = tuple(str(v) for v in rare.index)
        findings.append(Finding(
            Kind.INFREQUENT, s.name, f"Infrequent values in '{s.name}'",
            f"Each in less than {RARE_SHARE:.0%} of the rows.",
            int(rare.sum()), "cells", counted(rare),
            (
                Choice(Action.SET_MISSING, "Make missing", ops.SetMissing(s.name, values)),
                Choice(Action.DROP_ROWS, "Drop their rows", ops.DropRowsIn(s.name, values)),
                Choice(Action.GROUP, f"Group as '{OTHER}'",
                       ops.MapValues(s.name, tuple((v, OTHER) for v in values))),
            ),
            Action.SKIP,
        ))  # fmt: skip
    return findings
