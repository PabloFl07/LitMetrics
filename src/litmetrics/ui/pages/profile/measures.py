"""Measures of one column in the inspector: what each one is called, how it is written and what it
means.
"""

from typing import Any

import pandas as pd

from litmetrics.core import quality
from litmetrics.ui import text

# Groups of measures of a numeric column: one card each in "All measures".
GROUPS: dict[str, list[str]] = {
    "Position": ["min", "p5", "q1", "median", "q3", "p95", "max"],
    "Spread": ["mean", "std", "cv", "iqr"],
    "Outliers": ["whisker_low", "whisker_high", "outliers_label"],
    "Special values": ["count", "zeros", "negatives", "infinite", "unparsed"],
    "Shape": ["skew", "kurtosis", "shape"],
}
# Label, number format (``format_stat``) and explanation of every measure of a numeric column.
MEASURES: dict[str, tuple[str, str | None, str | None]] = {
    "count": ("Values", None, "Finite, non-missing values"),
    "min": ("Min", "%.4g", None),
    "p5": ("P5", "%.4g", "5% of the values are lower"),
    "q1": ("Q1", "%.4g", "25% of the values are lower"),
    "median": ("Median", "%.4g", None),
    "q3": ("Q3", "%.4g", "75% of the values are lower"),
    "p95": ("P95", "%.4g", "95% of the values are lower"),
    "max": ("Max", "%.4g", None),
    "mean": ("Mean", "%.4g", None),
    "std": ("Std dev", "%.4g", None),
    "cv": ("CV", "%.2f", "Coefficient of variation: std dev / |mean|"),
    "iqr": ("IQR", "%.4g", "Q3 - Q1: width of the middle half of the values"),
    "whisker_low": (
        "Low (no outliers)",
        "%.4g",
        "Lowest value that is not an outlier (lower whisker of the boxplot)",
    ),
    "whisker_high": (
        "High (no outliers)",
        "%.4g",
        "Highest value that is not an outlier (upper whisker of the boxplot)",
    ),
    # Count and share in one text column, built by ``with_labels``.
    "outliers_label": (
        "Outliers",
        None,
        f"Values beyond {quality.TUKEY_K:g} times the IQR from the quartiles (Tukey), and their "
        "share of the values",
    ),
    "zeros": ("Zeros", None, None),
    "negatives": ("Negatives", None, None),
    "infinite": ("Infinite", None, None),
    "unparsed": (
        "Not numbers",
        None,
        'Values that were not numbers in the file ("cincuenta", "41 años"). They are counted '
        "as missing.",
    ),
    "skew": ("Skewness", "%+.2f", "0: symmetric. > 0: long tail to the right"),
    "kurtosis": ("Kurtosis", "%+.2f", "> 0: heavier tails than a normal distribution"),
    "shape": ("Shape", None, None),
}
# Measures that are already text; the rest are numbers.
_TEXT_MEASURES = {"outliers_label", "shape"}
# Explanations of measures of a text column.
BLANK_HELP = 'Empty or only spaces: "" or "   "'
REPEATED_HELP = "Rows whose value appears more than once"


def with_labels(table: pd.DataFrame) -> pd.DataFrame:
    """Numeric table plus ``outliers_label``: outliers and their share in one text column."""
    labels = [
        f"{int(n):,} ({pct:.1f}%)"
        for n, pct in zip(table["outliers"], table["outliers_pct"], strict=True)
    ]
    return table.assign(outliers_label=labels)


def format_stat(key: str, value: Any) -> str:
    """Measure ``key`` of a numeric column as text, in the format ``MEASURES`` gives it, plus
    thousands separators. A dash if it is undefined.
    """
    if key in _TEXT_MEASURES:
        return str(value) or "—"
    if pd.isna(value):
        return "—"
    fmt = MEASURES[key][1]
    if fmt is None:
        # Measures without a number format are counts.
        return f"{int(value):,}"
    if fmt == "%.4g":
        # In the unit of the column: written as in the headline measures.
        return text.number(value)
    # "%+.2f" -> "+,.2f": printf format to format spec, sign first.
    spec = fmt.removeprefix("%")
    sign = "+" if spec.startswith("+") else ""
    return format(value, f"{sign},{spec.removeprefix('+')}")
