"""Limits the data of a chart is computed under. Their values come from ``config.py``
(``VisualizeConfig``), through ``ui/cache.py``: this package never reads the settings.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChartLimits:
    """What reaches the browser at most (R-V2), and when extreme values are trimmed.

    Attributes:
        sample_rows: Rows read to estimate quantiles.
        max_points: Points of a scatter; a random sample above it.
        max_line_points: Points of each line. A finer time unit is coarsened to fit.
        auto_line_points: Points the automatic time unit aims for at most.
        max_categories: Categories of a bar axis; the rest go in "Other".
        max_shown_categories: Boxes, and rows or columns of a heatmap.
        max_slices: Slices of a pie.
        max_series: Series of a chart split by a column.
        max_outliers: Outliers of a boxplot, over all its boxes.
        trim_ratio: Extreme values are trimmed when the whole range is this many times the
            central one...
        trim_quantile: ...which goes from this quantile to 1 minus it.
    """

    sample_rows: int
    max_points: int
    max_line_points: int
    auto_line_points: int
    max_categories: int
    max_shown_categories: int
    max_slices: int
    max_series: int
    max_outliers: int
    trim_ratio: float
    trim_quantile: float


@dataclass(frozen=True)
class HintLimits:
    """How much ``hints.column_hints`` reads.

    Attributes:
        pair_columns: Numeric columns compared to find the most correlated pair.
        correlation_sample: Rows sampled to compare them.
        filter_values: Values listed by a filter on free text or identifiers.
        filter_sample: Rows sampled to find those values.
    """

    pair_columns: int
    correlation_sample: int
    filter_values: int
    filter_sample: int
