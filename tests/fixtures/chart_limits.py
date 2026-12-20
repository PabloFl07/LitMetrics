"""Limits of the chart data for the tests of ``core/visualize``: those of the app, unless a test is
about a limit and replaces it (``dataclasses.replace``)."""

from litmetrics.config import ComputeConfig, VisualizeConfig
from litmetrics.core.visualize import ChartLimits, HintLimits

CHART_LIMITS = ChartLimits(
    sample_rows=ComputeConfig.sample_rows,
    **{
        name: getattr(VisualizeConfig, name)
        for name in ChartLimits.__dataclass_fields__
        if name != "sample_rows"
    },
)
HINT_LIMITS = HintLimits(
    **{name: getattr(VisualizeConfig, name) for name in HintLimits.__dataclass_fields__}
)
