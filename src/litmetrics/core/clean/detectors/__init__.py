"""Detectors: each looks at one state of the dataset and returns the ``Finding``s of one kind.

Detectors never decide and never apply (``findings.py`` says what they return). Every one is
generic: it reads dtypes and ``ColumnStats``, never a column name. Text detectors read
``ColumnStats.counts`` (distinct values and their counts), not the rows.

One module per stage or group of stages: ``text``, ``types``, ``invalid`` (impossible values and
the rules of the user), ``outliers`` and ``structure`` (columns, missing values, duplicate rows
and column names). Here, ``STAGES``: every detector, in the order the engine always runs them.
"""

from collections.abc import Mapping

from litmetrics.core.clean.detectors.invalid import date_range, domain, future_dates, negatives
from litmetrics.core.clean.detectors.outliers import OTHER, infrequent, outliers
from litmetrics.core.clean.detectors.structure import (
    column_names,
    duplicate_rows,
    missing,
    useless_columns,
)
from litmetrics.core.clean.detectors.text import (
    LETTER_CASES,
    extra_spaces,
    missing_markers,
    spelling_variants,
)
from litmetrics.core.clean.detectors.types import numbers_as_text, yes_no
from litmetrics.core.clean.findings import Choice, Context, Detector, Finding, Respelling
from litmetrics.core.clean.vocabulary import Action, Kind, Stage

_APPLY = (Action.APPLY,)
_MISSING_OR_DROP = (Action.SET_MISSING, Action.DROP_ROWS)
_FILLS = (Action.FILL_MEAN, Action.FILL_MEDIAN, Action.FILL_MODE)

STAGES: Mapping[Stage, tuple[Detector, ...]] = {
    Stage.TEXT: (
        Detector(Kind.SPACES, extra_spaces, _APPLY),
        Detector(Kind.MARKERS, missing_markers, _APPLY),
        Detector(Kind.SPELLING, spelling_variants, tuple(action for action, _, _ in LETTER_CASES)),
    ),
    Stage.TYPES: (
        Detector(Kind.BOOLEAN, yes_no, _APPLY),
        Detector(Kind.NUMBERS, numbers_as_text, _APPLY),
    ),
    Stage.INVALID: (
        Detector(Kind.DATE_RANGE, date_range, (Action.SET_MISSING,)),
        Detector(Kind.NEGATIVES, negatives, _MISSING_OR_DROP),
        Detector(Kind.FUTURE, future_dates, (Action.SET_MISSING,), uses=("today",)),
    ),
    Stage.DOMAIN: (
        Detector(Kind.DOMAIN, domain, (*_MISSING_OR_DROP, Action.CLIP), uses=("domain",)),
    ),
    Stage.OUTLIERS: (
        Detector(Kind.OUTLIERS, outliers, (*_MISSING_OR_DROP, Action.CLIP)),
        Detector(Kind.INFREQUENT, infrequent, (*_MISSING_OR_DROP, Action.GROUP)),
    ),
    Stage.COLUMNS: (Detector(Kind.USELESS, useless_columns, (Action.DROP_COLUMN,)),),
    Stage.MISSING: (Detector(Kind.MISSING, missing, (*_FILLS, Action.DROP_ROWS)),),
    Stage.DUPLICATES: (Detector(Kind.DUPLICATES, duplicate_rows, (Action.DROP_ROWS,)),),
    # Last: every stage before, and the column rules, use the names of the dataset as loaded.
    Stage.NAMES: (Detector(Kind.NAMES, column_names, _APPLY),),
}

# Title of each stage, for the user.
STAGE_TITLES: Mapping[Stage, str] = {
    Stage.TEXT: "Text",
    Stage.TYPES: "Types",
    Stage.INVALID: "Impossible values",
    Stage.DOMAIN: "Column rules",
    Stage.OUTLIERS: "Outliers and rare values",
    Stage.COLUMNS: "Useless columns",
    Stage.MISSING: "Missing values",
    Stage.DUPLICATES: "Duplicates",
    Stage.NAMES: "Column names",
}

# Actions each kind of finding may offer (besides ``Action.SKIP``): what rulesets are checked
# against, so one naming an action a finding never has fails when it is read, not silently.
ACTIONS: Mapping[Kind, tuple[Action, ...]] = {
    detector.kind: detector.actions for found in STAGES.values() for detector in found
}

__all__ = [
    "ACTIONS",
    "OTHER",
    "STAGES",
    "STAGE_TITLES",
    "Choice",
    "Context",
    "Detector",
    "Finding",
    "Respelling",
    "column_names",
    "date_range",
    "domain",
    "duplicate_rows",
    "extra_spaces",
    "future_dates",
    "infrequent",
    "missing",
    "missing_markers",
    "negatives",
    "numbers_as_text",
    "outliers",
    "spelling_variants",
    "useless_columns",
    "yes_no",
]
