"""The closed vocabularies of a cleaning run: stages, kinds of finding, actions, outcomes.

Every id that travels between the detectors, the rulesets, the engine, the report and the page is
a member of one of these enumerations, so a misspelled one fails when the module is read. They are
text (``StrEnum``): the values are what rulesets and reports store, so renaming a value breaks the
files users saved, while renaming a member breaks nothing.
"""

from enum import StrEnum


class Stage(StrEnum):
    """Stages of a run. The order they run in is ``detectors.STAGES``."""

    TEXT = "text"
    TYPES = "types"
    INVALID = "invalid"
    DOMAIN = "domain"
    OUTLIERS = "outliers"
    COLUMNS = "columns"
    MISSING = "missing"
    DUPLICATES = "duplicates"
    NAMES = "names"


class Kind(StrEnum):
    """What a finding is about: one per detector. The subjects of the general rules are some
    of them (``ruleset.SUBJECTS``)."""

    SPACES = "spaces"
    MARKERS = "markers"
    SPELLING = "spelling"
    BOOLEAN = "boolean"
    NUMBERS = "numbers"
    DATE_RANGE = "date_range"
    NEGATIVES = "negatives"
    FUTURE = "future"
    DOMAIN = "domain"
    OUTLIERS = "outliers"
    INFREQUENT = "infrequent"
    USELESS = "useless"
    MISSING = "missing"
    DUPLICATES = "duplicates"
    NAMES = "names"


class Action(StrEnum):
    """What can be done about a finding. Each detector offers some (``detectors.ACTIONS``)."""

    # Leaves the finding without an operation: nothing changes, it is only reported.
    SKIP = "skip"
    # The only fix of a finding that has one.
    APPLY = "apply"
    SET_MISSING = "set_missing"
    DROP_ROWS = "drop_rows"
    DROP_COLUMN = "drop_column"
    CLIP = "clip"
    GROUP = "group"
    FILL_MEAN = "fill_mean"
    FILL_MEDIAN = "fill_median"
    FILL_MODE = "fill_mode"
    TITLE_CASE = "title_case"
    SENTENCE_CASE = "sentence_case"
    LOWER_CASE = "lower_case"
    UPPER_CASE = "upper_case"


class Status(StrEnum):
    """What became of a step (``Step.status``)."""

    # Its operation was applied.
    APPLIED = "applied"
    # The user or a rule chose to leave it as it is.
    LEFT = "left"
    # Nobody decided, and its default is to leave it: the user may decide.
    PENDING = "pending"
    # An action was chosen, but a limit blocked it or no value met its condition.
    NOT_APPLIED = "not_applied"
    # A column rule turned off: what it would do is not applied.
    OFF = "off"
    # A column rule that could not be checked: nothing to decide.
    UNCHECKED = "unchecked"


class DecidedBy(StrEnum):
    """Who decided a step (``Step.decided_by``)."""

    USER = "user"
    RULE = "rule"
    DEFAULT = "default"
    # A limit of the ruleset, against what a rule or a default would do.
    LIMIT = "limit"
