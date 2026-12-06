"""Unit tests of ``core/clean/phrasing.py``: general rules and column rules as English
sentences, the text of the rule cards of the Cleaning panel. Unit level."""

from typing import Any

import pytest
from fixtures.rulesets import rule, ruleset, when

from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.phrasing import check_sentence, plain, rule_sentence
from litmetrics.core.clean.ruleset import SUBJECTS, Rule, ruleset_of


def _rule(**fields: Any) -> Rule:
    """The general rule ``fields`` describe, read as a ruleset file is."""
    return ruleset_of(ruleset(rules=[rule(**fields)])).rules[0]


@pytest.mark.parametrize(
    ("fields", "sentence"),
    [
        pytest.param(
            {"subject": "negatives", "when": when("column_share", ">", 0.02), "action": "skip"},
            "Leave negative values as they are when they are more than 2% of the column",
            id="share-as-percentage",
        ),
        pytest.param(
            {
                "subject": "duplicates",
                "when": when("column_share", "<", 0.1),
                "action": "drop_rows",
            },
            "Drop duplicate rows when they are less than 10% of the rows",
            id="duplicates-share-of-rows",
        ),
        pytest.param(
            {
                "subject": "outliers",
                "when": when("value", "between", [0, 10]),
                "action": "set_missing",
                "scope": "number",
            },
            "Make outliers between 0 and 10 missing in number columns",
            id="per-value-between-with-scope",
        ),
        pytest.param(
            {
                "subject": "infrequent",
                "when": when("value", "in", ["a", "b", "c"]),
                "action": "group",
            },
            'Group infrequent categories among "a", "b" or "c" as "Other"',
            id="per-value-list-of-texts",
        ),
        pytest.param(
            {
                "subject": "missing",
                "when": when("mean_representative", "==", False),
                "action": "fill_median",
                "scope": "number",
            },
            "Fill missing values with the median in number columns when its mean is far "
            "from the median",
            id="flag-false",
        ),
        pytest.param(
            {"subject": "missing", "action": "fill_mode", "scope": "other"},
            "Fill missing values with the most frequent value in columns of other types",
            id="no-condition-other-scope",
        ),
        pytest.param(
            {"subject": "missing", "when": when("rows", ">=", 1000.0), "action": "drop_rows"},
            "Drop the rows with missing values when the dataset has at least 1000 rows",
            id="whole-float-without-decimals",
        ),
    ],
)
def test_rule_reads_as_a_sentence(fields, sentence):
    """A general rule reads as one English sentence: action, what it applies to, the
    condition and the kind of column.

    Case: a share written as the stored fraction ("0.02 of the column"), duplicates measured
    "of the column" (they are rows), a condition on each value put after "when" instead of
    on the noun, a list without its "or", a false flag read as true, or ``1000.0``.
    Affects: core/clean/phrasing.py (rule_sentence, plain)
    How: reads each rule as a ruleset file and compares its plain text.
    """
    assert plain(rule_sentence(_rule(**fields))) == sentence


@pytest.mark.parametrize(
    ("subject", "action"),
    [
        pytest.param(subject, action, id=f"{subject}-{action}")
        for subject, actions in SUBJECTS.items()
        for action in (*actions, "skip")
    ],
)
def test_every_action_of_a_rule_has_its_own_verb(subject, action):
    """Every action a general rule can pick reads as a verb, not as its code name.

    Case: an action added to a finding (``detectors.ACTIONS``) without a phrase, shown as
    "fill_mean missing values" in the panel.
    Affects: core/clean/phrasing.py (rule_sentence, _action)
    How: builds one rule per subject and action and checks that its single verb is a
    capitalized word, not the action.
    """
    verbs = [p for p in rule_sentence(_rule(subject=subject, action=action)) if p.role == "verb"]
    assert len(verbs) == 1
    assert verbs[0].text != action and verbs[0].text[0].isupper()


@pytest.mark.parametrize(
    ("check", "sentence"),
    [
        pytest.param(Check("edad", "between", (0.0, 120.0)), "edad must be between 0 and 120",
                     id="between"),
        pytest.param(Check("fecha_baja", ">=", other="fecha_alta"),
                     "fecha_baja must be at least fecha_alta", id="other-column"),
        pytest.param(Check("alta", ">", "2024-01-31"), "alta must be greater than 2024-01-31",
                     id="date-not-quoted"),
        pytest.param(Check("pais", "in", ("ES", "FR")), 'pais must be one of "ES" or "FR"',
                     id="list-of-texts"),
        pytest.param(Check("zip", "pattern", r"\d{5}"), r'zip must match the pattern "\d{5}"',
                     id="pattern"),
    ],
)  # fmt: skip
def test_column_rule_reads_as_a_sentence(check, sentence):
    """A column rule reads as "<column> must be <condition>".

    Case: the other column of a rule between columns lost, a date quoted as if it were text,
    or a pattern read as "must be matching".
    Affects: core/clean/phrasing.py (check_sentence)
    How: compares the plain text of each column rule.
    """
    assert plain(check_sentence(check)) == sentence


def test_values_and_columns_are_marked_for_the_panel():
    """The numbers of a condition and the column names are parts of their own, so the panel
    can draw them apart (bold values, column badges).

    Case: a value merged into the plain text around it, drawn without emphasis.
    Affects: core/clean/phrasing.py (Part roles)
    How: reads the roles of a rule with a share and of a rule between two columns.
    """
    shares = rule_sentence(_rule(when=when("column_share", "<", 0.05)))
    assert [p.text for p in shares if p.role == "value"] == ["5%"]
    between = check_sentence(Check("fecha_baja", ">=", other="fecha_alta"))
    assert [p.text for p in between if p.role == "column"] == ["fecha_baja", "fecha_alta"]
