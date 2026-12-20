"""Unit tests of ``core/clean/domain.py``: column rules typed in the editor, and which rules
of a ruleset a dataset can check."""

import pandas as pd
import pytest

from litmetrics.core.clean import domain
from litmetrics.core.clean.ops import Check

FRAME = pd.DataFrame(
    {
        "age": [30.0, 150.0],
        "city": ["Vigo", "Lugo"],
        "start": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        "end": pd.to_datetime(["2024-03-01", "2024-01-15"]),
        "active": pd.array([True, None], dtype="boolean"),
        "postcode": [28001, 15002],
    }
)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        pytest.param(("age", "between", "0, 120", None), Check("age", "between", (0.0, 120.0)),
                     id="between-numbers"),
        pytest.param(("city", "in", "Vigo, Lugo ,", None), Check("city", "in", ("Vigo", "Lugo")),
                     id="in-list"),
        pytest.param(("start", ">", "2024-1-5", None), Check("start", ">", "2024-01-05"),
                     id="date-as-iso"),
        pytest.param(("end", ">=", "ignored", "start"), Check("end", ">=", None, "start"),
                     id="other-column-wins"),
        pytest.param(("active", "in", "Sí, false", None), Check("active", "in", (True, False)),
                     id="true-false-words"),
        pytest.param(("postcode", "pattern", r"\d{5}", None),
                     Check("postcode", "pattern", r"\d{5}"), id="pattern-on-whole-numbers"),
    ],
)  # fmt: skip
def test_typed_rule_is_read_for_the_column_type(row, expected):
    """A rule typed as text becomes the check the user meant, in the column's type.

    Case: "120" compared as text with a number column, a trailing comma making an empty
    value, a date in another format never matching, "false" kept as text for a true/false
    column, or a pattern refused on postcodes read as whole numbers.
    Affects: core/clean/domain.py (check_from_text)
    How: reads one row of each kind and compares with the expected ``Check``.
    """
    column, op, value, other = row
    assert domain.check_from_text(column, op, value, other, FRAME) == expected


@pytest.mark.parametrize(
    ("row", "message"),
    [
        pytest.param(("age", ">", "old", None), "not a number", id="not-a-number"),
        pytest.param(("age", "between", "1", None), "two values", id="between-one-value"),
        pytest.param(("city", ">", "a", None), "not a number or a date", id="text-compared"),
        pytest.param(("age", ">=", None, "city"), "not both", id="mixed-columns"),
        pytest.param(("height", ">", "1", None), "not a column", id="unknown-column"),
        pytest.param(("active", "==", "maybe", None), "not true or false", id="not-true-false"),
        pytest.param(("age", "pattern", r"\d+", None), "whole numbers", id="pattern-decimals"),
        pytest.param(("age", "between", "120, 0", None), "lowest value first", id="upside-down"),
        pytest.param(
            ("start", "between", "2024-12-31, 2024-01-01", None),
            "lowest value first",
            id="dates-upside-down",
        ),
        pytest.param(("city", "in", " , ", None), "at least one value", id="empty-list"),
        pytest.param(("age", "<", "nan", None), "finite", id="not-a-finite-number"),
    ],
)
def test_impossible_rule_is_refused_with_the_reason(row, message):
    """A rule that cannot be checked is refused before running, saying why.

    Case: a rule that raises inside the engine, silently never matches, or that no value can
    meet: the whole column would be made missing by default.
    Affects: core/clean/domain.py (check_from_text, problems)
    How: reads each broken row and looks for the reason in the error.
    """
    column, op, value, other = row
    with pytest.raises(domain.DomainError, match=message):
        domain.check_from_text(column, op, value, other, FRAME)


def test_rules_survive_the_editor():
    """A rule shown in the editor and applied again is the same rule.

    Case: "0, 120" shown as "0.0, 120.0" and the editor drifting on every apply.
    Affects: core/clean/domain.py (check_fields, check_from_text)
    How: round-trips three rules through ``check_fields`` + ``check_from_text``.
    """
    checks = (
        Check("age", "between", (0.0, 120.0)),
        Check("end", ">=", None, "start"),
        Check("active", "==", True),
    )
    rows = [domain.check_fields(c) for c in checks]
    assert rows[0]["value"] == "0, 120"
    assert tuple(domain.check_from_text(**r, df=FRAME) for r in rows) == checks


def test_rules_of_another_dataset_are_kept_only_when_they_fit():
    """Rules a dataset cannot check are left out, each with its rule and the reason.

    Case: a ruleset saved on one dataset raising in the engine on another (a missing column,
    a number compared with text), or rules dropped without telling the user.
    Affects: core/clean/domain.py (applicable, problems, describe)
    How: five rules on ``FRAME``: two that fit, a missing column, a text value for a number
    column and a value that is not a date; checks what is kept and what each note says.
    """
    fits = (Check("age", "between", (0, 120)), Check("end", ">=", None, "start"))
    broken = (
        Check("height", ">", 1.5),
        Check("age", "<", "old"),
        Check("start", ">", "someday"),
    )
    kept, left_out = domain.applicable((*fits, *broken), FRAME)
    assert kept == fits
    assert len(left_out) == 3
    assert left_out[0].startswith("height > 1.5:") and "not a column" in left_out[0]
    assert left_out[1].startswith("age < old:") and "needs numbers" in left_out[1]
    assert "'someday' is not one" in left_out[2]
