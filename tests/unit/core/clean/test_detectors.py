"""Unit tests of ``core/clean/detectors/``: detectors whose thresholds have edge cases.
Unit level: one detector on a small frame and its ``StatsBook``."""

import pandas as pd
import pytest

from litmetrics.core.clean.detectors import (
    OTHER,
    Context,
    column_names,
    date_range,
    future_dates,
    infrequent,
    missing,
    outliers,
    spelling_variants,
    useless_columns,
)
from litmetrics.core.clean.ops import from_json
from litmetrics.core.clean.stats import StatsBook
from litmetrics.core.clean.vocabulary import Action


def _infrequent(values: list[str | None]) -> list:
    df = pd.DataFrame({"c": pd.Series(values, dtype="category")})
    return infrequent(df, StatsBook.of(df), Context())


def test_rare_categories_are_found_and_left_alone_by_default():
    """A category in a handful of rows of a short list is flagged, and nothing changes alone.

    Case: a typo that survived ("Vgo") never reported, or rare values changed with no rule
    or decision.
    Affects: core/clean/detectors/outliers.py (infrequent)
    How: 3 categories of ~330 rows each plus two values in one row each.
    """
    (found,) = _infrequent(["Vigo"] * 330 + ["Lugo"] * 330 + ["Ourense"] * 330 + ["Vgo", "?x"])
    assert found.key == "infrequent/c"
    assert found.affected == 2
    assert found.default == Action.SKIP
    assert set(found.actions) == {"set_missing", "drop_rows", "group", Action.SKIP}
    group = found.choice("group").op
    assert dict(group.pairs) == {"Vgo": OTHER, "?x": OTHER}


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([f"name {i}" for i in range(300)], id="long-tail"),
        pytest.param(["a"] * 500 + ["b"] * 500, id="two-values"),
        pytest.param(["a"] * 400 + ["b"] * 400 + ["c"] * 200 + [None] * 50, id="none-rare"),
        pytest.param([], id="empty"),
    ],
)
def test_columns_without_a_few_odd_values_are_not_flagged(values):
    """Free text, yes/no-like columns, balanced lists and empty columns raise nothing.

    Case: every value of a list of names flagged as rare, or a crash on an empty column.
    Affects: core/clean/detectors/outliers.py (infrequent)
    How: runs the detector on each column.
    """
    assert _infrequent(values) == []


def test_outlier_range_and_threshold_are_emphasized_as_written_in_the_reason():
    """The limits of an outlier range and its threshold are marked for bold exactly as the
    reason writes them.

    Case: ``emphasis`` formatted unlike the reason ("5523.0" against "5523"), so the Cleaning
    page finds nothing to bold and shows the limits as plain text.
    Affects: core/clean/detectors/outliers.py (outliers), core/clean/findings.py (Finding.emphasis)
    How: 200 values around 1 000 and one of 40 000; checks the three emphasized parts are in
    the reason.
    """
    df = pd.DataFrame({"spend": [1000.0 + (i * 37) % 200 for i in range(200)] + [40000.0]})
    (found,) = outliers(df, StatsBook.of(df), Context())
    assert len(found.emphasis) == 3
    assert all(part in found.reason for part in found.emphasis)


@pytest.mark.parametrize("scale", [1e-9, 1e-3, 1.0, 1e6], ids=["nano", "milli", "one", "mega"])
def test_outliers_and_fills_do_not_depend_on_the_unit(scale):
    """The same data in meters or in kilometers has the same outliers and the same mean.

    Case: limits rounded to 2 decimals: a column around 0.012 had the range "0.01 to 0.01", and
    every value was an outlier. A mean rounded to 6 decimals filled a tiny column with 0.
    Affects: core/clean/detectors/outliers.py (outliers), structure.py (missing),
    core/measures.py (rounded)
    How: 200 values around 12 with one of 30 and a gap, multiplied by each scale.
    """
    values = [12 + ((i * 37) % 200) / 100 for i in range(200)] + [30.0, None]
    df = pd.DataFrame({"x": pd.Series(values) * scale})
    stats = StatsBook.of(df)
    (far,) = outliers(df, stats, Context())
    assert far.affected == 1
    (gap,) = missing(df, stats, Context())
    fill = gap.choice(Action.FILL_MEAN).op.value
    assert fill == pytest.approx(df["x"].mean(), rel=1e-4)


# 1-5 scale: too few distinct values for the median and MAD.
_SCALE = [1.0, 2.0, 3.0, 4.0, 5.0] * 200
# Most rows are 0, so the MAD is 0, with more than 20 distinct values.
_MOSTLY_ZERO = [0.0] * 700 + [float(v) for v in range(1, 61)] * 5


@pytest.mark.parametrize(
    ("values", "far"),
    [
        pytest.param([*_SCALE, 50.0], {50}, id="few-distinct"),
        pytest.param([*_MOSTLY_ZERO, 500.0], {500}, id="mad-zero"),
        pytest.param([*_SCALE, -999.0, 999.0], {-999, 999}, id="both-ends"),
        pytest.param([*_SCALE, 500.0, 20_000.0], {500, 20_000}, id="one-hides-another"),
        pytest.param([-1.0] + [0.0] * 97 + [999.0] * 2, {999}, id="one-value-dominates-high"),
        pytest.param([-999.0] + [0.0] * 97 + [1.0] * 2, {-999}, id="one-value-dominates-low"),
        pytest.param([0.001, 0.002] * 50 + [1.0], {1}, id="limits-not-rounded"),
    ],
)
def test_values_behind_a_gap_are_outliers_where_the_mad_says_nothing(values, far):
    """Values set apart by a wide gap are outliers in scales and in columns of mostly one value.

    Case: a 500 in a 1-5 rating found by nothing; a -999 hiding a 999 (or a 20000 a 500); the
    search never ending when one value fills the column; limits rounded to 0 that take real
    values as outliers.
    Affects: core/clean/detectors/outliers.py (outliers, _gap_limits)
    How: runs the detector and drops the rows it proposes; only the planted values go. The
    limits and the threshold are marked as the reason writes them.
    """
    df = pd.DataFrame({"x": values})
    (found,) = outliers(df, StatsBook.of(df), Context())
    assert found.default == Action.SKIP
    assert set(df["x"]) - set(found.choice("drop_rows").op.apply(df)["x"]) == far
    assert found.affected == sum(v in far for v in values)
    assert all(part in found.reason for part in found.emphasis)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(_SCALE, id="scale"),
        pytest.param(_MOSTLY_ZERO, id="mostly-zero"),
        pytest.param([0.0] * 98 + [1.0] * 2, id="rare-flag"),
        pytest.param([*_SCALE, *[50.0] * 100], id="too-many-to-be-outliers"),
        pytest.param([1.0, 2.0, 999.0], id="too-few-rows"),
        pytest.param([7.0] * 30, id="constant"),
        pytest.param([None] * 3, id="empty"),
    ],
)
def test_columns_without_a_gap_have_no_outliers(values):
    """Clean scales, counts and flags raise nothing, and neither do groups of many rows.

    Case: the 1s of a rare flag, or a real group of values, flagged as outliers; a crash on
    an empty or constant column.
    Affects: core/clean/detectors/outliers.py (outliers, _gap_limits)
    How: runs the detector on each column.
    """
    df = pd.DataFrame({"x": pd.Series(values, dtype="float64")})
    assert outliers(df, StatsBook.of(df), Context()) == []


# The day the date detectors run in these tests.
_TODAY = Context(today=pd.Timestamp("2026-12-01"))


def _dates(*odd: str, common: int = 100) -> pd.DataFrame:
    """``common`` ordinary dates, then ``odd``, in seconds (the years go up to 9999)."""
    dates = ["2020-05-01"] * common + list(odd)
    return pd.DataFrame({"d": pd.Series(dates, dtype="datetime64[s]")})


@pytest.mark.parametrize(
    ("date", "kind"),
    [
        pytest.param("1850-05-05", "date_range", id="historical"),
        pytest.param("1900-01-01T08:30", "date_range", id="first-day-of-1900"),
        pytest.param("1900-01-02", None, id="first-accepted"),
        pytest.param("1970-01-01", None, id="epoch"),
        pytest.param("2026-12-01T18:00", None, id="later-today"),
        pytest.param("2026-12-02", "future", id="tomorrow"),
        pytest.param("2100-12-31T18:00", "future", id="last-accepted"),
        pytest.param("2101-01-01", "date_range", id="after-2100"),
        pytest.param("9999-12-31", "date_range", id="no-end"),
    ],
)
def test_each_odd_date_is_found_once(date, kind):
    """A date is out of range, in the future or ordinary, never two of them.

    Case: a limit off by one day or by the time of day, today's readings taken as future, or
    9999-12-31 reported twice.
    Affects: core/clean/detectors/invalid.py (date_range, future_dates)
    How: runs both detectors on 100 ordinary dates and one odd date.
    """
    df = _dates(date)
    stats = StatsBook.of(df)
    found = [*date_range(df, stats, _TODAY), *future_dates(df, stats, _TODAY)]
    assert [(f.kind, f.affected) for f in found] == ([(kind, 1)] if kind else [])


def test_dates_out_of_range_are_found_however_many_and_future_ones_only_when_few():
    """Only the future has a maximum share: many future dates are what the column is about.

    Case: a column full of 9999-12-31 not reported, or expiry dates emptied by default.
    Affects: core/clean/detectors/invalid.py (date_range, future_dates)
    How: 10 ordinary dates with 10 of 9999-12-31 and 10 in the future, then the detectors.
    """
    df = _dates(*["9999-12-31"] * 10, *["2030-01-01"] * 10, common=10)
    stats = StatsBook.of(df)
    (found,) = date_range(df, stats, _TODAY)
    assert (found.affected, found.default) == (10, Action.SKIP)
    assert future_dates(df, stats, _TODAY) == []


def test_emptying_future_dates_keeps_those_out_of_range():
    """Making future dates missing leaves 9999-12-31 to the decision on dates out of range.

    Case: the "never expires" dates the user left emptied by the default of another finding;
    the operation not surviving its JSON form, so a saved cleaning cannot be replayed.
    Affects: core/clean/detectors/invalid.py (future_dates), core/clean/ops.py (Where, from_json)
    How: one date of each kind; applies the operation read back from JSON.
    """
    df = _dates("2030-01-01", "9999-12-31")
    (found,) = future_dates(df, StatsBook.of(df), _TODAY)
    out = from_json(found.choice("set_missing").op.to_json()).apply(df)["d"]
    assert out.isna().sum() == 1
    assert out.iloc[-1] == df["d"].iloc[-1]


@pytest.mark.parametrize(
    ("column", "title", "reason", "emphasis"),
    [
        pytest.param(
            pd.Series(["v3"] * 3, dtype="category"),
            "Drop 'c': Constant",
            "The same value in every row: 'v3'.",
            ("'v3'",),
            id="constant-text",
        ),
        pytest.param(
            pd.Series([7.0] * 3),
            "Drop 'c': Constant",
            "The same value in every row: 7.",
            ("7",),
            id="constant-number",
        ),
        pytest.param(
            pd.Series([None] * 3, dtype="float64"),
            "Drop 'c': Empty",
            "Every value is missing.",
            (),
            id="empty",
        ),
    ],
)
def test_useless_column_says_why_and_its_constant_value(column, title, reason, emphasis):
    """The title says whether the column is empty or constant; the reason, its only value.

    Case: the value of a constant column shown nowhere, or read from the wrong place (numbers
    have no counts: theirs is the minimum), so the user drops it without knowing what it held.
    Affects: core/clean/detectors/structure.py (useless_columns)
    How: runs the detector on a constant text, a constant number and an empty column.
    """
    df = pd.DataFrame({"c": column})
    (found,) = useless_columns(df, StatsBook.of(df), Context())
    assert (found.title, found.reason, found.emphasis) == (title, reason, emphasis)


def _written(values: list[str], action: str) -> list[str]:
    """``values`` once their spelling variants are solved with ``action``."""
    df = pd.DataFrame({"c": pd.Series(values, dtype="str")})
    (found,) = spelling_variants(df, StatsBook.of(df), Context())
    return found.choice(action).op.apply(df)["c"].tolist()


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(["Vigo"] * 50 + ["VIGO"] * 50, id="category"),
        pytest.param(["Ana Gil", "ANA GIL", "Eva Rey", "Leo Paz"], id="free-text"),
    ],
)
def test_spelling_variants_are_treated_alike_in_every_column(values):
    """Every column with variants has the same description and choices, and changes nothing on
    its own.

    Case: a category unified by default while names wait for the user, or described in
    another way, so one kind of finding looks like two.
    Affects: core/clean/detectors/text.py (spelling_variants)
    How: runs the detector on a short list of categories and on mostly distinct names.
    """
    df = pd.DataFrame({"c": pd.Series(values, dtype="str")})
    (found,) = spelling_variants(df, StatsBook.of(df), Context())
    assert found.default == Action.SKIP
    assert found.reason == (
        "Equal but for case, accents or punctuation, but they may still be different things, "
        "such as two people's names. Choosing a case writes the whole column in it."
    )
    assert found.actions == ("title_case", "sentence_case", "lower_case", "upper_case", Action.SKIP)


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        pytest.param("title_case", ["A Coruña"] * 5 + ["San Xoán"], id="title"),
        pytest.param("sentence_case", ["A coruña"] * 5 + ["San xoán"], id="sentence"),
        pytest.param("lower_case", ["a coruña"] * 5 + ["san xoán"], id="lower"),
        pytest.param("upper_case", ["A CORUÑA"] * 5 + ["SAN XOÁN"], id="upper"),
    ],
)
def test_letter_case_is_written_in_the_whole_column(action, expected):
    """The case picked is written in every value, and variants end as one spelling, with the
    accents most rows use.

    Case: values without variants left in another case ("SAN XOÁN"), or the accent lost
    because the most frequent exact spelling has none: here "a coruna" has 2 rows, and each
    of the three spellings with "ñ" only one.
    Affects: core/clean/detectors/text.py (spelling_variants, _base_spelling)
    How: applies each choice to a column with one group of variants and one other value.
    """
    values = ["a coruna", "a coruna", "A CORUÑA", "A Coruña", "a coruña", "SAN XOÁN"]
    assert _written(values, action) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("O'BRIEN", "O'Brien", id="apostrophe-name"),
        pytest.param("DON'T", "Don't", id="apostrophe-contraction"),
        pytest.param("3RD AVENUE", "3rd Avenue", id="after-digit"),
        pytest.param("VILA-REAL", "Vila-Real", id="hyphen"),
        pytest.param("CORUN\u0303A", "Coruña", id="accent-stored-apart"),
        pytest.param("ЛИДИЯ", "Лидия", id="another-alphabet"),
    ],
)
def test_title_case_capitalizes_words_only(value, expected):
    """Title Case capitalizes the start of each word and nothing inside it.

    Case: ``str.title`` gives "Don'T" and "3Rd"; an accent stored as a character of its own
    splits the word ("CoruñA"); a text with no Latin letters is skipped, or taken as a
    spelling of another one.
    Affects: core/clean/detectors/text.py (spelling_variants, _title_case)
    How: writes in Title Case a column with the value and the variants that raise the finding.
    """
    assert _written(["Vigo", "VIGO", "ЛУГО", value], "title_case") == [
        "Vigo", "Vigo", "Луго", expected,
    ]  # fmt: skip


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(["-5", "5"], id="minus-sign"),
        pytest.param(["+34", "34"], id="plus-sign"),
        pytest.param(["1,5", "1.5"], id="decimal-mark"),
        pytest.param(["C++", "C"], id="plus-symbol"),
        pytest.param(["C#", "C"], id="hash"),
        pytest.param(["50%", "50"], id="percent"),
        pytest.param(["10 €", "10"], id="currency"),
    ],
)
def test_signs_and_symbols_tell_values_apart(values):
    """Values that differ in a sign or symbol are not spellings of one value.

    Case: punctuation removed before comparing, so a case choice rewrites "-5" as "5" or
    "C++" as "C" without a word, also in numbers stored as text before Types reads them.
    Affects: core/clean/detectors/text.py (spelling_variants), core/quality.py (plain_spelling)
    How: runs the detector on each pair, both in the same column.
    """
    df = pd.DataFrame({"c": pd.Series(values * 3, dtype="str")})
    assert spelling_variants(df, StatsBook.of(df), Context()) == []


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(["VILA-REAL", "Vila Real"], id="hyphen-between-words"),
        pytest.param(["St. James", "st james"], id="dot"),
        pytest.param(["n-5", "N 5"], id="hyphen-after-letter"),
    ],
)
def test_punctuation_between_words_is_still_a_variant(values):
    """Punctuation that only separates words still makes spelling variants.

    Case: keeping signs also keeps the hyphen of "Vila-Real" or the dot of "St.", so the
    variants the detector is for are no longer found.
    Affects: core/quality.py (plain_spelling)
    How: runs the detector on each pair and checks they make one group.
    """
    df = pd.DataFrame({"c": pd.Series(values, dtype="str")})
    (found,) = spelling_variants(df, StatsBook.of(df), Context())
    assert found.affected == 1


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(["Coruna", "Coruña"], id="plain-first"),
        pytest.param(["Coruña", "Coruna"], id="accented-first"),
    ],
)
def test_spelling_with_accents_wins_a_tie(values):
    """When two spellings have as many rows, the one with accents is kept.

    Case: the first spelling met wins the tie, so which one is kept depends on the order of
    the rows, and an accent is lost half of the time.
    Affects: core/clean/detectors/text.py (_base_spelling, _accents)
    How: one row of each spelling, in both orders, written in Title Case.
    """
    assert _written(values, "title_case") == ["Coruña", "Coruña"]


def test_cleaned_names_never_collide():
    """Two columns never end with the same name after their names are cleaned.

    Case: " a" and "a " both renamed to "a" (the run failed on the repeated name), or a name
    cleaned into one that another column already has.
    Affects: core/clean/detectors/structure.py (column_names)
    How: a frame with both cases and one name free to clean; reads the renames proposed.
    """
    df = pd.DataFrame([[1, 2, 3, 4, 5]], columns=[" a", "a ", "b", "b ", "c  d"])
    (found,) = column_names(df, StatsBook.of(df), Context())
    assert found.choice("apply").op.pairs == ((" a", "a"), ("c  d", "c d"))
