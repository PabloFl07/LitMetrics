"""The cleaning engine end to end: dirty data -> detectors -> decisions -> clean data -> report.

Integration level: real frames from ``fixtures/dirty.py`` (typed as the Load page types them)
go through ``Cleaner.run`` with the real detectors, rulesets, stores and report templates.
"""

import json
from dataclasses import replace

import pandas as pd
import pytest
from fixtures import dirty
from fixtures.files import sqlite_tables
from fixtures.rulesets import FILL_RULES, rule, when
from fixtures.rulesets import ruleset as ruleset_data

from litmetrics.core.clean import Check, Cleaner, replay, report
from litmetrics.core.clean.checkpoints import Checkpoints
from litmetrics.core.clean.result import clean_dataset
from litmetrics.core.clean.ruleset import built_in_ruleset, ruleset_of
from litmetrics.core.clean.steps import (
    found_if_on,
    split_variants,
    steps_by_check,
    steps_by_rule,
)
from litmetrics.core.clean.vocabulary import Action, DecidedBy, Status
from litmetrics.core.io import formats
from litmetrics.core.io.base import LoadedDataset, Source
from litmetrics.core.io.export import unparsed_report
from litmetrics.core.schema import SemanticType, prepare_dataset

# The fill rules (``fixtures/rulesets.py``) as a parsed ruleset.
FILL = ruleset_of(ruleset_data(rules=list(FILL_RULES)))


def _step(run, key):
    return next(s for s in run.steps if s.finding.key == key)


def _affected_by(run, key):
    """The keys of the findings whose steps changed the result of the finding ``key``."""
    return [run.steps[influence.step].finding.key for influence in _step(run, key).after]


@pytest.mark.parametrize("name", list(dirty.DATASETS), ids=list(dirty.DATASETS))
def test_built_in_ruleset_leaves_no_planted_mess(name):
    """On three unrelated datasets, the standard ruleset removes what is certainly wrong.

    Case: a detector that only works on the dataset it was written for (a rule that knows a
    column), or an operation that breaks on another mix of dtypes.
    Affects: core/clean/detectors/, ops.py, engine.py, rulesets/litmetrics-1.json
    How: cleans each dirty dataset with the defaults and checks there are no duplicate rows
    and no text with spaces at the ends.
    """
    df = dirty.DATASETS[name]()
    run = Cleaner(df, name).run(today=dirty.TODAY)
    clean = run.df
    assert not clean.duplicated().any()
    for column in clean.columns:
        series = clean[column]
        if series.dtype == "str" or isinstance(series.dtype, pd.CategoricalDtype):
            text = series.dropna().astype("str")
            assert (text == text.str.strip()).all(), column
    assert df.shape == dirty.DATASETS[name]().shape  # the input is not changed


def test_dates_out_of_range_and_999_are_found_but_left_to_the_user():
    """A date out of range and a 999 are reported, and stay until the user decides.

    Case: 1900-01-01 or 999 blanked by a default, or no longer found by any detector.
    Affects: core/clean/detectors/invalid.py (date_range), core/clean/detectors/outliers.py
    (outliers), core/clean/engine.py
    How: cleans ``customers`` by default, and with its dates out of range made missing.
    """
    cleaner = Cleaner(dirty.customers(), "customers")
    old = pd.Timestamp("1900-01-01")
    run = cleaner.run(today=dirty.TODAY)
    for key in ("date_range/fecha_alta", "outliers/edad"):
        assert _step(run, key).finding.affected > 0
        assert not _step(run, key).applied
    assert (run.df["fecha_alta"] == old).any() and (run.df["edad"] == 999).any()
    run = cleaner.run(decisions={"date_range/fecha_alta": "set_missing"}, today=dirty.TODAY)
    assert not (run.df["fecha_alta"] == old).any()


def test_types_and_spellings_are_fixed():
    """Yes/no becomes boolean, "10%" a number, and one city has one spelling in the case the
    user picks.

    Case: yes/no needing its spellings unified first ("Si" and "sí"; nothing unifies them by
    default), or text operations on categories turning the column into plain text.
    Affects: core/clean/detectors/ (spelling, boolean), core/schema.py (numbers), core/values.py
    How: cleans ``customers`` with the cities in Title Case; checks dtypes and distinct cities.
    """
    run = Cleaner(dirty.customers(), "customers").run(
        decisions={"spelling/ciudad": "title_case"}, today=dirty.TODAY
    )
    df = run.df
    assert str(df["acepta_publicidad"].dtype) == "boolean"
    assert df["acepta_publicidad"].notna().all()
    assert set(df["descuento"].unique()) == {0, 5, 10, 15, 20}
    assert isinstance(df["ciudad"].dtype, pd.CategoricalDtype)
    assert set(df["ciudad"].dropna().unique()) == {
        "A Coruña",
        "Vigo",
        "Santiago",
        "Lugo",
        "Ourense",
    }
    assert "nombre" in df.columns and "notas" not in df.columns


def test_letter_case_counts_the_variants_it_merges_towards_the_limit():
    """Spelling variants wait for the user; the case picked shows each cell it rewrites, but
    only the variants it merges count towards the limit of cells changed.

    Case: a case applied on its own; its step counting only the variants; or the case given to
    the rest of the column using up the limit, so the defaults after it are not applied.
    Affects: core/clean/engine.py (_narrow, _cost), core/clean/findings.py (Choice.affected)
    How: cleans ``customers`` by default and with the cities in capitals. The cells expected
    are those of the cities, as the spelling stage gets them, not in capitals.
    """
    cleaner = Cleaner(dirty.customers(), "customers")
    plain = cleaner.run(today=dirty.TODAY)
    spelling = [s for s in plain.steps if s.finding.kind == "spelling"]
    assert {s.finding.column for s in spelling} >= {"ciudad", "acepta_publicidad"}
    assert {s.status for s in spelling} == {Status.PENDING}

    run = cleaner.run(decisions={"spelling/ciudad": "upper_case"}, today=dirty.TODAY)
    step = _step(run, "spelling/ciudad")
    cities = dirty.customers()["ciudad"].astype("str").str.strip()
    cities = cities[cities.notna() & (cities != "?")]
    expected = int((cities != cities.str.upper().replace("A CORUNA", "A CORUÑA")).sum())
    merged = _step(plain, "spelling/ciudad").finding.affected
    assert step.finding.affected == expected > merged
    assert run.cells_changed - plain.cells_changed == merged


def test_extra_spaces_never_use_up_the_limit_of_cells_changed():
    """Removing extra spaces changes no meaning, so the defaults after it still fit the limit.

    Case: the limit shared by order of arrival, so the spaces of a whole column (first stage)
    leave the "no value" markers after them not applied.
    Affects: core/clean/engine.py (_cost, _over_limit)
    How: 50 of 100 cells have extra spaces and 2 are "?", under a limit of 5 % of the cells.
    """
    df = pd.DataFrame({
        "t": [" v"] * 50,
        "u": ["?", "?"] + [f"w{i}" for i in range(48)],
    }).astype("str")  # fmt: skip
    ruleset = ruleset_of(ruleset_data(limits={"max_rows_dropped": 1.0, "max_cells_changed": 0.05}))
    run = Cleaner(df, "spaces").run(ruleset, today=dirty.TODAY)
    assert _step(run, "spaces/t").applied
    assert _step(run, "markers/u").applied
    assert run.cells_changed == 2


def test_rows_equal_once_a_missing_value_is_filled_are_duplicates():
    """Duplicate rows are looked for after missing values are filled.

    Case: duplicates found before the fill, so two rows apart only by a missing value end equal
    in the clean dataset and are never reported.
    Affects: core/clean/detectors/__init__.py (STAGES), core/clean/engine.py
    How: ("a", 5) and ("a", missing); the missing value is filled with the median, 5.
    """
    df = pd.DataFrame({"k": ["a", "a", "b", "c"], "n": [5.0, None, 5.0, 7.0]})
    run = Cleaner(df, "fill").run(decisions={"missing/n": "fill_median"}, today=dirty.TODAY)
    assert _step(run, "missing/n").applied
    assert _step(run, "duplicates").finding.affected == 1
    assert _affected_by(run, "duplicates") == ["missing/n"]


def test_rule_on_each_value_changes_only_the_values_that_meet_it():
    """``outliers whose value > X: make missing`` blanks only those outliers and counts them.

    Case: the condition on ``value`` ignored (every outlier blanked), tested as a column
    measure (never true), or the step and the limits counting the whole finding.
    Affects: core/clean/engine.py (resolve, the run loop), core/clean/steps.py (Decision.only),
    core/clean/ruleset/model.py (Rule.narrowed), core/clean/ops.py (Where)
    How: on ``shipments`` with half of its 9 000 kg outliers made 600 kg, makes missing the
    outliers above 1 000 kg and compares with the default run.
    """
    df = dirty.shipments()
    planted = df.index[df["weight_kg"] == 9_000]
    df.loc[planted[: len(planted) // 2], "weight_kg"] = 600.0
    cleaner = Cleaner(df, "shipments")
    plain = cleaner.run(today=dirty.TODAY)
    outliers = _step(plain, "outliers/weight_kg").finding
    cut = 1_000
    ruleset = ruleset_of(ruleset_data(rules=[rule(
        subject="outliers", action="set_missing", when=when("value", ">", cut),
    )]))  # fmt: skip
    run = cleaner.run(ruleset, today=dirty.TODAY)
    step = _step(run, "outliers/weight_kg")
    assert (step.decided_by, step.action) == (DecidedBy.RULE, "set_missing")
    assert step.rule == "outliers whose value > 1000: set_missing"
    above = int((plain.df["weight_kg"] > cut).sum())
    assert 0 < step.finding.affected == above < outliers.affected
    assert not (run.df["weight_kg"] > cut).any()
    assert run.df["weight_kg"].isna().sum() == plain.df["weight_kg"].isna().sum() + above
    assert run.cells_changed - plain.cells_changed == above
    assert (run.df["weight_kg"] == 600).any()  # outliers below the cut stay
    pd.testing.assert_frame_equal(replay(df, run.ops), run.df)


def test_rule_on_each_value_that_meets_none_is_reported_not_applied():
    """A rule whose value condition no value meets applies nothing and says why.

    Case: an empty operation recorded as applied, or the step losing its count.
    Affects: core/clean/engine.py (the run loop)
    How: negatives below -1 000 000 on ``customers``, where none is that low.
    """
    ruleset = ruleset_of(ruleset_data(rules=[rule(
        subject="negatives", action="drop_rows", when=when("value", "<", -1_000_000),
    )]))  # fmt: skip
    step = _step(Cleaner(dirty.customers(), "customers").run(ruleset, today=dirty.TODAY),
                 "negatives/ingresos")  # fmt: skip
    assert (step.decided_by, step.action) == (DecidedBy.RULE, Action.SKIP)
    assert step.finding.affected > 0 and "No value" in step.why


def test_user_decision_beats_rules_and_rules_beat_defaults():
    """The user's decision wins over a matching rule, which wins over the default.

    Case: a ruleset rule overriding what the user chose for one finding.
    Affects: core/clean/engine.py (resolve), core/clean/ruleset/
    How: the fill rules decide ``missing/temperature_c``; the user then picks ``drop_rows``.
    """
    ruleset = FILL
    cleaner = Cleaner(dirty.sensors(), "sensors")
    by_rule = _step(cleaner.run(ruleset, today=dirty.TODAY), "missing/temperature_c")
    assert (by_rule.decided_by, by_rule.action) == (DecidedBy.RULE, by_rule.action)
    assert by_rule.rule.startswith("missing whose")
    run = cleaner.run(ruleset, decisions={"missing/temperature_c": "drop_rows"}, today=dirty.TODAY)
    by_user = _step(run, "missing/temperature_c")
    assert (by_user.decided_by, by_user.action) == (DecidedBy.USER, "drop_rows")
    assert run.df["temperature_c"].notna().all()


@pytest.mark.parametrize("action", ["drop_rows", Action.SKIP])
def test_a_rule_that_does_what_the_user_chose_is_the_one_that_decides(action):
    """When a rule does just what the user chose, the step is the rule's, with its reason.

    Case: the step still marked as the user's, leaving a finding as it is not counted as
    the same decision, or the step not saying that a choice of the user is still kept.
    Affects: core/clean/engine.py (resolve, _settle), core/clean/steps.py (steps_by_rule)
    How: a rule on the negatives of ``customers`` and the same action chosen by the user;
    compares with the run without the user's choice.
    """
    ruleset = ruleset_of(ruleset_data(rules=[rule(subject="negatives", action=action, why="w")]))
    cleaner = Cleaner(dirty.customers(), "customers")
    run = cleaner.run(ruleset, decisions={"negatives/ingresos": action}, today=dirty.TODAY)
    step = _step(run, "negatives/ingresos")
    assert (step.decided_by, step.chosen, step.why) == (DecidedBy.RULE, action, "w")
    assert step.confirmed
    ((_, decided),) = steps_by_rule(ruleset, run.steps)
    assert step in decided
    alone = cleaner.run(ruleset, today=dirty.TODAY)
    assert not _step(alone, "negatives/ingresos").confirmed
    pd.testing.assert_frame_equal(run.df, alone.df)


@pytest.mark.parametrize(
    ("cut", "by"),
    [
        pytest.param(-1_000_000, DecidedBy.USER, id="meets-none"),
        pytest.param(-5, DecidedBy.USER, id="meets-some"),
        pytest.param(0, DecidedBy.RULE, id="meets-all"),
    ],
)
def test_a_rule_on_some_values_never_reduces_what_the_user_chose(cut, by):
    """A rule on each value with the user's action decides only when every value meets it;
    otherwise the user's choice applies to all of them.

    Case: the step given to the rule because the action is the same, so the values that do
    not meet its condition are no longer changed.
    Affects: core/clean/engine.py (_narrow, resolve)
    How: negatives of -1 and -10 made missing by the user, with a rule that makes missing
    those below a cut that none, some or all of them meet.
    """
    # "id" keeps the two rows different once both values are missing.
    df = pd.DataFrame({"n": [*range(1, 101), -1, -10], "id": range(102)})
    ruleset = ruleset_of(ruleset_data(rules=[rule(
        subject="negatives", action="set_missing", when=when("value", "<", cut),
    )]))  # fmt: skip
    run = Cleaner(df, "n").run(ruleset, decisions={"negatives/n": "set_missing"}, today=dirty.TODAY)
    step = _step(run, "negatives/n")
    assert (step.decided_by, step.applied, step.finding.affected) == (by, True, 2)
    assert run.df["n"].isna().sum() == 2


def test_limits_block_rules_but_not_the_user():
    """A rule that would drop more rows than the limit is skipped; the user is not blocked.

    Case: rules piling up drops without control (several "drop rows" for missing values).
    Affects: core/clean/engine.py (_over_limit), core/clean/ruleset/model.py (Limits)
    How: a ruleset drops rows with missing values under a 1 % limit; then the user asks for it.
    """
    ruleset = ruleset_of(
        ruleset_data(
            limits={"max_rows_dropped": 0.01, "max_cells_changed": 1.0},
            rules=[rule(action="drop_rows")],
        )
    )
    df = dirty.sensors()
    cleaner = Cleaner(df, "sensors")
    run = cleaner.run(ruleset, today=dirty.TODAY)
    blocked = _step(run, "missing/temperature_c")
    assert (blocked.decided_by, blocked.action) == (DecidedBy.LIMIT, Action.SKIP)
    assert (blocked.status, blocked.chosen) == (Status.NOT_APPLIED, "drop_rows")
    assert run.rows_dropped <= 0.01 * len(df)
    forced = cleaner.run(
        ruleset, decisions={"missing/temperature_c": "drop_rows"}, today=dirty.TODAY
    )
    step = _step(forced, "missing/temperature_c")
    # The rule has the same action, but the limit blocks it: only the user's choice applies.
    assert step.applied and (step.decided_by, step.rule) == (DecidedBy.USER, "")


def test_changing_a_decision_reuses_the_steps_before_it():
    """A changed decision recomputes only what comes after it, with the same result as cold.

    Case: a stale checkpoint reused after a decision changed (wrong data), or nothing reused.
    Affects: core/clean/engine.py (_Chain, Cleaner._detect), core/clean/checkpoints.py
    How: runs, changes the outliers decision, and compares the result and the detector results
    added to the store with those of a fresh ``Cleaner``.
    """
    df = dirty.shipments()
    reused, fresh = Checkpoints(), Checkpoints()
    cleaner = Cleaner(df, "shipments", reused)
    cleaner.run(today=dirty.TODAY)
    detected = len(reused.findings)
    decisions = {"outliers/weight_kg": "drop_rows"}
    warm = cleaner.run(decisions=decisions, today=dirty.TODAY)
    cold = Cleaner(df, "shipments", fresh).run(decisions=decisions, today=dirty.TODAY)
    assert 0 < len(reused.findings) - detected < len(fresh.findings)
    assert warm.key == cold.key
    pd.testing.assert_frame_equal(warm.df, cold.df)
    assert (warm.df["weight_kg"] < 9_000).all()


def test_more_steps_than_checkpoints_still_start_from_the_loaded_data():
    """A run with more operations than states kept never takes a cleaned state as the input.

    Case: the dataset as loaded was dropped from the store, and a later state was saved in its
    place: the next runs cleaned data already cleaned, or failed with ``IndexError``.
    Affects: core/clean/engine.py (Cleaner, _Chain.state), core/clean/checkpoints.py
    How: cleans 6 columns with spaces keeping 3 states, then leaves one column as it is, and
    compares each run with a cleaner that keeps every state.
    """
    df = pd.DataFrame({f"c{i}": [f" a{i}", "b ", "n/a", "d"] * 5 for i in range(6)})
    few, all_kept = Cleaner(df, "wide", Checkpoints(3)), Cleaner(df, "wide")
    for decisions in ({}, {"spaces/c0": Action.SKIP}, {}):
        run = few.run(decisions=decisions, today=dirty.TODAY)
        expected = all_kept.run(decisions=decisions, today=dirty.TODAY)
        assert len(run.ops) > 3
        pd.testing.assert_frame_equal(run.df, expected.df)
        assert run.steps == expected.steps


def _loaded(table: pd.DataFrame) -> LoadedDataset:
    """``table``, of text columns, read from a SQLite file and typed as the Load page does."""
    source = Source(sqlite_tables({"t": table}), "t.db", "id")
    dataset, _ = prepare_dataset(formats.load(source, formats.detect_options(source)))
    return dataset


def test_codes_are_not_made_numbers_by_default():
    """Postal codes and phones stay as written, and can still be made numbers; amounts are.

    Case: Cleaning undid what the loader protects: "01001" became 1001 without being asked.
    Affects: core/clean/detectors/types.py (numbers_as_text), core/values.py (are_codes),
    core/schema.py
    How: cleans a table of codes, phones and amounts, with the defaults and then choosing the
    conversion of the codes.
    """
    table = pd.DataFrame({
        "cp": [f"0{1000 + i}" for i in range(30)],
        "phone": [f"612 34 56 {i + 10}" for i in range(30)],
        "price": [f"1 {i + 100} €" for i in range(30)],
    })  # fmt: skip
    cleaner = Cleaner(_loaded(table).df, "codes")
    run = cleaner.run(today=dirty.TODAY)
    assert run.df["cp"].astype("str").tolist() == table["cp"].tolist()
    assert run.df["phone"].tolist() == table["phone"].tolist()
    assert run.df["price"].iloc[0] == 1100
    assert "look like codes" in _step(run, "numbers/cp").finding.reason
    chosen = cleaner.run(decisions={"numbers/cp": "apply"}, today=dirty.TODAY)
    assert chosen.df["cp"].iloc[0] == 1000


def test_clean_dataset_has_the_values_of_its_run():
    """The dataset used or exported after Cleaning loses nothing its report does not say.

    Case: typing the result again turned a column left as text into numbers, and its values
    that were not numbers became missing: the dataset used was not the one exported.
    Affects: core/schema.py (prepare_cleaned), core/clean/result.py (clean_dataset)
    How: cleans a table whose columns reach 95% of numbers or dates only once "unknown" is made
    missing. Those with other words keep them; the one where all are dates becomes dates.
    """
    gaps = ["unknown"] * 15
    days = [f"2024-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(180)]
    table = pd.DataFrame({
        "amount": [str(3 * i + 1) for i in range(177)] + ["abc", "12x", "x"] + gaps,
        "mostly_dates": [*days[:177], "soon", "later", "never", *gaps],
        "dates": days + gaps,
    })  # fmt: skip
    loaded = _loaded(table)
    run = Cleaner(loaded.df, "t").run(today=dirty.TODAY)
    clean, schema = clean_dataset(run, loaded)
    assert clean.df.isna().sum().to_dict() == run.df.isna().sum().to_dict()
    assert {"abc", "12x"} <= set(clean.df["amount"])
    assert {"soon", "later"} <= set(clean.df["mostly_dates"])
    assert schema.type_of("dates") is SemanticType.DATETIME


def test_clean_dataset_still_warns_of_values_that_could_not_be_read():
    """The clean dataset lists the unread values that are still empty, by their new row.

    Case: exporting it gave no warning of values lost when loading; or it listed values in
    rows that were dropped, or the rows of the original file.
    Affects: core/clean/result.py (_still_unread, _origins), core/clean/ops.py (Op.rows),
    core/io/export.py (unparsed_report)
    How: 60 amounts with two words, in rows 11 and 41, in a column whose name has a space at
    the end. Rows 1 and 2 are equal (row 2 is dropped) and so is dropped row 41, whose date
    breaks a column rule. Then the gaps are filled: nothing is left to warn of.
    """
    amounts = [str(i) for i in range(60)]
    amounts[10], amounts[40], amounts[1] = "ten", "forty", amounts[0]
    days = pd.Series(pd.date_range("2024-01-01", periods=60)).dt.strftime("%Y-%m-%d")
    days[1], days[40] = days[0], "2019-05-05"
    loaded = _loaded(pd.DataFrame({"amount ": amounts, "day": days}))
    assert loaded.unparsed["amount "] == 2
    rule = Check("day", ">=", "2020-01-01")
    decisions = {f"domain/day/{rule.text}": "drop_rows"}
    cleaner = Cleaner(loaded.df, "t")
    run = cleaner.run(domain=(rule,), decisions=decisions, today=dirty.TODAY)
    clean, _ = clean_dataset(run, loaded)
    assert len(clean.df) == 58
    (line,) = unparsed_report(clean).to_dict("records")
    assert (line["row"], line["column"], line["value"]) == (10, "amount", "ten")
    assert pd.isna(clean.df["amount"].iloc[line["row"] - 1])
    filled = cleaner.run(decisions={"missing/amount ": "fill_median"}, today=dirty.TODAY)
    assert unparsed_report(clean_dataset(filled, loaded)[0]).empty


def test_duplicates_made_by_dropping_a_column_say_so():
    """Rows that become equal when a column is dropped are "affected by" that step.

    Case: the engine took dropping a column as changing nothing a duplicate depends on.
    Affects: core/clean/engine.py (affects, _influences)
    How: two rows differ only in a constant column with a gap, which the user drops.
    """
    df = pd.DataFrame({"a": [1, 1, 2, 3], "tick": ["x", None, "x", "x"]})
    run = Cleaner(df, "t").run(decisions={"useless/tick": "drop_column"}, today=dirty.TODAY)
    assert _step(run, "duplicates").finding.affected == 1
    assert _affected_by(run, "duplicates") == ["useless/tick"]


def test_infinite_values_never_reach_the_other_rows():
    """A column with infinite values is filled with finite ones and its report is valid JSON.

    Case: the mean of a column with ``inf`` is ``inf``: every gap was filled with it, and the
    JSON report had ``Infinity``, which is not JSON.
    Affects: core/clean/stats.py (_number_stats), core/clean/detectors/ (missing, outliers),
    core/clean/report.py (_plain)
    How: fills the gaps with the mean, checks that ``inf`` is found as an outlier, and reads the
    report of it and of a column that is all ``inf`` refusing constants.
    """
    inf = float("inf")
    df = pd.DataFrame({"x": [1.5, 2.5, inf, None, 3.5] * 5, "all": [inf] * 25, "k": range(25)})
    run = Cleaner(df, "t").run(decisions={"missing/x": "fill_mean"}, today=dirty.TODAY)
    assert run.df["x"].iloc[3] == 2.5
    assert _step(run, "outliers/x").finding.affected == 5

    def refuse(constant: str) -> None:
        raise AssertionError(f"{constant} is not JSON")

    json.loads(report.render_json(report.build(run)), parse_constant=refuse)


@pytest.mark.parametrize(
    ("action", "rows", "expected"),
    [
        pytest.param("set_missing", 2_020, "missing", id="default-makes-missing"),
        pytest.param("drop_rows", 2_000, "dropped", id="drop-rows"),
        pytest.param("clip", 2_020, "at-limit", id="clip-to-the-other-column"),
        pytest.param(Action.SKIP, 2_020, "kept", id="only-report"),
    ],
)
def test_cross_column_domain_rule(action, rows, expected):
    """A leaving date before the sign-up date is handled as the user chose for that rule.

    Case: a domain rule between two columns that compares the wrong way, or whose "clip"
    moves the value to a constant instead of to the other column.
    Affects: core/clean/ops.py (Check, SetMissingWhere, DropRowsWhere, ClipWhere),
    core/clean/detectors/invalid.py (domain)
    How: ``fecha_baja >= fecha_alta`` on ``customers`` with each action, before duplicates.
    """
    rule = Check("fecha_baja", ">=", other="fecha_alta")
    df = dirty.customers()
    broken = rule.broken(df)
    assert broken.sum() >= 20
    decisions = {f"domain/fecha_baja/{rule.text}": action} if action != "set_missing" else {}
    run = Cleaner(df, "customers").run(domain=(rule,), decisions=decisions, today=dirty.TODAY)
    step = _step(run, f"domain/fecha_baja/{rule.text}")
    assert step.action == action
    after = run.df
    if expected == "kept":
        assert rule.broken(after).any()
    else:
        assert not rule.broken(after).any()
    if expected == "at-limit":
        moved = after["fecha_baja"] == after["fecha_alta"]
        assert moved.sum() >= 20


def test_replaying_the_operations_gives_the_same_dataset():
    """The operations of a run, applied again in order, rebuild its clean dataset.

    Case: an operation that depends on something besides its fields (positions, today).
    Affects: core/clean/engine.py (replay), core/clean/ops.py
    How: replays ``run.ops`` on the input and compares with ``run.df``.
    """
    df = dirty.customers()
    run = Cleaner(df, "customers").run(
        domain=(Check("edad", "between", (0, 120)),), today=dirty.TODAY
    )
    pd.testing.assert_frame_equal(replay(df, run.ops), run.df)


def test_report_says_who_decided_and_shows_columns_before_and_after():
    """The report names the rule or person behind each step, and every column's change, and
    lists no sample values of the findings.

    Case: the report losing the reason of a rule, a dropped column missing from it, or the
    sample values (removed from the page) coming back into it.
    Affects: core/clean/report.py (build, render_*), core/templates/clean_report.*
    How: a run with a rule and a user decision, checked in JSON, Markdown and HTML.
    """
    ruleset = FILL
    run = Cleaner(dirty.customers(), "customers").run(
        ruleset, decisions={"missing/ciudad": "fill_mode"}, today=dirty.TODAY
    )
    data = json.loads(report.render_json(report.build(run)))
    by = {s["finding"]: (s["decided_by"], s["rule"]) for s in data["steps"]}
    assert by["missing/ciudad"] == (DecidedBy.USER, "")
    assert by["missing/ingresos"][0] == DecidedBy.RULE
    notas = next(c for c in data["columns"] if c["name"] == "notas")
    assert notas["before"]["missing"] == 2_020 and notas["after"] is None
    markdown, html = report.render_markdown(data), report.render_html(data)
    assert "`missing whose" in markdown
    assert "<strong>Extra spaces in &#39; nombre &#39;</strong>" in html  # escaped
    assert "Examples" not in markdown and "-&gt;" not in html


def test_every_rule_is_listed_with_the_steps_it_decided():
    """Each rule of the ruleset comes with the findings it decided, including none.

    Case: a rule that matched nothing missing from the list (the user cannot see it exists),
    a step blocked by a limit not counted for its rule, or a repeated rule given the steps of
    the first.
    Affects: core/clean/steps.py (steps_by_rule)
    How: on ``sensors``, a rule that drops rows with missing values under a 1 % limit, the
    same rule again, and a rule on duplicates that never matches (none are left to skip).
    """
    drop = rule(action="drop_rows")
    never = rule(subject="outliers", action="clip", when=when("column_share", ">", 2))
    ruleset = ruleset_of(ruleset_data(
        limits={"max_rows_dropped": 0.01, "max_cells_changed": 1.0}, rules=[drop, drop, never],
    ))  # fmt: skip
    run = Cleaner(dirty.sensors(), "sensors").run(ruleset, today=dirty.TODAY)
    (first, decided), (_, again), (third, none) = steps_by_rule(ruleset, run.steps)
    assert first is ruleset.rules[0] and third is ruleset.rules[2]
    assert decided and {s.finding.kind for s in decided} == {"missing"}
    assert any(s.decided_by == DecidedBy.LIMIT for s in decided)
    assert again == () and none == ()


@pytest.mark.parametrize(
    ("cut", "affected"),
    [pytest.param(0, 2, id="all-values"), pytest.param(-5, 1, id="values-that-meet-it")],
)
def test_a_general_rule_turned_off_says_what_it_would_touch(cut, affected):
    """A rule turned off decides nothing, and lists the findings it would decide with the
    values it would touch; not one where the user's choice would win over it.

    Case: a rule on each value listed with the whole finding, or a rule said to affect a
    finding it would not decide.
    Affects: core/clean/engine.py (_if_on), core/clean/steps.py (found_if_on),
    core/clean/ruleset/model.py (if_on)
    How: negatives of -1 and -10 with a rule, turned off, that drops those below a cut;
    compares with the rule turned on, then with the user leaving them as they are.
    """
    df = pd.DataFrame({"n": [*range(1, 101), -1, -10], "id": range(102)})
    on = ruleset_of(ruleset_data(rules=[rule(
        subject="negatives", action="drop_rows", when=when("value", "<", cut),
    )]))  # fmt: skip
    off = replace(on, rules_off=frozenset({on.rules[0].text}))
    cleaner = Cleaner(df, "n")
    run = cleaner.run(off, today=dirty.TODAY)
    (found,) = found_if_on(on.rules[0], run.steps)
    assert _step(run, "negatives/n").decided_by == DecidedBy.DEFAULT
    assert steps_by_rule(off, run.steps) == ((on.rules[0], ()),)
    applied = _step(cleaner.run(on, today=dirty.TODAY), "negatives/n")
    assert (found.key, found.affected) == ("negatives/n", affected)
    assert applied.finding.affected == affected
    left = cleaner.run(off, decisions={"negatives/n": Action.SKIP}, today=dirty.TODAY)
    assert found_if_on(on.rules[0], left.steps) == ()


def test_a_column_rule_turned_off_is_checked_but_changes_nothing():
    """A column rule turned off keeps its step and what breaks it, and the result is the one
    without the rule, whoever chose its action.

    Case: the operation applied or counted towards the limits although the rule is off, or
    the report saying that it was decided to leave the values.
    Affects: core/clean/engine.py (_settle), core/clean/steps.py (Step.status), core/clean/report.py
    (_label)
    How: a rule on the ages of ``customers``, turned off, with and without a choice of the
    user to drop their rows; compares with a run without the rule.
    """
    check = Check("edad", "between", (0.0, 120.0))
    off = replace(built_in_ruleset(), checks_off=frozenset({check.text}))
    cleaner = Cleaner(dirty.customers(), "customers")
    without = cleaner.run(today=dirty.TODAY)
    for decisions in ({}, {f"domain/edad/{check.text}": "drop_rows"}):
        run = cleaner.run(off, domain=(check,), decisions=decisions, today=dirty.TODAY)
        ((_, step),) = steps_by_check((check,), run.steps)
        assert step is not None and step.finding.affected > 0
        assert (step.status, step.applied, step.op) == (Status.OFF, False, None)
        assert step.chosen_by_user == bool(decisions)
        assert (run.rows_dropped, run.cells_changed) == (
            without.rows_dropped, without.cells_changed,
        )  # fmt: skip
        pd.testing.assert_frame_equal(run.df, without.df)
        (reported,) = [s for s in report.build(run)["steps"] if s["status"] == Status.OFF]
        assert reported["action_label"] == "Nothing: rule turned off"


@pytest.mark.parametrize(
    ("check", "decisions", "expected"),
    [
        pytest.param(Check("ciudad", "in", ("a coruña", "Vigo")), {},
                     {"A Coruña", "A CORUÑA", "a coruna"}, id="accent-told-apart"),
        pytest.param(Check("ciudad", "!=", "A CORUNA"), {},
                     {"A Coruña", "A CORUÑA", "a coruna"}, id="not-equal"),
        pytest.param(Check("ciudad", "in", ("A Coruña", "A Coruna")), {}, set(),
                     id="every-spelling-listed"),
        pytest.param(Check("ciudad", "==", "Vigo"), {}, set(), id="value-without-variants"),
        pytest.param(Check("ciudad", "pattern", "A Coruña"), {}, set(), id="pattern"),
        pytest.param(Check("ciudad", "==", "A Coruña"), {"spelling/ciudad": "lower_case"},
                     set(), id="resolved"),
        pytest.param(Check("ciudad", "==", "A Coruña"), {"spelling/ciudad": Action.SKIP},
                     {"A Coruña", "A CORUÑA", "a coruna"}, id="left-as-they-are"),
    ],
)  # fmt: skip
def test_variants_a_column_rule_tells_apart_are_found(check, decisions, expected):
    """The spellings a column rule would treat as different values are found until resolved.

    Case: a rule that blanks "a coruna" because it only lists "A Coruña", without a warning;
    or a warning when the variants cannot change what the rule finds, or are resolved.
    Affects: core/clean/steps.py (split_variants), core/clean/ops.py (Check.texts),
    core/clean/findings.py (Respelling)
    How: cleans ``customers`` (its "A Coruña" has three spellings) with each rule and decision.
    """
    run = Cleaner(dirty.customers(), "customers").run(
        decisions=decisions, domain=(check,), today=dirty.TODAY
    )
    assert set(split_variants(check, run.steps)) == expected


def test_every_column_rule_is_listed_with_what_it_found():
    """Each column rule comes with its step, or with none when no value breaks it.

    Case: a rule that no value breaks missing from the list, or a repeated rule listed twice.
    Affects: core/clean/steps.py (steps_by_check), core/clean/detectors/invalid.py (domain)
    How: on ``customers``, a rule that is broken (twice) and one that is met.
    """
    broken, met = Check("edad", "between", (0.0, 120.0)), Check("id_cliente", ">=", 0.0)
    rules = (broken, broken, met)
    run = Cleaner(dirty.customers(), "customers").run(domain=rules, today=dirty.TODAY)
    (first, step), (second, none) = steps_by_check(rules, run.steps)
    assert (first, second) == (broken, met)
    assert step is not None and step.applied
    assert none is None


def test_a_rule_on_a_column_that_is_renamed_is_checked():
    """A column rule is enforced on a column whose name is cleaned, and the name still is.

    Case: the names cleaned before the column rules, so a rule on " nombre " finds no such
    column and is skipped without a word.
    Affects: core/clean/detectors/__init__.py (STAGES), core/clean/detectors/invalid.py (domain),
    core/clean/detectors/structure.py (column_names), core/clean/engine.py
    How: on ``customers``, forbids the most frequent value of " nombre " and checks that its
    values are gone from "nombre" in the result, and that replaying the operations gives it.
    """
    df = dirty.customers()
    name = str(df[" nombre "].mode()[0])
    rules = (Check(" nombre ", "!=", name),)
    run = Cleaner(df, "customers").run(domain=rules, today=dirty.TODAY)
    ((_, step),) = steps_by_check(rules, run.steps)
    assert step is not None and step.applied
    assert " nombre " not in run.df.columns
    assert not (run.df["nombre"] == name).any()
    pd.testing.assert_frame_equal(replay(df, run.ops), run.df)


@pytest.mark.parametrize(
    ("check", "decisions"),
    [
        pytest.param(Check("acepta_publicidad", "in", ("sí", "no")), {}, id="text-on-true-false"),
        pytest.param(Check("acepta_publicidad", "in", (True, False)),
                     {"boolean/acepta_publicidad": Action.SKIP}, id="true-false-on-text"),
        pytest.param(Check("descuento", "in", (0.0, 5.0, 10.0, 15.0, 20.0)),
                     {"numbers/descuento": Action.SKIP}, id="numbers-on-text"),
    ],
)  # fmt: skip
def test_a_rule_for_another_type_never_empties_its_column(check, decisions):
    """A column rule that does not fit the type its column has when checked changes nothing,
    and is reported as not checked.

    Case: no value equals one of another type, so every value breaks the rule, all are made
    missing and the empty column is dropped. Either Types converted the column, or the rule
    was written for the converted column and the user then left it as text.
    Affects: core/clean/detectors/invalid.py (domain), core/clean/domain.py (problems)
    How: cleans ``customers`` with and without the rule and compares the column.
    """
    cleaner = Cleaner(dirty.customers(), "customers")
    plain = cleaner.run(decisions=decisions, today=dirty.TODAY)
    run = cleaner.run(domain=(check,), decisions=decisions, today=dirty.TODAY)
    ((_, step),) = steps_by_check((check,), run.steps)
    assert step is not None and not step.applied
    assert "Not checked" in step.finding.reason
    pd.testing.assert_series_equal(run.df[check.column], plain.df[check.column])


def test_rules_frame_has_the_types_the_rules_are_checked_on():
    """The frame rules are written for follows the decisions on the Types stage.

    Case: the editor reading the types of the file, or ignoring that the user left a column
    as text, so it accepts rules that are then not checked.
    Affects: core/clean/engine.py (Cleaner.rules_frame)
    How: reads the type of the yes/no column of ``customers`` by default and left as it is.
    """
    cleaner = Cleaner(dirty.customers(), "customers")
    column = "acepta_publicidad"
    assert cleaner.rules_frame(today=dirty.TODAY)[column].dtype == "boolean"
    left = cleaner.rules_frame(decisions={f"boolean/{column}": Action.SKIP}, today=dirty.TODAY)
    assert isinstance(left[column].dtype, pd.CategoricalDtype)  # still text


def test_findings_are_measured_again_after_rows_are_dropped():
    """Dropping rows for one finding updates the next ones of the same detector, which say
    which step changed them.

    Case: the second column's missing values counted, and its mean computed, with rows that
    are no longer there.
    Affects: core/clean/engine.py (_Run, _settle, affects)
    How: ``a`` is missing in the first row and ``b`` in the first two, with a big value of
    ``b`` in the row dropped for ``a`` (the last one); fills ``b`` with its mean.
    """
    df = pd.DataFrame({
        "a": [None, 1.5, 2.5, 3.5, None],
        "b": [None, None, 10.5, 20.5, 900.5],
    })  # fmt: skip
    decisions = {"missing/a": "drop_rows", "missing/b": "fill_mean"}
    run = Cleaner(df, "rows").run(decisions=decisions, today=dirty.TODAY)
    b = _step(run, "missing/b")
    assert b.finding.affected == 1
    assert _affected_by(run, "missing/b") == ["missing/a"]
    (influence,) = b.after
    assert (influence.before.affected, influence.after.affected) == (2, 1)
    assert b.affected_before == 2
    assert run.df["b"].tolist() == [15.5, 10.5, 20.5]
    assert run.rows_dropped == 2 and run.cells_changed == 1


def test_only_the_steps_that_change_a_result_affect_it():
    """A finding is affected by the steps that change its result, not by every earlier step
    on the same data.

    Case: duplicate rows affected by every step before them, the column names by any dropped
    column, or the missing values of "ciudad" by the duplicates dropped (20 before and after).
    Affects: ui/pages/clean/step_dialogs.py (influences), core/clean/engine.py (_detect_again,
    affects), core/clean/report.py (build)
    How: cleans ``customers`` and reads what affected findings that share data with earlier
    steps; only the "?" of "ciudad" changed one of them. Two steps empty dates of
    "fecha_alta": those out of range (the user's choice) and the future ones. The report
    numbers it from 1.
    """
    run = Cleaner(dirty.customers(), "customers").run(
        decisions={"date_range/fecha_alta": "set_missing"}, today=dirty.TODAY
    )
    for key in ("duplicates", "names", "useless/notas", "boolean/acepta_publicidad"):
        assert _affected_by(run, key) == [], key
    assert _affected_by(run, "missing/ciudad") == ["markers/ciudad"]
    (influence,) = _step(run, "missing/ciudad").after
    assert influence.before is None and influence.after.affected == 20
    assert _step(run, "missing/ciudad").affected_before == 0
    # Two steps changed it (0, then 20, then 30): the amount before both, not between them.
    assert len(_step(run, "missing/fecha_alta").after) == 2
    assert _step(run, "missing/fecha_alta").affected_before == 0
    assert _step(run, "duplicates").affected_before is None
    reported = report.build(run)["steps"]
    entry = next(s for s in reported if s["finding"] == "missing/ciudad")
    assert [reported[n - 1]["finding"] for n in entry["after"]] == ["markers/ciudad"]


def test_the_step_that_makes_rows_equal_is_found_among_others():
    """Of several earlier steps, duplicate rows are affected by the one that made them equal.

    Case: the search by halves (``_influences``) pointing to a neighbor of the right step, or
    skipping the half that holds it.
    Affects: ui/pages/clean/step_dialogs.py (influences), core/clean/engine.py (_Chain.state)
    How: two rows differ only in "b" ("?" in one, missing in the other); the "?" of "a" and
    "c", made missing before and after that of "b", make no rows equal.
    """
    df = pd.DataFrame({
        "id": ["p", "p", "q", "r"],
        "a": ["x", "x", "?", "y"],
        "b": ["?", None, "z", "w"],
        "c": ["m", "m", "n", "?"],
    }).astype("str")  # fmt: skip
    run = Cleaner(df, "equal").run(today=dirty.TODAY)
    applied = [s.finding.key for s in run.steps if s.applied]
    assert applied[:3] == ["markers/a", "markers/b", "markers/c"]
    assert _step(run, "duplicates").finding.affected == 1
    assert _affected_by(run, "duplicates") == ["markers/b"]


def test_a_step_that_changes_the_value_filled_affects_the_fill_only():
    """A step that changes the value used to fill affects the finding when it is filled, and
    not when it is left as it is: as many values are missing either way.

    Case: only the number of values compared, so a mean moved by an earlier step goes
    unnoticed, or the choices not taken compared too.
    Affects: core/clean/steps.py (Outcome), core/clean/engine.py (_outcome),
    ui/pages/clean/step_dialogs.py (influences)
    How: "n" has two missing values and a rule moves its 900.5 to 100; "n" is filled with its
    mean, then left as it is.
    """
    df = pd.DataFrame({"n": [1.5, 2.5, 3.5, 900.5, None, None], "id": list("abcdef")})
    cap = Check("n", "<=", 100.0)
    cleaner = Cleaner(df, "fill")
    decisions = {f"domain/n/{cap.text}": "clip", "missing/n": "fill_mean"}
    filled = cleaner.run(domain=(cap,), decisions=decisions, today=dirty.TODAY)
    assert _affected_by(filled, "missing/n") == [f"domain/n/{cap.text}"]
    (influence,) = _step(filled, "missing/n").after
    assert influence.before.affected == influence.after.affected == 2
    assert influence.before.label != influence.after.label
    assert _step(filled, "missing/n").affected_before is None  # as many, another value
    left = cleaner.run(
        domain=(cap,), decisions={**decisions, "missing/n": Action.SKIP}, today=dirty.TODAY
    )
    assert _affected_by(left, "missing/n") == []


def test_a_rule_not_checked_is_affected_by_the_step_that_changed_its_type():
    """A rule not checked points to the conversion behind it, and to nothing when its column
    was never there, even after rows were dropped.

    Case: the conversion not listed, or the run failing to look again at a missing column.
    Affects: core/clean/engine.py (_detect_again), ui/pages/clean/step_dialogs.py (influences),
    core/clean/detectors/invalid.py (domain)
    How: on ``customers``, a text rule on the yes/no column and a rule on an unknown one,
    dropping the rows with negative incomes first.
    """
    text, unknown = Check("acepta_publicidad", "!=", "maybe"), Check("altura", ">", 0.0)
    run = Cleaner(dirty.customers(), "customers").run(
        domain=(text, unknown), decisions={"negatives/ingresos": "drop_rows"}, today=dirty.TODAY
    )
    assert _affected_by(run, f"domain/acepta_publicidad/{text.text}") == [
        "boolean/acepta_publicidad"
    ]
    assert _step(run, f"domain/acepta_publicidad/{text.text}").affected_before is None
    assert _step(run, f"domain/altura/{unknown.text}").finding.unchecked
    assert _affected_by(run, f"domain/altura/{unknown.text}") == []


def test_postcodes_with_a_missing_value_still_match_their_pattern():
    """A pattern rule on whole numbers is checked after some of them are made missing.

    Case: the postcodes turned into floats by an earlier step ("15001.0"), so the rule is not
    checked, or every value breaks it.
    Affects: core/clean/ops.py (_blank), core/clean/domain.py (problems)
    How: postcodes with a negative one, made missing by default, and one of four digits.
    """
    df = pd.DataFrame({"cp": [*range(15001, 15100), 1500, -1]})
    check = Check("cp", "pattern", r"\d{5}")
    run = Cleaner(df, "cp").run(
        domain=(check,), decisions={"negatives/cp": "set_missing"}, today=dirty.TODAY
    )
    assert _step(run, "negatives/cp").applied
    ((_, step),) = steps_by_check((check,), run.steps)
    assert step is not None and step.applied and step.finding.affected == 1
    assert run.df["cp"].dtype == "Int64"


def test_not_deciding_is_not_the_same_as_leaving_it():
    """A finding left by its default is pending; left by the user, it is a decision. The
    report tells them apart.

    Case: both reported as "Nothing", so a reader cannot tell what was reviewed.
    Affects: core/clean/steps.py (Step.status), core/clean/report.py (_label)
    How: leaves the missing values of "ciudad" of ``customers`` by default, then as the user.
    """
    cleaner = Cleaner(dirty.customers(), "customers")
    for decisions, status, label in (
        ({}, Status.PENDING, "Nothing: not decided"),
        ({"missing/ciudad": Action.SKIP}, Status.LEFT, "Left as it is"),
    ):
        run = cleaner.run(decisions=decisions, today=dirty.TODAY)
        assert _step(run, "missing/ciudad").status == status
        steps = report.build(run)["steps"]
        entry = next(s for s in steps if s["finding"] == "missing/ciudad")
        assert (entry["status"], entry["action_label"]) == (status, label)
