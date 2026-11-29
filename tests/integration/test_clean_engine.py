"""The cleaning engine end to end: dirty data -> detectors -> decisions -> clean data -> report.

Integration level: real frames from ``fixtures/dirty.py`` (typed as the Load page types them)
go through ``Cleaner.run`` with the real detectors, rulesets, stores and report templates.
"""

import json

import pandas as pd
import pytest
from fixtures import dirty
from fixtures.rulesets import FILL_RULES, rule, when
from fixtures.rulesets import ruleset as ruleset_data

from litmetrics.core.clean import Check, Cleaner, replay, report
from litmetrics.core.clean.checkpoints import DiskStore
from litmetrics.core.clean.detectors import SKIP
from litmetrics.core.clean.engine import BY_LIMIT, BY_RULE, BY_USER, steps_by_rule
from litmetrics.core.clean.ruleset import ruleset_of

# The fill rules (``fixtures/rulesets.py``) as a parsed ruleset.
FILL = ruleset_of(ruleset_data(rules=list(FILL_RULES)))


def _step(run, key):
    return next(s for s in run.steps if s.finding.key == key)


@pytest.mark.parametrize("name", list(dirty.DATASETS), ids=list(dirty.DATASETS))
def test_standard_ruleset_leaves_no_planted_mess(name):
    """On three unrelated datasets, the standard ruleset removes what is certainly wrong.

    Case: a detector that only works on the dataset it was written for (a rule that knows a
    column), or an operation that breaks on another mix of dtypes.
    Affects: core/clean/detectors.py, ops.py, engine.py, rulesets/standard.json
    How: cleans each dirty dataset with the defaults and checks there are no duplicate rows,
    no text with spaces at the ends and no 999 / -999 left.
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
        elif pd.api.types.is_float_dtype(series):
            assert not series.isin([999, -999]).any(), column
    assert df.shape == dirty.DATASETS[name]().shape  # the input is not changed


def test_types_and_spellings_are_fixed():
    """Yes/no becomes boolean, "10%" a number, and one city has one spelling.

    Case: types fixed before spellings are unified ("Si" and "sí" left as two values), or
    text operations on categories turning the column into plain text.
    Affects: core/clean/detectors.py (spelling, boolean, numbers), core/clean/values.py
    How: cleans ``customers`` and checks dtypes and the distinct cities.
    """
    run = Cleaner(dirty.customers(), "customers").run(today=dirty.TODAY)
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


def test_rule_on_each_value_changes_only_the_values_that_meet_it():
    """``outliers whose value > X: make missing`` blanks only those outliers and counts them.

    Case: the condition on ``value`` ignored (every outlier blanked), tested as a column
    measure (never true), or the step and the limits counting the whole finding.
    Affects: core/clean/engine.py (resolve, Decision.only, the run loop), core/clean/ruleset.py
    (Rule.narrowed), core/clean/ops.py (Where)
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
    assert (step.decided_by, step.action) == (BY_RULE, "set_missing")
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
    assert (step.decided_by, step.action) == (BY_RULE, SKIP)
    assert step.finding.affected > 0 and "No value" in step.why


def test_user_decision_beats_rules_and_rules_beat_defaults():
    """The user's decision wins over a matching rule, which wins over the default.

    Case: a ruleset rule overriding what the user chose for one finding.
    Affects: core/clean/engine.py (resolve), core/clean/ruleset.py
    How: the fill rules decide ``missing/temperature_c``; the user then picks ``drop_rows``.
    """
    ruleset = FILL
    cleaner = Cleaner(dirty.sensors(), "sensors")
    by_rule = _step(cleaner.run(ruleset, today=dirty.TODAY), "missing/temperature_c")
    assert (by_rule.decided_by, by_rule.action) == (BY_RULE, by_rule.action)
    assert by_rule.rule.startswith("missing whose")
    run = cleaner.run(ruleset, decisions={"missing/temperature_c": "drop_rows"}, today=dirty.TODAY)
    by_user = _step(run, "missing/temperature_c")
    assert (by_user.decided_by, by_user.action) == (BY_USER, "drop_rows")
    assert run.df["temperature_c"].notna().all()


def test_limits_block_rules_but_not_the_user():
    """A rule that would drop more rows than the limit is skipped; the user is not blocked.

    Case: rules piling up drops without control (several "drop rows" for missing values).
    Affects: core/clean/engine.py (_over_limit), core/clean/ruleset.py (Limits)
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
    assert (blocked.decided_by, blocked.action) == (BY_LIMIT, SKIP)
    assert run.rows_dropped <= 0.01 * len(df)
    forced = cleaner.run(
        ruleset, decisions={"missing/temperature_c": "drop_rows"}, today=dirty.TODAY
    )
    assert _step(forced, "missing/temperature_c").applied


def test_changing_a_decision_reuses_the_steps_before_it():
    """A changed decision recomputes only what comes after it, with the same result as cold.

    Case: a stale checkpoint reused after a decision changed (wrong data), or nothing reused.
    Affects: core/clean/engine.py (_Chain, Cleaner._detect), core/clean/checkpoints.py
    How: runs, changes the outliers decision, and compares with a fresh ``Cleaner``.
    """
    df = dirty.shipments()
    cleaner = Cleaner(df, "shipments")
    cleaner.run(today=dirty.TODAY)
    decisions = {"outliers/weight_kg": "drop_rows"}
    warm = cleaner.run(decisions=decisions, today=dirty.TODAY)
    cold = Cleaner(df, "shipments").run(decisions=decisions, today=dirty.TODAY)
    assert warm.detections_reused > 0 and warm.detections_run < cold.detections_run
    assert warm.key == cold.key
    pd.testing.assert_frame_equal(warm.df, cold.df)
    assert (warm.df["weight_kg"] < 9_000).all()


def test_a_run_cut_short_resumes_from_disk(tmp_path):
    """A new process with the same checkpoint folder computes nothing again.

    Case: checkpoints written but not found again (keys not stable across processes), or a
    Parquet round trip changing dtypes (category, boolean).
    Affects: core/clean/checkpoints.py (DiskStore), core/clean/engine.py
    How: runs with a ``DiskStore``, then runs a new ``Cleaner`` on a new store in that folder.
    """
    df = dirty.customers()
    first = Cleaner(df, "customers", DiskStore(tmp_path)).run(today=dirty.TODAY)
    again = Cleaner(df, "customers", DiskStore(tmp_path)).run(today=dirty.TODAY)
    assert again.detections_run == 0
    pd.testing.assert_frame_equal(again.df, first.df)


@pytest.mark.parametrize(
    ("action", "rows", "expected"),
    [
        pytest.param("set_missing", 2_020, "missing", id="default-makes-missing"),
        pytest.param("drop_rows", 2_000, "dropped", id="drop-rows"),
        pytest.param("clip", 2_020, "at-limit", id="clip-to-the-other-column"),
        pytest.param(SKIP, 2_020, "kept", id="only-report"),
    ],
)
def test_cross_column_domain_rule(action, rows, expected):
    """A leaving date before the sign-up date is handled as the user chose for that rule.

    Case: a domain rule between two columns that compares the wrong way, or whose "clip"
    moves the value to a constant instead of to the other column.
    Affects: core/clean/ops.py (Check, SetMissingWhere, DropRowsWhere, ClipWhere),
    core/clean/detectors.py (domain)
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
    Affects: core/clean/report.py (build, to_*), core/templates/clean_report.*
    How: a run with a rule and a user decision, checked in JSON, Markdown and HTML.
    """
    ruleset = FILL
    run = Cleaner(dirty.customers(), "customers").run(
        ruleset, decisions={"missing/ciudad": "fill_mode"}, today=dirty.TODAY
    )
    data = json.loads(report.to_json(run))
    by = {s["finding"]: (s["decided_by"], s["rule"]) for s in data["steps"]}
    assert by["missing/ciudad"] == (BY_USER, "")
    assert by["missing/ingresos"][0] == BY_RULE
    notas = next(c for c in data["columns"] if c["name"] == "notas")
    assert notas["before"]["missing"] == 2_020 and notas["after"] is None
    markdown, html = report.to_markdown(run), report.to_html(run)
    assert "`missing whose" in markdown
    assert "<strong>Extra spaces in &#39;nombre&#39;</strong>" in html  # escaped
    assert "Examples" not in markdown and "-&gt;" not in html


def test_every_rule_is_listed_with_the_steps_it_decided():
    """Each rule of the ruleset comes with the findings it decided, including none.

    Case: a rule that matched nothing missing from the list (the user cannot see it exists),
    a step blocked by a limit not counted for its rule, or a repeated rule given the steps of
    the first.
    Affects: core/clean/engine.py (steps_by_rule)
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
    assert any(s.decided_by == BY_LIMIT for s in decided)
    assert again == () and none == ()
