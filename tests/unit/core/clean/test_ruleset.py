"""Unit tests of ``core/clean/ruleset/``: reading, validating, matching, writing and saving
rulesets (JSON files with general rules, column rules and limits). Unit level."""

import json
from dataclasses import replace

import pytest
from fixtures.rulesets import rule, ruleset, when

from litmetrics.core.clean.detectors import Choice, Finding
from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import (
    Ruleset,
    RulesetError,
    Totals,
    built_in_ruleset,
    built_in_rulesets,
    condition_value,
    delete_ruleset,
    file_stem,
    parse_ruleset,
    ruleset_json,
    ruleset_of,
    save_ruleset,
    user_rulesets,
)
from litmetrics.core.clean.stats import ColumnStats


@pytest.mark.parametrize(
    ("data", "message"),
    [
        pytest.param(ruleset(rules=[rule(action="clip")]), "has no action 'clip'",
                     id="unknown-action"),
        pytest.param(ruleset(rules=[rule(subject="spelling", action="apply")]),
                     "unknown subject", id="not-a-subject"),
        pytest.param(ruleset(rules=[rule(scope="numbers")]), "unknown scope", id="bad-scope"),
        pytest.param(ruleset(rules=[rule(subject="duplicates", action="drop_rows",
                                        scope="number")]),
                     "use scope all", id="duplicates-in-one-kind"),
        pytest.param(ruleset(rules=[rule(id="a")]), "unknown keys id", id="old-id-key"),
        pytest.param(ruleset(rules=[rule(when=when("column_share", "about", 5))]),
                     "column_share takes", id="bad-operator"),
        pytest.param(ruleset(rules=[rule(when=when("column_share", "<", "5 %"))]),
                     "needs a number", id="text-as-number"),
        pytest.param(ruleset(rules=[rule(when=when("column_share", "between", [1]))]),
                     "two numbers", id="between-one-number"),
        pytest.param(ruleset(rules=[rule(when=when("mean_representative", "==", 1))]),
                     "true or false", id="flag-compared-with-a-number"),
        pytest.param(ruleset(rules=[rule(when=when("size", "<", 3))]), "unknown measure",
                     id="unknown-measure"),
        pytest.param(ruleset(rules=[rule(when=when("value", ">", 3))]), "has no value to test",
                     id="value-of-missing"),
        pytest.param(ruleset(rules=[rule(subject="outliers", action="clip",
                                        when=when("value", ">", "big"))]),
                     "needs numbers", id="outlier-compared-with-text"),
        pytest.param(ruleset(rules=[rule(subject="infrequent", action="group",
                                        when=when("value", ">", "b"))]),
                     "infrequent values are text", id="infrequent-ordered"),
        pytest.param(ruleset(rules=[rule(subject="infrequent", action="group",
                                        when=when("value", "pattern", "[a-"))]),
                     "not a valid pattern", id="bad-pattern"),
        pytest.param(ruleset(limits={"max_rows_dropped": 5}), "share from 0 to 1",
                     id="bad-limit"),
        pytest.param(ruleset(column_rules=[{"column": "edad", "op": "between", "value": [1]}]),
                     "Column rule 1 \\(edad\\): 'between' needs two values", id="bad-column-rule"),
        pytest.param(ruleset(column_rules=[{"op": ">", "value": 1}]), "missing column",
                     id="column-rule-without-column"),
        pytest.param(ruleset(extra=1), "Unknown keys: extra", id="unknown-key"),
    ],
)  # fmt: skip
def test_invalid_ruleset_is_refused_with_the_reason(data, message):
    """A ruleset that cannot work is refused when read, saying why.

    Case: a typo in an action or measure silently making a rule never match, a condition on
    ``value`` that would raise inside the engine (text compared with numbers, an ordered
    comparison of categories, a broken pattern), or a column rule that would raise.
    Affects: core/clean/ruleset/reading.py (ruleset_of, _rule, _condition), core/clean/domain.py
    (check_of)
    How: reads each broken ruleset and looks for the reason in the error.
    """
    with pytest.raises(RulesetError, match=message):
        ruleset_of(data)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("{", "not valid JSON", id="not-json"),
        pytest.param("[]", "not a litmetrics ruleset", id="a-list"),
        pytest.param('{"rules": []}', "not a litmetrics ruleset", id="no-format"),
        pytest.param(json.dumps(ruleset(format="chart")), "not a litmetrics ruleset",
                     id="another-format"),
        pytest.param(json.dumps(ruleset(version=99)), "newer litmetrics", id="newer-version"),
        pytest.param(json.dumps(ruleset(version="1")), "whole number", id="version-as-text"),
    ],
)  # fmt: skip
def test_a_file_that_is_not_a_ruleset_is_refused(text, message):
    """A JSON file of something else, or of a newer version, is refused with a clear message.

    Case: a chart configuration (also JSON) read as an empty ruleset, or a ruleset of a later
    format read as if it were this one.
    Affects: core/clean/ruleset/reading.py (parse_ruleset, _current_version)
    How: parses each file and looks for the reason in the error.
    """
    with pytest.raises(RulesetError, match=message):
        parse_ruleset(text)


def test_every_problem_is_reported_at_once_with_its_row():
    """All the problems of a ruleset, general and column rules, come in one error by row.

    Case: fixing a ruleset one error at a time, or not knowing which row of the editor is wrong.
    Affects: core/clean/ruleset/reading.py (ruleset_of)
    How: a ruleset with two broken general rules and a broken column rule; all three appear.
    """
    data = ruleset(
        rules=[rule(action="x"), rule(subject="y")],
        column_rules=[{"column": "edad", "op": "about", "value": 1}],
    )
    with pytest.raises(RulesetError) as error:
        ruleset_of(data)
    message = str(error.value)
    assert "Rule 1:" in message and "Rule 2:" in message
    assert "Column rule 1 (edad)" in message


def _stats(kind: str, missing: int, name: str = "score") -> ColumnStats:
    return ColumnStats(name, kind, 100, missing, 10, 0.1)


def _missing(column: str = "score", affected: int = 5) -> Finding:
    choices = (Choice("fill_mean", "m", None), Choice("fill_median", "m", None))
    return Finding("missing", column, "t", "r", affected, "cells", choices=choices)


def test_rule_matches_subject_scope_and_condition():
    """A rule decides a finding only when subject, scope, action and condition fit.

    Case: a condition on a measure that does not apply (None) counted as true, or a rule
    picking an action the finding does not offer.
    Affects: core/clean/ruleset/model.py (Rule.matches, Condition.holds), core/clean/stats.py
    How: one rule against findings that miss one requirement each.
    """
    parsed = ruleset_of(
        ruleset(rules=[rule(scope="number", when=when("column_share", "between", [0.01, 0.1]))])
    )
    assert parsed.decide(_missing(), _stats("number", 5)) is not None
    assert parsed.decide(_missing(affected=50), _stats("number", 50)) is None  # share 0.5
    assert parsed.decide(_missing(), _stats("text", 5)) is None  # out of scope
    bare = Finding("missing", "score", "t", "r", 5, "cells")  # fill_mean not offered
    assert parsed.decide(bare, _stats("number", 5)) is None
    skew = ruleset_of(ruleset(rules=[rule(when=when("skew", "<", 1))]))
    assert skew.decide(_missing(), _stats("text", 5)) is None  # no skew: never true


def test_first_matching_rule_decides():
    """Rules are tried in their order: the first one that matches decides.

    Case: a later, broader rule overriding an earlier, narrower one, or the order lost when
    the ruleset is written and read again.
    Affects: core/clean/ruleset/model.py (Ruleset.decide), core/clean/ruleset/reading.py
    (ruleset_of), core/clean/ruleset/writing.py (ruleset_json)
    How: two rules that both match one finding, in both orders, also after a round trip.
    """
    narrow = rule(when=when("column_share", "<", 0.1), action="fill_median")
    broad = rule(action="fill_mean")
    first = ruleset_of(ruleset(rules=[narrow, broad]))
    swapped = ruleset_of(ruleset(rules=[broad, narrow]))
    assert first.decide(_missing(), _stats("number", 5)).action == "fill_median"
    assert swapped.decide(_missing(), _stats("number", 5)).action == "fill_mean"
    assert parse_ruleset(ruleset_json(first)) == first


def test_a_rule_turned_off_gives_way_to_the_next_but_not_to_its_copy():
    """A rule turned off decides nothing, nor do its copies; ``if_on`` gives those turned off
    that would decide, not the ones after a rule in use.

    Case: a rule written twice still deciding through its copy, so turning it off does
    nothing, or a rule said to affect a finding that an earlier rule in use decides.
    Affects: core/clean/ruleset/model.py (Ruleset.decide, Ruleset.if_on)
    How: three rules that match one finding, the first one also repeated after it
    and before the last;
    turns off the first, then the first and the last.
    """
    median, mean, leave = (rule(action=a) for a in ("fill_median", "fill_mean", "skip"))
    full = ruleset_of(ruleset(rules=[median, median, mean, median, leave]))
    first, middle, last = full.rules[0], full.rules[2], full.rules[4]
    found, stats = _missing(), _stats("number", 5)
    assert full.if_on(found, stats) == ()
    for off in ({first.text}, {first.text, last.text}):
        used = replace(full, rules_off=frozenset(off))
        assert used.decide(found, stats) == middle
        assert used.if_on(found, stats) == (first,)
    every = replace(full, rules_off=frozenset(r.text for r in full.rules))
    assert every.decide(found, stats) is None


@pytest.mark.parametrize(
    ("unit", "affected", "share"),
    [
        pytest.param("cells", 50, 0.05, id="cells-of-all-cells"),
        pytest.param("rows", 50, 0.5, id="rows-of-all-rows"),
    ],
)
def test_total_share_divides_by_the_whole_dataset(unit, affected, share):
    """``total_share`` is the share of the whole dataset: cells of all cells, rows of rows.

    Case: duplicate rows divided by cells (a tiny share that never matches), or ``total_share``
    equal to ``column_share``.
    Affects: core/clean/ruleset/model.py (Condition.holds, _measure, Totals)
    How: a finding of 50 cells or rows on 100 rows x 10 columns, tested just above and below.
    """
    finding = Finding("duplicates", None, "t", "r", affected, unit,
                      choices=(Choice("drop_rows", "d", None),))  # fmt: skip
    totals = Totals(rows=100, cells=1_000)

    def under(limit: float):
        drop = rule(subject="duplicates", action="drop_rows", when=when("total_share", "<", limit))
        return ruleset_of(ruleset(rules=[drop]))

    below, above = under(share + 0.01), under(share - 0.01)
    assert below.decide(finding, None, totals) is not None
    assert above.decide(finding, None, totals) is None


def test_condition_on_value_narrows_instead_of_deciding():
    """A condition on ``value`` matches the whole finding and gives the check of each value.

    Case: a value condition tested on a column measure (never true), or the check built on
    the wrong column.
    Affects: core/clean/ruleset/model.py (Rule.narrowed, Condition.check)
    How: a rule on outliers above 1000, against an outliers finding of ``ingresos``.
    """
    parsed = ruleset_of(ruleset(rules=[rule(subject="outliers", action="drop_rows",
                                          when=when("value", ">", 1000))]))  # fmt: skip
    finding = Finding("outliers", "ingresos", "t", "r", 9, "cells",
                      choices=(Choice("drop_rows", "d", None),))  # fmt: skip
    decided = parsed.decide(finding, _stats("number", 0, "ingresos"))
    assert decided is not None
    assert decided.narrowed(finding) == Check("ingresos", ">", 1000.0)


@pytest.mark.parametrize(
    ("measure", "op", "typed", "expected"),
    [
        pytest.param("column_share", "<", " 0.05 ", 0.05, id="number"),
        pytest.param("column_share", "between", "0, 0.1", [0.0, 0.1], id="between"),
        pytest.param("value", "in", "Vigo, 1", ["Vigo", 1.0], id="list-of-values"),
        pytest.param("value", "pattern", "[0-9]{5}", "[0-9]{5}", id="pattern-as-is"),
        pytest.param("value", "==", "", None, id="empty"),
    ],
)
def test_typed_condition_value_is_read_for_its_operator(measure, op, typed, expected):
    """What the user types as the value of a condition becomes the JSON value of its operator.

    Case: "0, 0.1" kept as one text for ``between``, a pattern split at its commas, or a
    category read as a number.
    Affects: core/clean/ruleset/reading.py (condition_value)
    How: reads each typed text.
    """
    assert condition_value(measure, op, typed) == expected


def test_typed_text_where_a_number_is_needed_is_refused():
    """A share typed as text is refused with the text quoted.

    Case: "5 %" silently read as nothing, leaving a condition that never matches.
    Affects: core/clean/ruleset/reading.py (condition_value)
    How: reads "5 %" for ``column_share``.
    """
    with pytest.raises(RulesetError, match="'5 %' is not a number"):
        condition_value("column_share", "<", "5 %")


def test_written_ruleset_reads_back_the_same():
    """Any ruleset written and read again is the same ruleset.

    Case: a value that changes type on the way (a tuple becoming a list, ``true`` becoming
    1.0), dates or accented names mangled, or text with quotes breaking the file.
    Affects: core/clean/ruleset/writing.py (ruleset_json, ruleset_dict),
    core/clean/ruleset/reading.py (ruleset_of), core/clean/domain.py (to_dict, check_of)
    How: builds a ruleset with every kind of rule and value, writes it and reads it back.
    """
    original = ruleset_of(
        ruleset(
            name='Clientes "2024" — Galicia',
            description="Años y teléfonos",
            limits={"max_rows_dropped": 0.05, "max_cells_changed": 0.2},
            rules=[
                rule(scope="number", when=when("mean_representative", "==", True),
                     why='Few "gaps"'),
                rule(subject="outliers", action="clip", when=when("value", "between", [0, 10])),
                rule(subject="infrequent", action="group",
                     when=when("value", "in", ["Coruña", 1])),
                rule(subject="duplicates", action="skip"),
            ],
            column_rules=[
                {"column": "edad", "op": "between", "value": [0, 120]},
                {"column": "fecha_baja", "op": ">=", "other": "fecha_alta"},
                {"column": "alta", "op": "<", "value": "2024-12-31"},
                {"column": "ciudad", "op": "in", "value": ["A Coruña", "Ourense"]},
                {"column": "código", "op": "pattern", "value": "[0-9]{5}"},
            ],
        )
    )  # fmt: skip
    text = ruleset_json(original)
    assert parse_ruleset(text) == original
    assert "Coruña" in text  # written as is, not as \\u escapes
    assert original.column_rules[0] == Check("edad", "between", (0, 120))
    assert original.rules[2].when.value == ("Coruña", "1")  # categories are text
    assert [r.subject for r in original.rules] == ["missing", "outliers", "infrequent",
                                                   "duplicates"]  # fmt: skip


def test_built_in_rulesets_are_numbered_and_each_reads():
    """Every ruleset shipped with litmetrics is named "litmetrics-<n>" and is valid.

    Case: a built-in file renamed without its "name", or one that fails to parse, which the
    selector of the Cleaning page would offer and then fail on.
    Affects: core/clean/ruleset/saved.py (built_in_rulesets, built_in_ruleset), rulesets/
    How: lists the built-in rulesets and reads each one.
    """
    names = built_in_rulesets()
    assert names[0] == "litmetrics-1"
    assert [built_in_ruleset(name).name for name in names] == list(names)


def test_built_in_ruleset_is_valid_and_leaves_missing_values_alone():
    """The shipped ruleset reads, and none of its rules fills or drops missing values.

    Case: a broken built-in ruleset (every run fails), or one that imputes by default.
    Affects: core/clean/ruleset/saved.py (built_in_ruleset), rulesets/litmetrics-1.json
    How: reads it and looks at the findings its rules decide.
    """
    standard = built_in_ruleset()
    assert standard.name == "litmetrics-1"
    assert all(rule.subject != "missing" for rule in standard.rules)
    assert standard.limits.max_rows_dropped < 1
    assert not standard.column_rules


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Mi receta", "mi-receta"),
        ("Clientes 2024 (Galicia)", "clientes-2024-galicia"),
        ("  Año__nuevo!  ", "ano-nuevo"),
    ],
    ids=["spaces", "digits-and-brackets", "accents-and-symbols"],
)
def test_file_name_comes_from_the_ruleset_name(name, expected):
    """A ruleset's file is named after it, in plain lowercase letters and digits.

    Case: a name with spaces, accents or a slash giving a file the system refuses, or two
    spellings of one name saved as two files.
    Affects: core/clean/ruleset/saved.py (file_stem)
    How: derives the stem of each name.
    """
    assert file_stem(name) == expected


@pytest.mark.parametrize(
    "name",
    ["litmetrics-1", "LitMetrics 1", "litmetrics-7", "No ruleset", " !! "],
    ids=["built-in", "built-in-caps", "built-in-to-come", "no-ruleset", "empty"],
)
def test_file_name_refuses_reserved_and_empty_names(name):
    """No user ruleset can take a built-in ruleset's name, nor a name with no letters.

    Case: a user file ``litmetrics-1.json`` hiding a ruleset shipped with litmetrics (or one
    shipped later), a "No ruleset" file passing for the empty one, or a ruleset saved as
    ``.json``.
    Affects: core/clean/ruleset/saved.py (file_stem)
    How: asks the stem of each name and expects a ``RulesetError``.
    """
    with pytest.raises(RulesetError):
        file_stem(name)


def test_deleting_removes_only_that_saved_file(tmp_path):
    """Deleting a saved ruleset removes its file and leaves the others; deleting it twice, as
    two tabs may, is not an error.

    Case: the wrong file deleted, or a second deletion (the file already gone) shown as a
    failure.
    Affects: core/clean/ruleset/saved.py (delete_ruleset, user_rulesets)
    How: saves two rulesets, deletes one twice and lists the folder.
    """
    for name in ("Clientes", "Sensores"):
        save_ruleset(Ruleset(name), tmp_path)
    delete_ruleset(tmp_path, "clientes")
    delete_ruleset(tmp_path, "clientes")
    assert list(user_rulesets(tmp_path)) == ["sensores"]


@pytest.mark.parametrize(
    "stem",
    ["../sensores", "", ".hidden", "litmetrics-1", "no-ruleset"],
    ids=["path", "empty", "hidden", "built-in", "no-ruleset"],
)
def test_deleting_refuses_paths_and_built_in_names(tmp_path, stem):
    """Only a saved ruleset of the folder can be deleted: never a path out of it, nor a
    built-in name.

    Case: a stem with "/" or ".." deleting a file outside the rulesets folder.
    Affects: core/clean/ruleset/saved.py (delete_ruleset)
    How: puts a file one level up and asks to delete it, and the built-in names, expecting a
    ``RulesetError`` and the file still there.
    """
    folder = tmp_path / "rulesets"
    folder.mkdir()
    outside = tmp_path / "sensores.json"
    outside.write_text("{}", "utf-8")
    with pytest.raises(RulesetError):
        delete_ruleset(folder, stem)
    assert outside.exists()


def test_saving_does_not_overwrite_without_permission_nor_leave_temporary_files(tmp_path):
    """Saving writes ``<name>.json``, refuses to replace it unless told to, and leaves only it.

    Case: a ruleset silently replaced by another of the same name, or temporary files piling
    up in the rulesets folder.
    Affects: core/clean/ruleset/saved.py (save_ruleset, ruleset_path)
    How: saves into a new folder, saves another ruleset of the same name with and without
    ``overwrite``, and lists the folder.
    """
    folder = tmp_path / "rulesets"
    first = ruleset_of(ruleset(name="Mi receta", rules=[rule()]))
    path = save_ruleset(first, folder)
    assert path == folder / "mi-receta.json"
    second = ruleset_of(ruleset(name="Mi receta"))
    with pytest.raises(FileExistsError):
        save_ruleset(second, folder)
    assert parse_ruleset(path.read_text("utf-8")) == first
    save_ruleset(second, folder, overwrite=True)
    assert parse_ruleset(path.read_text("utf-8")) == second
    assert [p.name for p in folder.iterdir()] == ["mi-receta.json"]
