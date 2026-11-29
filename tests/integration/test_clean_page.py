"""Integration tests of the Cleaning page through AppTest: the page with its real state
(``ui/state.py``), its cached cleaner (``ui/cache.py``) and the engine (``core/clean/``), on
``dirty.customers``.

Elements of an earlier run are stale after ``.run()``, so they are looked up again each time.
AppTest reruns the whole script after a click, also inside a dialog (the browser reruns only
the dialog), so a dialog closes after one click: tests open it, set its fields and click once.
Rulesets are saved in the test's own folder (``rulesets_dir`` in conftest.py).
"""

import json
import re

from fixtures.app_scripts import TIMEOUT, captions, errors, run_clean
from fixtures.rulesets import rule, ruleset
from streamlit.testing.v1 import AppTest

from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import parse_ruleset

# Selector of the action of the negative incomes: its key holds the current action.
NEGATIVES = "w_clean_action_negatives/ingresos_{}"


def _start() -> AppTest:
    at = AppTest.from_function(run_clean, default_timeout=TIMEOUT).run()
    assert not at.exception, errors(at)
    return at


def _headers(at: AppTest) -> str:
    """The headers of the step expanders: title and tags."""
    return " ".join(e.label for e in at.expander)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_picking_an_action_becomes_your_decision():
    """An action picked in Steps is applied, marked as yours, and can be undone.

    Case: the selector keeps showing the old action, or the decision is lost on the rerun
    because the selector's key changed with the action.
    Affects: ui/pages/clean/page.py (_step, _decide), ui/state.py (clean decisions),
    core/clean/engine.py (resolve)
    How: changes the action of the negative incomes from "make missing" to "drop rows", then
    goes back.
    """
    at = _start()
    rows = at.metric[0].value
    at.selectbox(key=NEGATIVES.format("set_missing")).set_value("drop_rows").run()
    assert at.session_state["clean_decisions"] == {"negatives/ingresos": "drop_rows"}
    assert at.selectbox(key=NEGATIVES.format("drop_rows")).value == "drop_rows"
    assert at.metric[0].value != rows
    assert "violet-badge[You]" in _headers(at)
    _button(at, "Reset").click().run()
    assert at.session_state["clean_decisions"] == {}
    assert at.metric[0].value == rows


def test_domain_rules_show_as_their_own_stage():
    """A domain rule of the dataset appears under "Column rules" and is applied by default.

    Case: domain rules kept in state but not passed to the engine, or a rule between two
    date columns failing in the page.
    Affects: ui/pages/clean/page.py (_run), core/clean/detectors.py (domain)
    How: sets one rule in the session (as "Apply rules" does) and looks for its finding.
    """
    at = _start()
    at.session_state["clean_domain"] = (Check("fecha_baja", ">=", other="fecha_alta"),)
    at.run()
    assert not at.exception, errors(at)
    assert any(h.value == "Column rules" for h in at.subheader)
    # Names are escaped for Markdown ("fecha\\_baja"), so only the plain part is compared.
    assert "break 'fecha" in _headers(at)


def test_using_the_clean_dataset_makes_it_active():
    """ "Use the clean dataset" makes the result the active dataset, the original kept.

    Case: the clean frame not typed again (no schema), or an id that is not the run's key.
    Affects: ui/pages/clean/page.py (_use_clean), ui/cache.py (keep_dataset), ui/state.py
    How: clicks the button and checks the active dataset and what the page shows after it.
    """
    at = _start()
    _button(at, "Use the clean dataset").click().run()
    assert not at.exception, errors(at)
    assert at.session_state["dataset_id"] != "customers"
    assert at.session_state["dataset"].name == "customers.csv (clean)"
    assert at.session_state["schema"] is not None
    # Cleaned again: nothing the standard ruleset applies by default is left.
    assert "Not applied" in _headers(at) or "Nothing to clean" in " ".join(
        s.value for s in at.success
    )
    assert "Duplicate" not in captions(at)


def test_exporting_the_clean_dataset_keeps_the_original_active():
    """ "Export clean dataset" offers the clean data as a file, without switching datasets.

    Case: the dialog failing on a dataset that is not the active one (it used to read the
    active dataset from the session), or exporting switching the active dataset.
    Affects: ui/pages/clean/page.py (_actions, _clean_dataset), ui/sidebar.py (export_dialog)
    How: clicks the button and checks the dialog's download and the active dataset. The file
    name and bytes are not checked: AppTest defers them to the click in the browser.
    """
    at = _start()
    _button(at, "Export clean dataset").click().run()
    assert not at.exception, errors(at)
    assert any(d.proto.label == "Download" for d in at.get("download_button"))
    assert at.session_state["dataset_id"] == "customers"


# The Report tab, opened through its key.
REPORT_TAB = ":material/description: Report"


def test_using_the_clean_dataset_saves_its_report_and_it_can_be_deleted():
    """Using a result saves its report in the history, which lists it and deletes it.

    Case: the report lost when the clean dataset becomes the active one (the run is gone),
    or a delete button that removes nothing.
    Affects: ui/pages/clean/page.py (_use_clean, _history, _saved), ui/cache.py (report history),
    core/clean/history.py, core/clean/report.py (render_*)
    How: uses the clean dataset, opens the Report tab, checks the saved report and its
    downloads, then deletes it.
    """
    at = _start()
    _button(at, "Use the clean dataset").click().run()
    assert not at.exception, errors(at)
    at.session_state["w_clean_tab"] = REPORT_TAB
    at.run()
    assert not at.exception, errors(at)
    assert any(h.value == "Saved reports (1 of 5)" for h in at.subheader)
    assert "customers.csv" in _markdown_text(at) and "used" in _markdown_text(at)
    saved = [d for d in at.get("download_button") if "saved_" in d.proto.id]
    assert len(saved) == 3  # Markdown, HTML and JSON
    delete = next(b for b in at.button if b.key and b.key.startswith("clean_saved_delete_"))
    delete.click().run()
    assert not at.exception, errors(at)
    assert any(h.value == "Saved reports (0 of 5)" for h in at.subheader)


def _markdown_text(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def _click(at: AppTest, key: str) -> AppTest:
    """Click the button with ``key`` and rerun."""
    return next(b for b in at.button if b.key == key).click().run()


def _edited(at: AppTest) -> bool:
    """Whether the panel shows the "Edited" badge (``st.badge`` is a Markdown element)."""
    return any("-badge[" in m.value and "Edited" in m.value for m in at.markdown)


def _rule_ids(at: AppTest) -> list[str]:
    """The ids of the rule cards of the open general rules editor, as their widget ids."""
    return [m[1] for b in at.selectbox if (m := re.fullmatch(r"clean_rule_(\d+)_subject", b.key))]


def _draft(at: AppTest):
    return at.session_state["clean_draft"]


def test_edited_general_rules_are_used_and_marked_until_saved():
    """Rules changed in the editor decide at once; the ruleset shows it was edited.

    Case: the editor writing to the chosen ruleset instead of a copy, a changed value not
    reaching the run, or an invalid edit applied anyway.
    Affects: ui/pages/clean/rules_editor.py (open_editor, _apply, _validate, _rule_data),
    ui/pages/clean/ruleset_panel.py (prepare, _edited), core/clean/ruleset.py (ruleset_of,
    condition_value)
    How: opens the editor on the standard ruleset, types a share that is not a number and
    applies (refused), then lowers the share of its negatives rule to 0 so it decides the
    negative incomes, and applies.
    """
    at = _start()
    at = _click(at, "clean_rules_edit")
    (uid,) = _rule_ids(at)
    at.text_input(key=f"clean_rule_{uid}_value").set_value("two %")
    at = _click(at, "clean_rules_apply")
    assert not at.exception, errors(at)
    assert _draft(at).rules[0].when.value == 0.02  # unchanged
    at = _click(at, "clean_rules_edit")
    (uid,) = _rule_ids(at)
    at.text_input(key=f"clean_rule_{uid}_value").set_value("0")
    at = _click(at, "clean_rules_apply")
    assert not at.exception, errors(at)
    assert _draft(at).rules[0].when.value == 0
    assert _edited(at)
    negatives = next(e for e in at.expander if "Negative values" in e.label)
    assert "Not applied" in negatives.label and "Rule" in negatives.label
    assert any("negatives whose column" in m.value for m in negatives.markdown)


def test_a_rule_on_each_value_is_built_from_the_editor():
    """A rule switched to a condition on ``value`` is applied as written, and decides.

    Case: the measure list missing ``value`` for negatives, the typed value kept as text,
    or the new scope not reaching the ruleset.
    Affects: ui/pages/clean/rules_editor.py (_measures, _rule_data), core/clean/ruleset.py
    (condition_value, ruleset_of), core/clean/engine.py (rules on each value)
    How: turns the standard ruleset's rule into "negatives whose value < -0.5: drop_rows in
    number columns", applies, and checks the negative incomes are dropped by the rule.
    """
    at = _start()
    at = _click(at, "clean_rules_edit")
    (uid,) = _rule_ids(at)
    at.selectbox(key=f"clean_rule_{uid}_measure").set_value("value")
    at.selectbox(key=f"clean_rule_{uid}_op").set_value("<")
    at.text_input(key=f"clean_rule_{uid}_value").set_value("-0.5")
    at.selectbox(key=f"clean_rule_{uid}_action").set_value("drop_rows")
    at.selectbox(key=f"clean_rule_{uid}_scope").set_value("number")
    at = _click(at, "clean_rules_apply")
    assert not at.exception, errors(at)
    (rule,) = _draft(at).rules
    assert rule.text == "negatives whose value < -0.5: drop_rows in number columns"
    negatives = next(e for e in at.expander if "Negative values" in e.label)
    assert "Applied" in negatives.label and "Rule" in negatives.label


def test_general_rules_are_listed_in_the_steps_even_without_a_match():
    """Every general rule has its own entry in Steps, with what it decided or "No match".

    Case: a rule that decides nothing being invisible in the feed (the user cannot tell it
    is there), or a rule that decides not linked to its findings.
    Affects: ui/pages/clean/page.py (_steps, _rule, _step), core/clean/engine.py
    (steps_by_rule)
    How: the standard ruleset's negatives rule matches nothing on ``customers``; after
    lowering its share to 0 it decides the negative incomes, whose tag names it.
    """
    at = _start()
    entry = next(e for e in at.expander if "Rule 1" in e.label and "negatives" in e.label)
    assert "No match" in entry.label
    at = _click(at, "clean_rules_edit")
    (uid,) = _rule_ids(at)
    at.text_input(key=f"clean_rule_{uid}_value").set_value("0")
    at = _click(at, "clean_rules_apply")
    assert not at.exception, errors(at)
    entry = next(e for e in at.expander if "Rule 1" in e.label and "negatives" in e.label)
    assert "Not applied" in entry.label
    assert any("Negative values in" in m.value for m in entry.markdown)
    finding = next(e for e in at.expander if "Negative values in" in e.label)
    assert "Rule 1" in finding.label


def test_general_rule_card_shows_shares_as_percentages_and_its_scope():
    """Each general rule is a card: finding, condition with shares as percentages, action and
    the columns it applies to.

    Case: a share shown as the stored fraction (``0.02``), which reads as 0.02 %, or the scope
    of the rule missing from the card.
    Affects: ui/pages/clean/ruleset_panel.py (_rules, _rule_line, _condition)
    How: draws the page with the standard ruleset (``negatives`` when ``column_share > 0.02``)
    and reads the Markdown and caption of its card.
    """
    at = _start()
    assert not at.exception, errors(at)
    line = next(m.value for m in at.markdown if "gray-badge[negatives]" in m.value)
    assert "`column_share > 2%`" in line and "**skip**" in line
    assert "all columns" in captions(at)
    assert not _edited(at)


def test_a_column_rule_added_marks_the_ruleset_as_edited():
    """Adding a column rule shows the "Edited" badge, as a change of the general rules does.

    Case: the badge comparing only the general rules and limits, so a column rule the user
    added (which "Save as" would write) looks already saved.
    Affects: ui/pages/clean/ruleset_panel.py (_edited, draw)
    How: draws the page with the standard ruleset, then puts one column rule in use and reruns.
    """
    at = _start()
    assert not _edited(at)
    at.session_state["clean_domain"] = (Check("edad", "between", (0.0, 120.0)),)
    at.run(timeout=TIMEOUT)
    assert not at.exception, errors(at)
    assert _edited(at)


def test_saved_ruleset_is_chosen_and_reads_back_with_its_column_rules(rulesets_dir):
    """ "Save as" writes one JSON file with the rules in use and chooses it.

    Case: the file missing the column rules, a name with spaces giving a bad file name, or
    the page going back to the standard ruleset after saving.
    Affects: ui/pages/clean/ruleset_panel.py (_save_dialog, _save), core/clean/ruleset.py
    (save_ruleset, file_stem)
    How: sets a column rule, saves as "Mi receta" and reads the file in the test folder.
    """
    at = _start()
    at.session_state["clean_domain"] = (Check("edad", "between", (0.0, 120.0)),)
    at = _click(at, "clean_ruleset_save")
    at.text_input(key="clean_save_name").set_value("Mi receta")
    at = _click(at, "clean_save_confirm")
    assert not at.exception, errors(at)
    path = rulesets_dir / "mi-receta.json"
    saved = parse_ruleset(path.read_text("utf-8"))
    assert saved.name == "Mi receta"
    assert saved.column_rules == (Check("edad", "between", (0.0, 120.0)),)
    assert saved.rules == _draft(at).rules
    assert at.selectbox(key="clean_ruleset").value == "file:mi-receta"
    assert not _edited(at)


def test_loaded_ruleset_applies_only_the_column_rules_this_dataset_can_check():
    """A ruleset made on another dataset loads: its general rules apply, and of its column
    rules only those this dataset can check, the others listed with their reason.

    Case: one column rule naming a missing column making the whole ruleset fail, or rules
    left out without telling the user.
    Affects: ui/pages/clean/ruleset_panel.py (_uploaded, prepare, _take),
    ui/pages/clean/column_rules.py (draw), core/clean/domain.py (applicable)
    How: uploads a ruleset with one general rule and two column rules, one on a column
    ``customers`` lacks.
    """
    data = ruleset(
        name="other",
        rules=[rule(action="fill_median")],
        column_rules=[
            {"column": "edad", "op": "between", "value": [0, 120]},
            {"column": "altura", "op": ">", "value": 0},
        ],
    )
    at = _start()
    at.file_uploader[0].upload("other.json", json.dumps(data).encode(), "application/json").run()
    assert not at.exception, errors(at)
    assert at.selectbox(key="clean_ruleset").value == "session:other"
    assert [r.action for r in _draft(at).rules] == ["fill_median"]
    assert at.session_state["clean_domain"] == (Check("edad", "between", (0, 120)),)
    left_out = next(e for e in at.expander if "left out" in e.label)
    assert "altura" in " ".join(m.value for m in left_out.markdown)


def test_a_file_that_is_not_a_ruleset_is_refused_and_the_rules_stay():
    """Uploading another JSON (a chart configuration) says why and changes nothing.

    Case: any JSON taken as an empty ruleset, silently removing every rule.
    Affects: ui/pages/clean/ruleset_panel.py (_uploaded), core/clean/ruleset.py (parse_ruleset)
    How: uploads ``{"kind": "bar"}`` and checks the message and the rules in use.
    """
    at = _start()
    at.file_uploader[0].upload("chart.json", b'{"kind": "bar"}', "application/json").run()
    assert not at.exception, errors(at)
    assert any("not a litmetrics ruleset" in e.value for e in at.error)
    assert _draft(at).name == "standard"


def test_column_rule_compared_with_another_column_is_applied_from_the_editor():
    """A rule switched from a value to another column is applied as a comparison of the two.

    Case: the operator staying ``between`` (which cannot compare two columns) after switching
    to *column*, the typed value being kept instead of the column picked, or the rows of the
    editor not seeded from the rules in use.
    Affects: ui/pages/clean/column_rules.py (open_editor, _target_changed, _validate, _apply),
    core/clean/domain.py (check_from_text)
    How: starts with ``fecha_baja between`` two dates, opens the editor, switches the row to
    *column*, picks ``fecha_alta`` and applies.
    """
    at = _start()
    at.session_state["clean_domain"] = (
        Check("fecha_baja", "between", ("2000-01-01", "2030-12-31")),
    )
    at = _click(at, "clean_column_rules_edit")
    assert not at.exception, errors(at)
    target = next(s for s in at.selectbox if s.key.endswith("_target"))
    assert target.value == "value"
    rid = re.fullmatch(r"w_clean_check_(\d+)_target", target.key)[1]
    target.set_value("column")
    at.session_state[f"w_clean_check_{rid}_other"] = "fecha_alta"
    at = _click(at, "clean_domain_apply")
    assert not at.exception, errors(at)
    assert at.session_state["clean_domain"] == (Check("fecha_baja", ">=", other="fecha_alta"),)
