"""Integration tests of the Cleaning page through AppTest: the page with its real state
(``ui/state/``), its cached cleaner (``ui/cache.py``) and the engine (``core/clean/``), on
``dirty.customers``.

Elements of an earlier run are stale after ``.run()``, so they are looked up again each time.
AppTest reruns the whole script after a click, also inside a dialog (the browser reruns only
the dialog), so a dialog closes after one click: tests open it, set its fields and click once.
Rulesets are saved in the test's own folder (``rulesets_dir`` in conftest.py).
"""

import json
import re

from fixtures.app_scripts import TIMEOUT, captions, errors, run_clean
from fixtures.rulesets import rule, ruleset, when
from streamlit.testing.v1 import AppTest

from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import empty_ruleset, parse_ruleset, ruleset_json

# Selector of the action of the negative incomes: its key holds the current action.
NEGATIVES = "w_clean_action_negatives/ingresos_{}"


def _start() -> AppTest:
    at = AppTest.from_function(run_clean, default_timeout=TIMEOUT).run()
    assert not at.exception, errors(at)
    return at


def _start_built_in() -> AppTest:
    """The page with the built-in "litmetrics-1" chosen: one general rule (negatives) and
    limits, where the page starts with no ruleset."""
    at = _start()
    return _choose(at, "builtin:litmetrics-1")


def _headers(at: AppTest) -> str:
    """The headers of the step expanders: title and tags."""
    return " ".join(e.label for e in at.expander)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _variant_warnings(at: AppTest) -> list[str]:
    """The warnings about spelling variants that affect column rules."""
    return [w.value for w in at.warning if "Spelling variants" in w.value]


def test_picking_an_action_becomes_your_decision():
    """An action picked in Steps is applied, marked as yours, and can be undone.

    Case: the selector keeps showing the old action, or the decision is lost on the rerun
    because the selector's key changed with the action.
    Affects: ui/pages/clean/step_card.py (step_card, _decide), ui/state/ (clean decisions),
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
    Affects: ui/pages/clean/page.py (clean_page), core/clean/detectors/invalid.py (domain)
    How: sets one rule in the session (as "Apply rules" does) and looks for its finding.
    """
    at = _start()
    at.session_state["clean_domain"] = (Check("fecha_baja", ">=", other="fecha_alta"),)
    at.run()
    assert not at.exception, errors(at)
    assert any(h.value == "Column rules" for h in at.subheader)
    # Names are escaped for Markdown ("fecha\\_baja"), so only the plain part is compared.
    assert "must be at least" in _headers(at)


def test_using_the_clean_dataset_makes_it_active():
    """ "Use the clean dataset" makes the result the active dataset, the original kept.

    Case: the clean frame not typed again (no schema), or an id that is not the run's key.
    Affects: ui/pages/clean/page.py (_use_clean), ui/cache.py (keep_dataset), ui/state/
    How: clicks the button and checks the active dataset and what the page shows after it.
    """
    at = _start()
    _button(at, "Use the clean dataset").click().run()
    assert not at.exception, errors(at)
    assert at.session_state["dataset_id"] != "customers"
    assert at.session_state["dataset"].name == "customers.csv (clean)"
    assert at.session_state["schema"] is not None
    # Cleaned again: nothing applied by default is left.
    assert "Not applied" in _headers(at) or "Nothing to clean" in " ".join(
        s.value for s in at.success
    )
    assert "Duplicate" not in captions(at)


def test_exporting_the_clean_dataset_keeps_the_original_active():
    """ "Export clean dataset" offers the clean data as a file, without switching datasets.

    Case: the dialog failing on a dataset that is not the active one (it used to read the
    active dataset from the session), or exporting switching the active dataset.
    Affects: ui/pages/clean/page.py (_actions, _clean_dataset), ui/export_dialog.py (export_dialog)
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
    Affects: ui/pages/clean/page.py (_use_clean), ui/pages/clean/report_tab.py (history, _saved),
    ui/cache.py (report history), core/clean/history.py, core/clean/report.py (render_*)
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


def _cards(at: AppTest, mark: str) -> int:
    """How many rule cards of the panel have ``mark`` ("off" or "idle") in their container's
    key, from which the stylesheet draws their dot. AppTest only has it in the block's id."""

    def ids(block) -> list[str]:
        own = getattr(getattr(block, "proto", None), "id", "")
        inner = [i for child in getattr(block, "children", {}).values() for i in ids(child)]
        return [own, *inner]

    card = re.compile(rf"-clean_(general|column)_rule_{mark}_\d+$")
    return sum(bool(card.search(i)) for i in ids(at.main))


def _edited(at: AppTest) -> bool:
    """Whether the header of the ruleset box shows the "Edited" badge."""
    return "Edited" in _box(at).label


def _box(at: AppTest):
    """The ruleset box of the side panel (an expander)."""
    return next(e for e in at.expander if e.proto.id.endswith("clean_ruleset_box"))


def _choose(at: AppTest, chosen: str) -> AppTest:
    """Click Use on the ruleset of id ``chosen`` ("builtin:litmetrics-1", "file:<stem>"...)."""
    at = _click(at, f"clean_use_{chosen}")
    assert not at.exception, errors(at)
    return at


def _chosen(at: AppTest) -> str:
    """Id of the ruleset in use."""
    return at.session_state["clean_chosen"]


def _listed(at: AppTest) -> list[str]:
    """Ids of the rulesets of the box, in their order, from their Use buttons."""
    return [
        b.key.removeprefix("clean_use_")
        for b in at.button
        if (b.key or "").startswith("clean_use_")
    ]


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
    ui/pages/clean/ruleset_source.py (prepare, edited), core/clean/ruleset/reading.py (ruleset_of,
    condition_value)
    How: opens the editor on "litmetrics-1", types a share that is not a number and
    applies (refused), then lowers the share of its negatives rule to 0 so it decides the
    negative incomes, and applies.
    """
    at = _start_built_in()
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
    assert "Left as is" in negatives.label and "Rule 1" in negatives.label


def test_a_rule_on_each_value_is_built_from_the_editor():
    """A rule switched to a condition on ``value`` is applied as written, and decides.

    Case: the measure list missing ``value`` for negatives, the typed value kept as text,
    or the new scope not reaching the ruleset.
    Affects: ui/pages/clean/rules_editor.py (_measures, _rule_data), core/clean/ruleset/reading.py
    (condition_value, ruleset_of), core/clean/engine.py (rules on each value)
    How: turns "litmetrics-1"'s rule into "negatives whose value < -0.5: drop_rows in
    number columns", applies, and checks the negative incomes are dropped by the rule.
    """
    at = _start_built_in()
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
    is there) or with the dot of one that matches, or a rule that decides not linked to its
    findings.
    Affects: ui/pages/clean/steps_tab.py (draw, _rule), ui/pages/clean/step_card.py (step_card),
    core/clean/steps.py (steps_by_rule), ui/pages/clean/ruleset_panel.py (_rules),
    ui/pages/clean/rule_cards.py (rule_card)
    How: "litmetrics-1"'s negatives rule matches nothing on ``customers``; after
    lowering its share to 0 it decides the negative incomes, whose tag names it.
    """
    at = _start_built_in()
    entry = next(e for e in at.expander if "Rule 1" in e.label and "**Leave**" in e.label)
    assert "No match" in entry.label and _cards(at, "idle") == 1
    at = _click(at, "clean_rules_edit")
    (uid,) = _rule_ids(at)
    at.text_input(key=f"clean_rule_{uid}_value").set_value("0")
    at = _click(at, "clean_rules_apply")
    assert not at.exception, errors(at)
    entry = next(e for e in at.expander if "Rule 1" in e.label and "**Leave**" in e.label)
    assert "Left as is" in entry.label and _cards(at, "idle") == 0
    assert any("Negative values in" in m.value for m in entry.markdown)
    finding = next(e for e in at.expander if "Negative values in" in e.label)
    assert "Rule 1" in finding.label


def test_a_general_rule_can_be_turned_off_without_editing_the_ruleset():
    """A rule turned off decides nothing, says "Not applied" and still lists what it affects;
    turned on, it decides again.

    Case: the rule still used by the run or gone from the feed, its findings no longer
    listed, its card in the panel still active, the ruleset marked as edited,
    the rule on again after visiting the Report tab, or its choice passed to the rule that
    takes its place in another ruleset.
    Affects: ui/pages/clean/steps_tab.py (_rule), ui/pages/home.py (_active), ui/pages/clean/page.py
    (_with_off), ui/state/clean.py (set_clean_rule_on), core/clean/steps.py (Step.if_on,
    found_if_on), ui/pages/clean/ruleset_source.py (_take), ui/pages/clean/rule_cards.py (rule_card)
    How: a ruleset that drops the rows of the negative incomes (made missing by default):
    turns its rule off, opens Report and comes back, and turns it on. Off again, it then
    chooses "litmetrics-1".
    """

    def entry(at: AppTest) -> str:
        return next(e.label for e in at.expander if "Rule 1" in e.label and "**" in e.label[:4])

    def finding(at: AppTest) -> str:
        return next(e.label for e in at.expander if "Negative values in" in e.label)

    def affects(at: AppTest) -> bool:
        rule_entry = next(e for e in at.expander if e.label == entry(at))
        return any("Negative values in" in m.value for m in rule_entry.markdown)

    switch, tab = "w_clean_rule_on_1", "w_clean_tab"
    data = ruleset(name="drop", rules=[rule(subject="negatives", action="drop_rows")])
    at = _start()
    at.file_uploader[0].upload("drop.json", json.dumps(data).encode(), "application/json").run()
    assert at.checkbox(key=switch).value is True
    assert "Applied to 1" in entry(at) and "Rule 1" in finding(at)
    rows = at.metric[0].value

    at.checkbox(key=switch).uncheck().run()
    assert not at.exception, errors(at)
    assert "Not applied" in entry(at) and affects(at) and _cards(at, "off") == 1
    assert "Default" in finding(at) and at.metric[0].value != rows
    assert not _edited(at)

    at.session_state[tab] = REPORT_TAB
    at.run()
    assert not any(c.key == switch for c in at.checkbox)
    at.session_state[tab] = ":material/checklist: Steps"
    at.run()
    assert at.checkbox(key=switch).value is False and "Not applied" in entry(at)

    at.checkbox(key=switch).check().run()
    assert not at.exception, errors(at)
    assert "Applied to 1" in entry(at) and at.metric[0].value == rows and _cards(at, "off") == 0

    at.checkbox(key=switch).uncheck().run()
    at = _choose(at, "builtin:litmetrics-1")
    assert not at.exception, errors(at)
    assert at.checkbox(key=switch).value is True and _cards(at, "off") == 0


def test_a_column_rule_can_be_turned_off_and_still_shows_what_breaks_it():
    """A column rule turned off changes nothing but keeps its finding, with the user's choice
    for it; one that no value breaks can be turned off too.

    Case: the finding gone with the rule, its values still changed, its selector offering
    actions that do nothing, or the user's choice for it hidden (no Reset) or lost.
    Affects: ui/pages/clean/step_card.py (step_card, _action, check_active),
    ui/pages/clean/steps_tab.py (_check_without_step), ui/state/clean.py (set_clean_check_on),
    core/clean/steps.py (Step.off), ui/pages/clean/column_rules.py (draw)
    How: a rule on the ages whose rows the user drops and one that is met; turns both off,
    then the first on again.
    """
    broken, met = Check("edad", "between", (0.0, 120.0)), Check("id_cliente", ">=", 0.0)
    finding = f"domain/edad/{broken.text}"
    switch, met_switch = (f"w_clean_check_on_{c.text}" for c in (broken, met))

    def label(at: AppTest, column: str) -> str:
        return next(e.label for e in at.expander if column in e.label and "_:gray" in e.label)

    at = _start()
    plain = at.metric[0].value
    at.session_state["clean_domain"] = (broken, met)
    at.session_state["clean_decisions"] = {finding: "drop_rows"}
    at.run()
    assert not at.exception, errors(at)
    dropped = at.metric[0].value
    assert dropped != plain and "green-badge[Applied]" in label(at, "edad")
    size = re.search(r"(\d+ cells)\]", label(at, "edad"))

    at.checkbox(key=switch).uncheck().run()
    at.checkbox(key=met_switch).uncheck().run()
    assert not at.exception, errors(at)
    assert "Not applied" in label(at, "edad") and "[You]" not in label(at, "edad")
    assert size is not None and size[1] in label(at, "edad")
    assert "Not applied" in label(at, "cliente")
    assert at.metric[0].value == plain
    assert _cards(at, "off") == 2
    selector = at.selectbox(key=f"w_clean_action_{finding}_drop_rows")
    assert selector.disabled and selector.value == "drop_rows"
    assert any(b.key == f"w_clean_reset_{finding}" for b in at.button)

    at.checkbox(key=switch).check().run()
    assert not at.exception, errors(at)
    assert "violet-badge[You]" in label(at, "edad") and at.metric[0].value == dropped


def test_general_rule_card_reads_as_a_sentence_with_its_verb_and_values_in_bold():
    """Each general rule is a card with its sentence: its verb and values in bold, and the
    rule as written in the editor in its tooltip.

    Case: the card showing the stored fraction (``0.02``) or the code name of the action, or
    a value written with Markdown that Streamlit reads (a ``*`` or ``:``) instead of showing.
    Affects: ui/pages/clean/ruleset_panel.py (_rules), ui/pages/clean/rule_cards.py (sentence_md),
    ui/phrasing.py
    How: draws the page with "litmetrics-1" (``negatives`` when ``column_share > 0.02``:
    skip) and reads the Markdown of its card and its help.
    """
    at = _start_built_in()
    assert not at.exception, errors(at)
    card = next(m for m in at.markdown if "negative values" in m.value)
    assert card.value == (
        "**Leave** negative values as they are when they are more than **2%** of the column"
    )
    assert "column_share > 0.02" in card.help
    assert not _edited(at)


def test_rules_in_the_steps_are_titled_with_the_sentence_of_their_card():
    """In Steps, a general rule and the finding of a column rule have the sentence of their
    card as title; no entry shows a rule as written in the editor.

    Case: a finding not linked to its column rule (titled "Values that break 'edad between
    0.0 120.0'"), the two lists of the same rules worded differently, or the code of a rule
    ("negatives whose column_share > 0: skip") inside its entry or that of its finding.
    Affects: ui/pages/clean/steps_tab.py (draw, _rule), ui/pages/clean/step_card.py (step_card),
    ui/pages/clean/rule_cards.py (sentence_md), ui/pages/clean/rule_cards.py (sentence_md),
    core/clean/detectors/invalid.py (domain)
    How: uploads a ruleset whose general rule decides the negative incomes, puts a rule on a
    column and one between two columns in use, looks for the Markdown of each card in the
    header of its entry, and for the code of the rules inside every entry.
    """
    general = rule(subject="negatives", action="skip", when=when("column_share", ">", 0))
    data = json.dumps(ruleset(name="leave", rules=[general])).encode()
    at = _start()
    at.file_uploader[0].upload("leave.json", data, "application/json").run()
    at.session_state["clean_domain"] = (
        Check("edad", "between", (0.0, 120.0)),
        Check("fecha_baja", ">=", other="fecha_alta"),
    )
    at.run(timeout=TIMEOUT)
    assert not at.exception, errors(at)
    cards = [m.value for m in at.markdown if " must be " in m.value]
    assert len(cards) == 2
    for card in cards:
        entry = next(e for e in at.expander if card in e.label)
        assert " cells]" in entry.label  # the finding, with what it touches
    card = next(m.value for m in at.markdown if m.value.startswith("**Leave**"))
    entry = next(e for e in at.expander if card in e.label)
    assert "Left as is" in entry.label  # it decides a finding, whose entry is read too
    inside = " ".join(m.value for e in at.expander for m in e.markdown)
    assert "column_share" not in inside and "Breaks your rule" not in inside


def test_variants_that_affect_a_column_rule_are_warned_about_until_resolved():
    """Steps and the editor warn about a rule that depends on variants, until a case is picked.

    Case: the warning missing where rules are written or where they are applied, shown for a
    rule turned off, or kept once the variants are resolved.
    Affects: ui/pages/clean/column_rules_editor.py (variants_warning, editor),
    ui/pages/clean/steps_tab.py (draw), core/clean/steps.py (split_variants)
    How: a rule on one spelling of "A Coruña"; counts the warnings in Steps, with the editor
    open, with the rule turned off, and with the cities in Title Case.
    """
    at = _start()
    check = Check("ciudad", "==", "A Coruña")
    at.session_state["clean_domain"] = (check,)
    at.run()
    (warning,) = _variant_warnings(at)
    assert "'a coruna'" in warning
    at = _click(at, "clean_column_rules_edit")
    assert not at.exception, errors(at)
    assert len(_variant_warnings(at)) == 2
    key = f"w_clean_check_on_{check.text}"
    at.checkbox(key=key).uncheck().run()
    assert _variant_warnings(at) == []
    at.checkbox(key=key).check().run()
    assert len(_variant_warnings(at)) == 1
    at.selectbox(key="w_clean_action_spelling/ciudad_undecided").set_value("title_case").run()
    assert not at.exception, errors(at)
    assert _variant_warnings(at) == []


def test_column_rules_are_listed_in_the_steps_even_without_a_finding():
    """Every column rule has its entry in Steps, with "No match" when no value breaks it.
    The filter "Applied" leaves those out.

    Case: a rule just created missing from the feed because no value breaks it, its dot in
    the panel saying that it matches, or the same rule written twice breaking the page (two
    widgets with one key).
    Affects: ui/pages/clean/steps_tab.py (draw, _check_without_step), core/clean/steps.py
    (steps_by_check), ui/pages/clean/column_rules.py (draw)
    How: puts in use a rule that is broken (twice) and one that is met, and reads the entries
    with the filters All and Applied.
    """
    at = _start_built_in()
    broken = Check("edad", "between", (0.0, 120.0))
    at.session_state["clean_domain"] = (broken, broken, Check("ingresos", "<", 1e12))
    at.run(timeout=TIMEOUT)
    assert not at.exception, errors(at)
    entries = [e for e in at.expander if " must be " in e.label]
    assert [re.findall(r"badge\[([^]]*)\]", e.label)[-1] for e in entries] == [
        "Applied", "No match",
    ]  # fmt: skip
    assert _cards(at, "idle") == 2  # the rule that is met and the general rule of "litmetrics-1"
    at.segmented_control(key="w_clean_filter").set_value("Applied").run()
    assert not at.exception, errors(at)
    assert len([e for e in at.expander if " must be " in e.label]) == 1


def test_steps_show_what_affected_them_and_rules_not_checked():
    """A finding changed by earlier steps shows them in a dialog, one that was not changed
    has no such button, and a rule that no longer fits its column says "Not checked".

    Case: the dialog failing or pointing to other steps, its button on a finding nothing
    changed, or a rule on a column left as text shown as applied or with the dot of a rule
    that matches.
    Affects: ui/pages/clean/step_card.py (step_card), ui/pages/clean/step_dialogs.py (influences,
    _result, _effect, influences_dialog), core/clean/steps.py (Step.after),
    ui/pages/clean/column_rules.py (draw)
    How: puts a true/false rule in use, leaves its column as text, reads the entry of the
    rule, and opens the dialog of the missing values of "ciudad" (its "?" made missing).
    """
    at = _start_built_in()
    at.session_state["clean_domain"] = (Check("acepta_publicidad", "==", True),)
    at.session_state["clean_decisions"] = {"boolean/acepta_publicidad": "skip"}
    at.run(timeout=TIMEOUT)
    assert not at.exception, errors(at)
    rule_entry = next(e for e in at.expander if " must be " in e.label)
    assert "Not checked" in rule_entry.label and " cells]" not in rule_entry.label
    assert _cards(at, "idle") == 2  # this rule and the general rule of "litmetrics-1"
    missing = next(e for e in at.expander if "Missing values in :gray-badge[ciudad]" in e.label)
    assert "blue-badge[1!]" in missing.label and "· ~~0~~ 20 cells]" in missing.label
    duplicates = next(e for e in at.expander if "Duplicate rows" in e.label)
    assert "!]" not in duplicates.label and "~~" not in duplicates.label
    assert not any(b.key == "w_clean_affected_duplicates" for b in at.button)
    at = _click(at, "w_clean_affected_missing/ciudad")
    assert not at.exception, errors(at)
    (table,) = [d.value for d in at.dataframe if "What it did" in d.value.columns]
    assert table.to_numpy().tolist() == [
        ["'No value' written as text in 'ciudad'", "Made 20 values missing", "Default",
         "Not found", "20 cells"]
    ]  # fmt: skip
    assert "as loaded: 0" in captions(at)


def test_leaving_a_finding_is_a_decision_only_when_the_user_picks_it():
    """A finding nobody decided has an empty selector and no "who" tag; picking "Leave as it
    is" is then the user's decision, and Reset undoes it.

    Case: the default shown as already chosen, so the user cannot choose it, or the selector
    keeping the choice after Reset.
    Affects: ui/pages/clean/step_card.py (step_card, _action, _decide), core/clean/steps.py
    (Step.status)
    How: leaves the missing values of "ciudad" (nothing by default) as they are, then resets.
    """
    at = _start()
    undecided = "w_clean_action_missing/ciudad_undecided"
    label = "Missing values in :gray-badge[ciudad]"
    assert at.selectbox(key=undecided).value is None
    header = next(e.label for e in at.expander if label in e.label)
    assert "Not applied" in header and "Default" not in header
    at.selectbox(key=undecided).set_value("skip").run()
    assert not at.exception, errors(at)
    assert at.session_state["clean_decisions"] == {"missing/ciudad": "skip"}
    header = next(e.label for e in at.expander if label in e.label)
    assert "violet-badge[You]" in header and "Left as is" in header
    _button(at, "Reset").click().run()
    assert at.session_state["clean_decisions"] == {}
    assert at.selectbox(key=undecided).value is None


def test_a_rule_with_your_decision_takes_it_and_gives_it_back():
    """A finding you decided shows the rule once a ruleset with the same action is used, and
    you again when that ruleset is no longer chosen.

    Case: "You" kept although the rule decides the same, or the user's decision lost when the
    rule goes.
    Affects: ui/pages/clean/step_card.py (step_card, _action), core/clean/engine.py (resolve)
    How: drops the rows of the negative incomes, uploads a ruleset whose rule does so, and
    goes back to "litmetrics-1".
    """

    def header(at: AppTest) -> str:
        return next(e.label for e in at.expander if "Negative values in" in e.label)

    data = ruleset(name="same", rules=[rule(subject="negatives", action="drop_rows")])
    at = _start()
    at.selectbox(key=NEGATIVES.format("set_missing")).set_value("drop_rows").run()
    assert "violet-badge[You]" in header(at)
    at.file_uploader[0].upload("same.json", json.dumps(data).encode(), "application/json").run()
    assert not at.exception, errors(at)
    assert "blue-badge[Rule 1]" in header(at) and "[You]" not in header(at)
    at = _choose(at, "builtin:litmetrics-1")
    assert not at.exception, errors(at)
    assert "violet-badge[You]" in header(at)
    assert at.selectbox(key=NEGATIVES.format("drop_rows")).value == "drop_rows"


def test_your_decision_can_be_found_and_reset_while_a_rule_decides_the_same():
    """A choice of the user that a rule agrees with is still shown, filtered and undone.

    Case: the choice kept but hidden behind the rule: "Forget my decision" counts it, no step
    shows it, and it decides again without warning when the rule goes.
    Affects: ui/pages/clean/steps_tab.py (draw), ui/pages/clean/step_card.py (step_card, _action),
    core/clean/steps.py (Step.confirmed, Step.chosen_by_user)
    How: drops the rows of the negative incomes, uploads a ruleset whose rule does so, filters
    by "Decided by you", resets that step and goes back to "litmetrics-1".
    """

    def noted(at: AppTest) -> bool:
        return any("You chose this too" in m.value for m in at.markdown)

    data = ruleset(name="same", rules=[rule(subject="negatives", action="drop_rows")])
    at = _start()
    at.selectbox(key=NEGATIVES.format("set_missing")).set_value("drop_rows").run()
    assert not noted(at)  # the step is the user's: its tag already says so
    at.file_uploader[0].upload("same.json", json.dumps(data).encode(), "application/json").run()
    at.segmented_control(key="w_clean_filter").set_value("Decided by you").run()
    assert not at.exception, errors(at)
    assert "Negative values in" in _headers(at) and "blue-badge[Rule 1]" in _headers(at)
    assert noted(at)
    at.button(key="w_clean_reset_negatives/ingresos").click().run()
    assert not at.exception, errors(at)
    assert at.session_state["clean_decisions"] == {}
    at.segmented_control(key="w_clean_filter").set_value("All").run()
    assert "blue-badge[Rule 1]" in _headers(at) and not noted(at)
    assert not any(b.label == "Reset" for b in at.button)
    at = _choose(at, "builtin:litmetrics-1")
    assert not at.exception, errors(at)
    assert "violet-badge[You]" not in _headers(at)


def test_an_action_blocked_by_a_limit_can_still_be_picked():
    """The user can pick the very action a limit of the ruleset blocked, and it is applied.

    Case: the selector showing the blocked action as already chosen: picking it again changes
    nothing, so the user cannot go over the limit.
    Affects: ui/pages/clean/step_card.py (_action), core/clean/steps.py (Step.status),
    core/clean/engine.py (_settle)
    How: uploads a ruleset that may not drop rows, so dropping the duplicates is blocked, and
    picks that action in their selector, which must be empty.
    """
    data = ruleset(name="strict", limits={"max_rows_dropped": 0.0, "max_cells_changed": 1.0})
    at = _start()
    at.file_uploader[0].upload("strict.json", json.dumps(data).encode(), "application/json").run()
    assert not at.exception, errors(at)
    header = next(e.label for e in at.expander if "Duplicate rows" in e.label)
    assert "Ruleset limit" in header and "Not applied" in header
    selector = next(s for s in at.selectbox if "clean_action_duplicates" in s.key)
    assert selector.value is None
    selector.set_value("drop_rows").run()
    assert not at.exception, errors(at)
    header = next(e.label for e in at.expander if "Duplicate rows" in e.label)
    assert "violet-badge[You]" in header and "green-badge[Applied]" in header


def test_page_starts_with_no_ruleset_and_offers_the_built_in_ones():
    """The Cleaning page starts with "No ruleset": no rules, nothing edited, its name in the
    header of the ruleset box and the built-in "litmetrics-1" offered in it.

    Case: the page taking a built-in ruleset's rules before the user chose one, the empty
    ruleset shown as edited, or the built-in rulesets missing from the box.
    Affects: ui/pages/clean/ruleset_source.py (prepare, choices, read, edited),
    ui/pages/clean/ruleset_panel.py (_rows, _box), core/clean/ruleset/saved.py (empty_ruleset,
    built_in_rulesets)
    How: draws the page and reads the box, the ruleset in use and the badge.
    """
    at = _start()
    assert _chosen(at) == "none"
    assert _box(at).label == "**No ruleset**"
    assert _listed(at) == ["none", "builtin:litmetrics-1"]
    draft = _draft(at)
    assert draft.name == "No ruleset" and not draft.rules and not draft.column_rules
    assert not _edited(at)


def test_no_ruleset_saves_under_a_free_name_and_downloads_only_with_rules(rulesets_dir):
    """With "No ruleset", Save offers a name no file takes, and Download waits for a rule.

    Case: Save offering "my ruleset" when ``my-ruleset.json`` exists, so its Save button
    starts disabled; the empty ruleset's description offered as the new one's; or Download
    giving a file with no rules.
    Affects: ui/pages/clean/ruleset_files.py (save_dialog, _free_name, download)
    How: with ``my-ruleset.json`` already saved, opens Save on "No ruleset" and reads its
    fields and button, then reads Download before and after putting a column rule in use.
    """
    rulesets_dir.mkdir()
    (rulesets_dir / "my-ruleset.json").write_text(ruleset_json(empty_ruleset()), "utf-8")

    def download(at: AppTest):
        return next(d for d in at.get("download_button") if "clean_ruleset_download" in d.proto.id)

    at = _start()
    assert download(at).proto.disabled
    at = _click(at, "clean_ruleset_save")
    assert at.text_input(key="clean_save_name").value == "my ruleset 2"
    assert at.text_input(key="clean_save_description").value == ""
    assert not at.button(key="clean_save_confirm").disabled
    at = _start()
    at.session_state["clean_domain"] = (Check("edad", "between", (0.0, 120.0)),)
    at.run(timeout=TIMEOUT)
    assert not at.exception, errors(at)
    assert not download(at).proto.disabled


def test_ruleset_box_lists_every_ruleset_and_uses_deletes_and_removes_them(rulesets_dir):
    """The ruleset box lists every ruleset, the one in use first and named in its header: Use
    chooses one, Delete removes a saved file after asking, Remove forgets an uploaded one; the
    one in use gone, the page has "No ruleset".

    Case: a ruleset impossible to delete from the app; a file deleted without asking, or the
    wrong one; the box's header naming another ruleset than the one in use; or the page left
    on a ruleset that no longer exists.
    Affects: ui/pages/clean/ruleset_panel.py (_box, _rows, _row), ui/pages/clean/ruleset_files.py
    (confirm_delete, _delete_saved, remove_uploaded), ui/pages/clean/ruleset_source.py (prepare),
    ui/lists.py, ui/state/clean.py (set_clean_chosen, remove_clean_ruleset),
    core/clean/ruleset/saved.py (delete_ruleset)
    How: with two saved rulesets and one uploaded, uses the second, deletes it (canceling
    once) and removes the uploaded one, reading the box and the folder after each step.
    """
    rulesets_dir.mkdir()
    for name in ("Clientes", "Sensores"):
        data = ruleset(name=name, rules=[rule(subject="negatives", action="drop_rows")])
        (rulesets_dir / f"{name.lower()}.json").write_text(json.dumps(data), "utf-8")
    other = json.dumps(ruleset(name="other")).encode()
    at = _start()
    at.file_uploader[0].upload("other.json", other, "application/json").run()
    assert not at.exception, errors(at)
    assert _listed(at) == [
        "session:other", "file:clientes", "file:sensores", "none", "builtin:litmetrics-1",
    ]  # fmt: skip
    at = _choose(at, "file:sensores")
    assert _box(at).label == "**Sensores**" and _draft(at).name == "Sensores"
    assert _listed(at)[:2] == ["file:sensores", "file:clientes"]
    at = _click(at, "clean_delete_file:sensores")
    at = _click(at, "clean_delete_cancel")
    assert (rulesets_dir / "sensores.json").exists()
    at = _click(at, "clean_delete_file:sensores")
    at = _click(at, "clean_delete_confirm")
    assert not at.exception, errors(at)
    assert sorted(p.name for p in rulesets_dir.iterdir()) == ["clientes.json"]
    assert _chosen(at) == "none" and _draft(at).name == "No ruleset"
    at = _choose(at, "session:other")
    at = _click(at, "clean_remove_session:other")
    assert not at.exception, errors(at)
    assert "session:other" not in _listed(at)
    assert _chosen(at) == "none"


def test_save_writes_the_changes_over_the_saved_ruleset_in_use(rulesets_dir):
    """With a saved ruleset in use, Save writes the changes over its file, without a dialog,
    and it is no longer edited; with nothing changed, Save is disabled.

    Case: Save opening the dialog (or writing a new file) for a ruleset that already has one,
    a file written under its ruleset's name instead of its own ("Mi receta" in
    ``receta.json``), or "Edited" still shown after saving.
    Affects: ui/pages/clean/ruleset_files.py (save_button, _update),
    ui/pages/clean/ruleset_source.py (edited), core/clean/ruleset/saved.py (update_ruleset)
    How: saves a ruleset as ``receta.json`` named "Mi receta", uses it, adds a column rule,
    saves and reads the file.
    """
    rulesets_dir.mkdir()
    path = rulesets_dir / "receta.json"
    path.write_text(json.dumps(ruleset(name="Mi receta")), "utf-8")
    at = _choose(_start(), "file:receta")
    assert at.button(key="clean_ruleset_save").disabled
    at.session_state["clean_domain"] = (Check("edad", "between", (0.0, 120.0)),)
    at.run(timeout=TIMEOUT)
    assert _edited(at) and not at.button(key="clean_ruleset_save").disabled
    at = _click(at, "clean_ruleset_save")
    assert not at.exception, errors(at)
    assert not any(t.key == "clean_save_name" for t in at.text_input)  # no dialog
    saved = parse_ruleset(path.read_text("utf-8"))
    assert saved.name == "Mi receta"
    assert saved.column_rules == (Check("edad", "between", (0.0, 120.0)),)
    assert sorted(p.name for p in rulesets_dir.iterdir()) == ["receta.json"]
    assert not _edited(at) and _chosen(at) == "file:receta"


def test_a_column_rule_added_marks_the_ruleset_as_edited():
    """Adding a column rule shows the "Edited" badge, as a change of the general rules does.

    Case: the badge comparing only the general rules and limits, so a column rule the user
    added (which "Save" would write) looks already saved.
    Affects: ui/pages/clean/ruleset_source.py (edited), ui/pages/clean/ruleset_panel.py (draw)
    How: draws the page with "No ruleset", then puts one column rule in use and reruns.
    """
    at = _start()
    assert not _edited(at)
    at.session_state["clean_domain"] = (Check("edad", "between", (0.0, 120.0)),)
    at.run(timeout=TIMEOUT)
    assert not at.exception, errors(at)
    assert _edited(at)


def test_saved_ruleset_is_chosen_and_reads_back_with_its_column_rules(rulesets_dir):
    """ "Save" writes one JSON file with the rules in use and chooses it.

    Case: the file missing the column rules, a name with spaces giving a bad file name, or
    the page going back to the ruleset it started with after saving.
    Affects: ui/pages/clean/ruleset_files.py (save_dialog, _save), core/clean/ruleset/saved.py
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
    assert _chosen(at) == "file:mi-receta"
    assert not _edited(at)


def test_loaded_ruleset_applies_only_the_column_rules_this_dataset_can_check():
    """A ruleset made on another dataset loads: its general rules apply, and of its column
    rules only those this dataset can check, the others listed with their reason.

    Case: one column rule naming a missing column making the whole ruleset fail, or rules
    left out without telling the user.
    Affects: ui/pages/clean/ruleset_files.py (_uploaded), ui/pages/clean/ruleset_source.py (prepare,
    _take), ui/pages/clean/column_rules.py (draw), core/clean/domain.py (applicable)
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
    assert _chosen(at) == "session:other"
    assert [r.action for r in _draft(at).rules] == ["fill_median"]
    assert at.session_state["clean_domain"] == (Check("edad", "between", (0, 120)),)
    left_out = next(e for e in at.expander if "left out" in e.label)
    assert "altura" in " ".join(m.value for m in left_out.markdown)


def test_a_file_that_is_not_a_ruleset_is_refused_and_the_rules_stay():
    """Uploading another JSON (a chart configuration) says why and changes nothing.

    Case: any JSON taken as an empty ruleset, silently removing every rule.
    Affects: ui/pages/clean/ruleset_files.py (_uploaded), core/clean/ruleset/reading.py
    (parse_ruleset)
    How: uploads ``{"kind": "bar"}`` and checks the message and the rules in use.
    """
    at = _start()
    at.file_uploader[0].upload("chart.json", b'{"kind": "bar"}', "application/json").run()
    assert not at.exception, errors(at)
    assert any("not a litmetrics ruleset" in e.value for e in at.error)
    assert _draft(at).name == "No ruleset"


def test_column_rule_compared_with_another_column_is_applied_from_the_editor():
    """A rule switched from a value to another column is applied as a comparison of the two.

    Case: the operator staying ``between`` (which cannot compare two columns) after switching
    to *column*, the typed value being kept instead of the column picked, or the rows of the
    editor not seeded from the rules in use.
    Affects: ui/pages/clean/rules_editor.py (open_editor, _validate, _apply),
    ui/pages/clean/column_rules_editor.py (_target_changed), core/clean/domain.py (check_from_text)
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
