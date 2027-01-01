"""Cleaning page: see what is wrong in the dataset, decide how to fix each thing, keep the
rules that decided it as a ruleset, and use the result.

Two columns. The main one (2/3) holds the tabs Steps (every finding by stage, who decided it
and a selector to decide it yourself) and Report (this run's report and the history of saved
reports). The side panel (1/3) stays in view while the steps scroll (``style.box("panel")``
in the stylesheets): before and after numbers, the actions on the clean dataset, the ruleset
and the column rules.

The rules of the page are always a ruleset being edited (``state.get_clean_draft``): taken from
the chosen one ("No ruleset", without rules, which the page starts with; a built-in one,
"litmetrics-1"...; a saved file or an uploaded one), changed in the app
and saved, downloaded or loaded as one JSON file (``core/clean/ruleset/``). The chosen
ruleset is not changed until it is saved.

Modules:

    page                 entry point, numbers and actions of the side panel
    steps_tab            tab Steps: rules and findings (``step_card``, ``step_dialogs``)
    report_tab           tab Report: this run's report and the history
    ruleset_source       which ruleset is used and the copy being edited, without drawing
    ruleset_panel        the ruleset box and the general rules (files: ``ruleset_files``)
    column_rules         the column rules of the dataset
    rules_editor, column_rules_editor   dialogs that edit each kind of rule, over ``rule_rows``
    rule_cards           how a rule is drawn in a list

Each rerun calls ``Cleaner.run`` on the dataset's cached cleaner (``cache.cleaner``): what did
not change comes from its checkpoints, so drawing the page again costs nothing and changing a
decision only recomputes the steps after it.
"""

from litmetrics.ui.pages.clean.page import clean_page

__all__ = ["clean_page"]
