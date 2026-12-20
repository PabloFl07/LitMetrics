"""Which ruleset the Cleaning page uses: the choice of the user, and the copy being edited.

``prepare`` runs before the cleaning, without drawing anything: when the ruleset chosen
(``state.get_clean_chosen``) is another than the one the copy was taken from, it takes that
ruleset (its general rules and limits, and the column rules this dataset can check; a ruleset
without column rules keeps the ones in use), and when the dataset changed it loads the
ruleset's column rules for it. The page starts with "No ruleset", the ruleset without rules.

The option "Use its column rules" says whether taking a ruleset loads its column rules. Off, the
column rules in use are left as they are, as with a ruleset that has none; turning it off takes
out of them those the chosen ruleset brought, turning it on loads them as choosing it does. Like
the checkboxes of Save, which choose what goes out, it chooses what comes in.

Every ruleset has an id: "none", "builtin:<name>", "file:<stem>" (saved in
``CleanConfig.rulesets_dir``) or "session:<stem>" (uploaded).
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pandas as pd

from litmetrics.config import CleanConfig
from litmetrics.core.clean import domain
from litmetrics.core.clean.ruleset import (
    Ruleset,
    RulesetError,
    built_in_ruleset,
    built_in_rulesets,
    empty_ruleset,
    load_ruleset,
    parse_ruleset,
    user_rulesets,
)
from litmetrics.ui import state

# The ruleset without rules: the one chosen until the user picks another.
NONE = "none"
# Key of the option "Use its column rules": whether taking a ruleset loads its column rules.
IMPORT_COLUMNS = "clean_ruleset_import_columns"


def folder() -> Path:
    return Path(CleanConfig.rulesets_dir).expanduser()


def choices() -> list[str]:
    """Ids of every ruleset that can be chosen: saved, none, built-in, uploaded."""
    return [
        *(f"file:{stem}" for stem in user_rulesets(folder())),
        NONE,
        *(f"builtin:{name}" for name in built_in_rulesets()),
        *(f"session:{stem}" for stem in state.get_clean_rulesets()),
    ]


def read(chosen: str) -> Ruleset:
    """The ruleset of id ``chosen``.

    Raises:
        RulesetError: Its file cannot be read or is not a valid ruleset.
    """
    kind, _, name = chosen.partition(":")
    if kind == "file":
        return load_ruleset(folder() / f"{name}.json")
    if kind == "session":
        return parse_ruleset(state.get_clean_rulesets()[name], f"{name}.json")
    if kind == "builtin":
        return built_in_ruleset(name)
    return empty_ruleset()


def _import_columns() -> bool:
    """Whether taking a ruleset loads its column rules (the option of the box)."""
    state.restore_widget(IMPORT_COLUMNS, True)
    return bool(state.get_widget(IMPORT_COLUMNS))


def prepare(
    dataset_id: str, rules_df: Callable[[Ruleset], pd.DataFrame]
) -> tuple[Ruleset, str | None]:
    """The ruleset the run uses (the copy being edited), and why the chosen ruleset could not
    be taken, if it could not (the copy then stays as it was).

    ``rules_df`` gives the dataset as the column rules see it with a ruleset
    (``Cleaner.rules_frame``): which of its column rules this dataset can check is decided on
    it, after Types made text numbers or true/false, not on the dataset as loaded.
    """
    if state.get_clean_chosen() not in choices():
        state.set_clean_chosen(NONE)  # its file was removed (from another tab, or by hand)
    chosen = state.get_clean_chosen()
    columns = _import_columns()
    error = None
    try:
        if state.clean_draft_source() != chosen:
            _take(read(chosen), chosen, columns, dataset_id, rules_df)
        elif state.clean_draft_columns() != columns:
            _switch_columns(read(chosen), columns, dataset_id, rules_df)
    except RulesetError as failure:
        error = str(failure)
    draft = state.get_clean_draft()
    if draft is None:  # the chosen ruleset failed on the first visit
        draft = empty_ruleset()
        state.set_clean_draft(draft)
    if state.clean_domain_for() != dataset_id:
        # A new dataset: the rules of the ruleset it can check (the old ones were dropped).
        kept, left_out = domain.applicable(draft.column_rules, rules_df(draft))
        state.set_clean_domain(kept)
        state.set_clean_domain_for(dataset_id, left_out)
    return draft, error


def _take(
    ruleset: Ruleset,
    chosen: str,
    columns: bool,
    dataset_id: str,
    rules_df: Callable[[Ruleset], pd.DataFrame],
) -> None:
    """Make ``ruleset`` the one being edited, with all its rules on. Its column rules
    replace those in use, keeping only those the dataset can check; a ruleset without any
    keeps those in use, and so does any ruleset when ``columns`` is False (its column rules
    are not loaded)."""
    state.clear_clean_rules_off()  # before rules_df: rules turned off change what it gives
    if not columns:
        ruleset = replace(ruleset, column_rules=())
    state.set_clean_draft(ruleset, chosen)
    state.set_clean_draft_columns(columns)
    if ruleset.column_rules or state.clean_domain_for() != dataset_id:
        kept, left_out = domain.applicable(ruleset.column_rules, rules_df(ruleset))
        state.clear_clean_checks_off()
        state.set_clean_domain(kept)
        state.set_clean_domain_for(dataset_id, left_out)


def _switch_columns(
    source: Ruleset, columns: bool, dataset_id: str, rules_df: Callable[[Ruleset], pd.DataFrame]
) -> None:
    """The option "Use its column rules" changed for the ruleset already chosen (``source``):
    load its column rules as choosing it does, or take out of those in use the ones it
    brought, keeping the rest. Its general rules, as edited, are kept."""
    draft = state.get_clean_draft() or source
    state.set_clean_draft_columns(columns)
    if columns:
        draft = replace(draft, column_rules=source.column_rules)
        state.set_clean_draft(draft)
        if source.column_rules:
            kept, left_out = domain.applicable(source.column_rules, rules_df(draft))
            state.clear_clean_checks_off()
            state.set_clean_domain(kept)
            state.set_clean_domain_for(dataset_id, left_out)
        return
    brought = {check.text for check in draft.column_rules}
    state.set_clean_draft(replace(draft, column_rules=()))
    state.set_clean_domain(c for c in state.get_clean_domain() if c.text not in brought)
    state.set_clean_domain_for(dataset_id, ())


def edited(draft: Ruleset, chosen: str, dataset_df: pd.DataFrame) -> bool:
    """Whether the rules in use differ from those the chosen ruleset gives this dataset: its
    general rules, its limits, or its column rules that ``dataset_df`` can check (only when
    they are used: "Use its column rules")."""
    try:
        source = read(chosen)
    except RulesetError:
        return False
    if (draft.rules, draft.limits) != (source.rules, source.limits):
        return True
    if not state.clean_draft_columns():
        return False
    expected, _ = domain.applicable(source.column_rules, dataset_df)
    return state.get_clean_domain() != expected
