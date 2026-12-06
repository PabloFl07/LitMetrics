"""The ruleset of the Cleaning page: which one is chosen, the copy being edited, and the files.

``prepare`` runs before the cleaning, without drawing anything: when the ruleset chosen
(``state.get_clean_chosen``) is another than the one the copy was taken from, it takes that
ruleset (its general rules and limits, and the column rules this dataset can check; a ruleset
without column rules keeps the ones in use), and when the dataset changed it loads the
ruleset's column rules for it.
The page starts with "No ruleset", the ruleset without rules.

The option "Use its column rules" (in the box) says whether taking a ruleset loads its column
rules. Off, the column rules in use are left as they are, as with a ruleset that has none;
turning it off takes out of them those the chosen ruleset brought, turning it on loads them as
choosing it does. Like the checkboxes of Save, which choose what goes out, it chooses what
comes in.

``draw`` is the ruleset part of the side panel. First the ruleset box, an expander whose header
names the ruleset in use, with an "Edited" badge at its end while the rules in use differ from
it. Inside, every ruleset, the one in use first, one row each as the datasets in memory of the
Load page (``ui/lists.py``): the saved ones (files of ``CleanConfig.rulesets_dir``), "No
ruleset", the built-in ones ("litmetrics-1"...) and the uploaded ones. Use chooses one; Delete
removes a saved file after asking (``ruleset.delete_ruleset``); Remove forgets an uploaded one.
When the one in use goes, the page goes back to "No ruleset". Below them: "Use its column
rules", Load (an uploader), Download and, last, Save: over the file of the saved ruleset in use
(``ruleset.update_ruleset``), or for any other, a dialog that asks for a name and writes
``<rulesets_dir>/<name>.json`` (``ruleset.save_ruleset``) with the general rules and the
column rules in use (only those this dataset checks), as the user picks.

Then the general rules in use, one card each, with the button that edits them. The dot of a
card (``rule_card``, also used by ``column_rules``) is green while its rule is active, yellow
when it is but matches nothing, and gray when it is turned off in Steps; a rule turned off is
still part of the ruleset, so it is saved and downloaded with the others.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import streamlit as st

from litmetrics.config import CleanConfig
from litmetrics.core.clean import domain, phrasing
from litmetrics.core.clean.engine import Step, steps_by_rule
from litmetrics.core.clean.ruleset import (
    EMPTY,
    Ruleset,
    RulesetError,
    built_in_ruleset,
    built_in_rulesets,
    delete_ruleset,
    empty_ruleset,
    file_stem,
    load_ruleset,
    parse_ruleset,
    ruleset_json,
    ruleset_path,
    save_ruleset,
    update_ruleset,
    user_rulesets,
)
from litmetrics.ui import lists, state, text
from litmetrics.ui.pages.clean import rules_editor

_CFG = CleanConfig
# The ruleset without rules: the one chosen until the user picks another. The others are
# "builtin:<name>", "file:<stem>" (saved) and "session:<stem>" (uploaded).
_NONE = "none"
# The ruleset box of the side panel (an expander): header and CSS class.
_BOX = "clean_ruleset_box"
# Option "Use its column rules": whether taking a ruleset loads its column rules.
_IMPORT_COLUMNS = "clean_ruleset_import_columns"
# Uploader of a ruleset file.
_UPLOADER = "clean_ruleset_upload"
# Name a ruleset is offered to be saved as when it has none of its own (a built-in one).
_NEW_NAME = "my ruleset"
# How each kind of message is shown.
_SHOW = {"error": st.error, "warning": st.warning, "info": st.info, "success": st.success}


def _folder() -> Path:
    return Path(_CFG.rulesets_dir).expanduser()


def _choices() -> list[str]:
    """Ids of every ruleset that can be chosen: saved, none, built-in, uploaded."""
    return [
        *(f"file:{stem}" for stem in user_rulesets(_folder())),
        _NONE,
        *(f"builtin:{name}" for name in built_in_rulesets()),
        *(f"session:{stem}" for stem in state.get_clean_rulesets()),
    ]


def _read(chosen: str) -> Ruleset:
    """The ruleset of id ``chosen``.

    Raises:
        RulesetError: Its file cannot be read or is not a valid ruleset.
    """
    kind, _, name = chosen.partition(":")
    if kind == "file":
        return load_ruleset(_folder() / f"{name}.json")
    if kind == "session":
        return parse_ruleset(state.get_clean_rulesets()[name], f"{name}.json")
    if kind == "builtin":
        return built_in_ruleset(name)
    return empty_ruleset()


def _import_columns() -> bool:
    """Whether taking a ruleset loads its column rules (the option of the box)."""
    state.restore_widget(_IMPORT_COLUMNS, True)
    return bool(state.get_widget(_IMPORT_COLUMNS))


# Before the run


def prepare(
    dataset_id: str, rules_df: Callable[[Ruleset], pd.DataFrame]
) -> tuple[Ruleset, str | None]:
    """The ruleset the run uses (the copy being edited), and why the chosen ruleset could not
    be taken, if it could not (the copy then stays as it was).

    ``rules_df`` gives the dataset as the column rules see it with a ruleset
    (``Cleaner.rules_frame``): which of its column rules this dataset can check is decided on
    it, after Types made text numbers or true/false, not on the dataset as loaded.
    """
    if state.get_clean_chosen() not in _choices():
        state.set_clean_chosen(_NONE)  # its file was removed (from another tab, or by hand)
    chosen = state.get_clean_chosen()
    columns = _import_columns()
    error = None
    try:
        if state.clean_draft_source() != chosen:
            _take(_read(chosen), chosen, columns, dataset_id, rules_df)
        elif state.clean_draft_columns() != columns:
            _switch_columns(_read(chosen), columns, dataset_id, rules_df)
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


# Side panel


def draw(
    draft: Ruleset, error: str | None, dataset_df: pd.DataFrame, steps: tuple[Step, ...]
) -> None:
    """The ruleset box and the general rules of ``draft`` with their Edit button.
    ``dataset_df`` is the dataset as the column rules see it: which of them it can check.
    ``steps`` are those of the run: which rules matched something."""
    for level, message in state.pop_clean_messages():
        _SHOW[level](text.md(message))
    chosen = state.get_clean_chosen()
    edited = not error and _edited(draft, chosen, dataset_df)
    if _box(draft, chosen, edited):  # out of the box: its rerun draws the dialog
        _save_dialog(draft)
    if error:
        st.error(f"This ruleset cannot be used:\n\n```\n{error}\n```", icon=":material/error:")
    _rules(draft, steps)


def _box(draft: Ruleset, chosen: str, edited: bool) -> bool:
    """The ruleset box: its header names the ruleset in use, "Edited" at its end when the
    rules differ from it; inside, every ruleset (the one in use first) and what can be done
    with them. Returns whether the Save dialog is to be opened."""
    rows = _rows(chosen)
    title = next((row.title for row in rows if row.id == chosen), draft.name)
    badge = " :orange-badge[:material/edit: Edited]" if edited else ""
    # A new header (another ruleset, "Edited") is a new expander for Streamlit, closed by
    # default: it opens as the user left it (``_box_toggled``).
    with st.expander(f"**{text.md(title)}**{badge}", state.clean_box_open(),
                     icon=":material/rule:", key=_BOX, on_change=_box_toggled):  # fmt: skip
        for i, row in enumerate(rows):
            _row(i, row, row.id == chosen)
        state.kept_widget(
            st.checkbox, "Use its column rules", key=_IMPORT_COLUMNS, default=True,
            help="Whether choosing or loading a ruleset also loads its column rules (those "
            "this dataset can check). Off, the column rules in use stay as they are; turning "
            "it off now takes out those the chosen ruleset brought.",
        )  # fmt: skip
        st.file_uploader(
            "Load a ruleset (JSON)", type=["json"], key=_UPLOADER, on_change=_uploaded,
            help="A ruleset saved or downloaded from this page.",
        )  # fmt: skip
        _download(draft)
        return _save_button(chosen, edited)


def _box_toggled() -> None:
    """Remember whether the user opened or closed the ruleset box (its ``on_change``)."""
    state.set_clean_box_open(bool(state.widget_value(_BOX)))


def _save_button(chosen: str, edited: bool) -> bool:
    """Save: writes the changes over the file of the saved ruleset in use (disabled while
    there are none); for any other ruleset, asks for a name. Returns whether the Save dialog
    is to be opened."""
    kind, _, stem = chosen.partition(":")
    if kind == "file":
        st.button(
            "Save", icon=":material/save:", type="primary", width="stretch",
            key="clean_ruleset_save", disabled=not edited, on_click=_update, args=(stem,),
            help=f"Write the changes to {stem}.json.",
        )  # fmt: skip
        return False
    return st.button(
        "Save", icon=":material/save:", type="primary", width="stretch",
        key="clean_ruleset_save", help="Save the rules in use as a new ruleset.",
    )  # fmt: skip


def _edited(draft: Ruleset, chosen: str, dataset_df: pd.DataFrame) -> bool:
    """Whether the rules in use differ from those the chosen ruleset gives this dataset: its
    general rules, its limits, or its column rules that ``dataset_df`` can check (only when
    they are used: "Use its column rules")."""
    try:
        source = _read(chosen)
    except RulesetError:
        return False
    if (draft.rules, draft.limits) != (source.rules, source.limits):
        return True
    if not state.clean_draft_columns():
        return False
    expected, _ = domain.applicable(source.column_rules, dataset_df)
    return state.get_clean_domain() != expected


def _rules(draft: Ruleset, steps: tuple[Step, ...]) -> None:
    """The general rules in use, one card each in the order they are tried, under a header
    with their count and the button that edits them."""
    with st.container(horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):  # fmt: skip
        st.markdown(f"**General rules** :gray[{len(draft.rules)}]", width="content")
        if st.button(
            "Edit", icon=":material/edit:", type="tertiary", key="clean_rules_edit",
            on_click=rules_editor.open_editor, args=(draft,),
        ):  # fmt: skip
            rules_editor.editor(draft)
    if not draft.rules:
        empty_state("clean_rules_empty", "None yet: every finding takes its default.")
    off = state.get_clean_rules_off()
    for i, (rule, decided) in enumerate(steps_by_rule(draft, steps)):
        # The sentence, with the rule as written in the editor in its tooltip.
        rule_card(
            "general", i, phrasing.rule_sentence(rule), on=rule.text not in off,
            matched=bool(decided), help=text.code(rule.text),
        )  # fmt: skip


def rule_card(
    kind: str,
    i: int,
    sentence: phrasing.Sentence,
    *,
    on: bool,
    matched: bool,
    help: str | None = None,
) -> None:
    """Rule ``i`` of ``kind`` ("general" or "column") as a card: its sentence, with ``help`` as
    its tooltip. The stylesheet draws a dot at its right edge from its key: gray when the rule
    is turned off, else green, or yellow when it matches nothing."""
    mark = "off_" if not on else "" if matched else "idle_"
    with st.container(border=True, key=f"clean_{kind}_rule_{mark}{i}"):
        st.markdown(sentence_md(sentence), help=help)


def empty_state(key: str, message: str) -> None:
    """A list of rules with none yet: ``message`` in a dashed zone, as the file uploader's."""
    with st.container(border=True, key=key):
        st.caption(message)


def sentence_md(sentence: phrasing.Sentence) -> str:
    """Markdown of a rule's sentence: verb and values in bold, column names as gray badges
    (as in the titles of the feed), the rest as written."""
    pieces = []
    for part in sentence:
        shown_text = text.md(part.text)
        match part.role:
            case "verb" | "value":
                pieces.append(f"**{shown_text}**")
            case "column":
                pieces.append(f":gray-badge[{shown_text}]")
            case _:
                pieces.append(shown_text)
    return "".join(pieces)


# Actions (callbacks and dialogs)


def _uploaded() -> None:
    """Keep the uploaded ruleset in the session and choose it, or say why it cannot be used."""
    file = state.widget_value(_UPLOADER)
    if file is None:
        return
    data = file.getvalue().decode("utf-8", errors="replace")
    try:
        ruleset = parse_ruleset(data, file.name)
    except RulesetError as error:
        state.set_clean_messages([("error", str(error))])
        return
    name = Path(file.name).stem
    state.add_clean_ruleset(name, data)
    state.set_clean_chosen(f"session:{name}")
    state.set_clean_messages([("success", f"Loaded {ruleset.name} ({len(ruleset.rules)} rules).")])


def _download(draft: Ruleset) -> None:
    """The ruleset in use, with the column rules in use, as a JSON file: unlike Save, out of
    litmetrics' folder (to keep elsewhere or share). Disabled while no rule is in use: an
    empty file says nothing that "No ruleset" does not."""
    ruleset = replace(draft, column_rules=state.get_clean_domain())
    try:
        stem = file_stem(draft.name)  # a built-in name is refused: offered as a new one
    except RulesetError:
        stem = file_stem(_NEW_NAME)
    empty = not ruleset.rules and not ruleset.column_rules
    st.download_button(
        "Download", lambda: ruleset_json(ruleset), f"{stem}.json", "application/json",
        icon=":material/download:", on_click="ignore", width="stretch",
        key="clean_ruleset_download", disabled=empty,
    )  # fmt: skip


# The rulesets of the box


@dataclass(frozen=True)
class _Row:
    """A ruleset of the box: its id (what it can be done with: its kind), its name and a
    short description."""

    id: str
    title: str
    caption: str


def _rows(chosen: str) -> list[_Row]:
    """Every ruleset that can be chosen, the one in use (``chosen``) first."""
    rows = []
    for selector_id in _choices():
        kind, _, name = selector_id.partition(":")
        if kind == "file":
            rows.append(_described(selector_id, name, "saved"))
        elif kind == "session":
            rows.append(_described(selector_id, name, "uploaded"))
        elif kind == "builtin":
            rows.append(_described(selector_id, name, "built in"))
        else:
            rows.append(_Row(selector_id, EMPTY, "Every finding takes its default"))
    return sorted(rows, key=lambda row: row.id != chosen)  # stable: the rest keep their order


def _described(selector_id: str, name: str, where: str) -> _Row:
    """Row of a ruleset read from its file: its name and how many rules it has, short for
    the narrow panel. One that cannot be read says so (it can still be deleted; choosing it
    shows why)."""
    try:
        ruleset = _read(selector_id)
    except RulesetError:
        return _Row(selector_id, name, f"Cannot be read · {where}")
    general, column = len(ruleset.rules), len(ruleset.column_rules)
    rules = "rule" if column == 1 else "rules"
    return _Row(selector_id, ruleset.name, f"{general} general · {column} column {rules} · {where}")


def _row(i: int, row: _Row, active: bool) -> None:
    """One ruleset of the box, as the datasets in memory of the Load page (``ui/lists.py``):
    Use, and Delete for a saved one or Remove for an uploaded one. Button keys carry the
    ruleset's id, so they follow it when the one in use moves to the top."""
    kind, _, stem = row.id.partition(":")
    with lists.item_row(f"clean_ruleset_row_{i}", row.title, row.caption, active):
        st.button(
            "Use", icon=":material/check:", key=f"clean_use_{row.id}", disabled=active,
            on_click=state.set_clean_chosen, args=(row.id,),
        )  # fmt: skip
        if kind == "file":
            # Opened from the script, not from ``on_click``: a dialog needs the rerun.
            if st.button("Delete", icon=":material/delete:", type="tertiary",
                         key=f"clean_delete_{row.id}"):  # fmt: skip
                _confirm_delete(stem)
        elif kind == "session":
            st.button(
                "Remove", icon=":material/close:", type="tertiary",
                key=f"clean_remove_{row.id}", on_click=_remove_uploaded, args=(stem,),
                help="Forget it in this session. Its file, wherever you keep it, stays.",
            )  # fmt: skip


def _remove_uploaded(stem: str) -> None:
    """Forget an uploaded ruleset; when it is the one chosen, the page goes back to
    "No ruleset" (callback of its Remove button)."""
    state.remove_clean_ruleset(stem)
    if state.get_clean_chosen() == f"session:{stem}":
        state.set_clean_chosen(_NONE)


@st.dialog("Delete ruleset", icon=":material/delete:")
def _confirm_delete(stem: str) -> None:
    """Ask before deleting the file of a saved ruleset."""
    st.markdown(
        f"{text.md(stem)}.json is deleted from {text.md(_CFG.rulesets_dir)}. This cannot be undone."
    )
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Cancel", key="clean_delete_cancel"):
            st.rerun()
        # Deleted in the callback, which runs on any rerun; ``st.rerun`` only closes the dialog.
        if st.button("Delete", type="primary", key="clean_delete_confirm",
                     on_click=_delete_saved, args=(stem,)):  # fmt: skip
            st.rerun()


def _delete_saved(stem: str) -> None:
    """Delete a saved ruleset's file; when it is the one chosen, the page goes back to
    "No ruleset". What happened is shown in the panel."""
    try:
        delete_ruleset(_folder(), stem)
    except RulesetError as error:
        state.set_clean_messages([("error", f"Not deleted: {error}")])
        return
    if state.get_clean_chosen() == f"file:{stem}":
        state.set_clean_chosen(_NONE)
    state.set_clean_messages([("success", f"Deleted {stem}.json.")])


def _update(stem: str) -> None:
    """Write the rules in use over the file of the saved ruleset in use (callback of Save):
    its general rules and limits as edited, and the column rules in use, as the Save dialog
    does by default. The ruleset stays chosen, no longer edited."""
    draft = state.get_clean_draft()
    if draft is None:
        return
    ruleset = replace(draft, column_rules=state.get_clean_domain())
    path = _folder() / f"{stem}.json"
    try:
        update_ruleset(ruleset, path)
    except RulesetError as error:
        state.set_clean_messages([("error", f"Not saved: {error}")])
        return
    if not state.clean_draft_columns():  # as if taken now: its column rules not loaded
        ruleset = replace(ruleset, column_rules=())
    state.set_clean_draft(ruleset, f"file:{stem}")
    state.set_clean_messages([("success", f"Saved {path.name}.")])


# Keys of the fields of the Save dialog.
_SAVE_NAME, _SAVE_DESCRIPTION = "clean_save_name", "clean_save_description"
_SAVE_GENERAL, _SAVE_COLUMNS, _SAVE_REPLACE = (
    "clean_save_general", "clean_save_columns", "clean_save_replace",
)  # fmt: skip
_SAVE_CONFIRM = "clean_save_confirm"


@st.dialog("Save ruleset", icon=":material/save:")
def _save_dialog(draft: Ruleset) -> None:
    """Name, description and which rules to save; asks before replacing a file."""
    if state.get_widget(_SAVE_CONFIRM):
        # Saved by the button's callback: rerun the whole page, which closes the dialog. Not
        # from the button's own return: once the file exists it is drawn disabled (False).
        st.rerun()
    default = _free_name() if _built_in_name(draft.name) else draft.name
    description = "" if draft.name == EMPTY else draft.description
    name = st.text_input("Name", value=default, key=_SAVE_NAME)
    st.text_input("Description", value=description, key=_SAVE_DESCRIPTION)
    st.checkbox(
        f"General rules ({len(draft.rules)})", value=True, key=_SAVE_GENERAL,
        help="Also those turned off in Steps: loaded again, they are on.",
    )  # fmt: skip
    st.checkbox(
        f"Column rules of this dataset ({len(state.get_clean_domain())})",
        value=True,
        key=_SAVE_COLUMNS,
        help="Only those this dataset checks: rules of the ruleset left out are not saved. "
        "Also those turned off in Steps: loaded again, they are on.",
    )
    try:
        path = ruleset_path(_folder(), name)
    except RulesetError as error:
        st.error(text.md(str(error)), icon=":material/error:")
        return
    replacing = False
    if path.exists():
        st.warning(f"{text.md(path.name)} exists in {text.md(_CFG.rulesets_dir)}.")
        replacing = st.checkbox("Replace it", key=_SAVE_REPLACE)
    st.caption(f"Saved as {text.md(str(path))}")
    st.button(
        "Save", icon=":material/save:", type="primary", key=_SAVE_CONFIRM,
        disabled=path.exists() and not replacing, on_click=_save, args=(draft,),
    )  # fmt: skip


def _free_name() -> str:
    """The name offered for a ruleset with none of its own: "my ruleset", or "my ruleset 2"...
    when a file already takes it, so Save is not disabled from the start."""
    taken = set(user_rulesets(_folder()))
    if file_stem(_NEW_NAME) not in taken:
        return _NEW_NAME
    number = 2
    while file_stem(f"{_NEW_NAME} {number}") in taken:
        number += 1
    return f"{_NEW_NAME} {number}"


def _built_in_name(name: str) -> bool:
    """Whether ``name`` is a built-in ruleset's ("No ruleset", "litmetrics-1"...), which no
    saved file may take."""
    try:
        file_stem(name)
    except RulesetError:
        return True
    return False


def _save(draft: Ruleset) -> None:
    """Write the ruleset as the dialog says and choose it (a callback: it reads the fields from
    the state). What happened is shown in the panel."""
    ruleset = Ruleset(
        (state.get_widget(_SAVE_NAME) or "").strip(),
        draft.rules if state.get_widget(_SAVE_GENERAL) else (),
        draft.limits,
        (state.get_widget(_SAVE_DESCRIPTION) or "").strip(),
        state.get_clean_domain() if state.get_widget(_SAVE_COLUMNS) else (),
    )
    try:
        path = save_ruleset(ruleset, _folder(), overwrite=bool(state.get_widget(_SAVE_REPLACE)))
    except (RulesetError, FileExistsError) as error:
        state.set_clean_messages([("error", f"Not saved: {error}")])
        return
    chosen = f"file:{path.stem}"
    if not state.clean_draft_columns():  # as if taken now: its column rules not loaded
        ruleset = replace(ruleset, column_rules=())
    state.set_clean_draft(ruleset, chosen)
    state.set_clean_chosen(chosen)
    state.set_clean_messages([("success", f"Saved as {path}.")])
