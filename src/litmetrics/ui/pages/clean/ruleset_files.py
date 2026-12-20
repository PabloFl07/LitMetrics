"""The files of the ruleset box: load one, download the rules in use, save and delete.

Save writes over the file of the saved ruleset in use (``ruleset.update_ruleset``), or for any
other, a dialog asks for a name and writes ``<rulesets_dir>/<name>.json``
(``ruleset.save_ruleset``) with the general rules and the column rules in use (only those this
dataset checks), as the user picks. When the ruleset in use is deleted, the page goes back to
"No ruleset". What happened is shown in the panel (``state.set_clean_messages``).
"""

from dataclasses import replace
from pathlib import Path

import streamlit as st

from litmetrics.config import CleanConfig
from litmetrics.core.clean.ruleset import (
    EMPTY,
    Ruleset,
    RulesetError,
    delete_ruleset,
    file_stem,
    parse_ruleset,
    ruleset_json,
    ruleset_path,
    save_ruleset,
    update_ruleset,
    user_rulesets,
)
from litmetrics.ui import state, text
from litmetrics.ui.pages.clean import ruleset_source

# Uploader of a ruleset file.
_UPLOADER = "clean_ruleset_upload"
# Name a ruleset is offered to be saved as when it has none of its own (a built-in one).
_NEW_NAME = "my ruleset"
# Keys of the fields of the Save dialog.
_SAVE_NAME, _SAVE_DESCRIPTION = "clean_save_name", "clean_save_description"
_SAVE_GENERAL, _SAVE_COLUMNS, _SAVE_REPLACE = (
    "clean_save_general", "clean_save_columns", "clean_save_replace",
)  # fmt: skip
_SAVE_CONFIRM = "clean_save_confirm"


def uploader() -> None:
    """Loads a ruleset file of the user."""
    st.file_uploader(
        "Load a ruleset (JSON)", type=["json"], key=_UPLOADER, on_change=_uploaded,
        help="A ruleset saved or downloaded from this page.",
    )  # fmt: skip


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


def download(draft: Ruleset) -> None:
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


def save_button(chosen: str, edited: bool) -> bool:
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


# Deleting


def remove_uploaded(stem: str) -> None:
    """Forget an uploaded ruleset; when it is the one chosen, the page goes back to
    "No ruleset" (callback of its Remove button)."""
    state.remove_clean_ruleset(stem)
    if state.get_clean_chosen() == f"session:{stem}":
        state.set_clean_chosen(ruleset_source.NONE)


@st.dialog("Delete ruleset", icon=":material/delete:")
def confirm_delete(stem: str) -> None:
    """Ask before deleting the file of a saved ruleset."""
    where = text.md(CleanConfig.rulesets_dir)
    st.markdown(f"{text.md(stem)}.json is deleted from {where}. This cannot be undone.")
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
        delete_ruleset(ruleset_source.folder(), stem)
    except RulesetError as error:
        state.set_clean_messages([("error", f"Not deleted: {error}")])
        return
    if state.get_clean_chosen() == f"file:{stem}":
        state.set_clean_chosen(ruleset_source.NONE)
    state.set_clean_messages([("success", f"Deleted {stem}.json.")])


# Saving


def _update(stem: str) -> None:
    """Write the rules in use over the file of the saved ruleset in use (callback of Save):
    its general rules and limits as edited, and the column rules in use, as the Save dialog
    does by default. The ruleset stays chosen, no longer edited."""
    draft = state.get_clean_draft()
    if draft is None:
        return
    ruleset = replace(draft, column_rules=state.get_clean_domain())
    path = ruleset_source.folder() / f"{stem}.json"
    try:
        update_ruleset(ruleset, path)
    except RulesetError as error:
        state.set_clean_messages([("error", f"Not saved: {error}")])
        return
    if not state.clean_draft_columns():  # as if taken now: its column rules not loaded
        ruleset = replace(ruleset, column_rules=())
    state.set_clean_draft(ruleset, f"file:{stem}")
    state.set_clean_messages([("success", f"Saved {path.name}.")])


@st.dialog("Save ruleset", icon=":material/save:")
def save_dialog(draft: Ruleset) -> None:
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
        path = ruleset_path(ruleset_source.folder(), name)
    except RulesetError as error:
        st.error(text.md(str(error)), icon=":material/error:")
        return
    replacing = False
    if path.exists():
        st.warning(f"{text.md(path.name)} exists in {text.md(CleanConfig.rulesets_dir)}.")
        replacing = st.checkbox("Replace it", key=_SAVE_REPLACE)
    st.caption(f"Saved as {text.md(str(path))}")
    st.button(
        "Save", icon=":material/save:", type="primary", key=_SAVE_CONFIRM,
        disabled=path.exists() and not replacing, on_click=_save, args=(draft,),
    )  # fmt: skip


def _free_name() -> str:
    """The name offered for a ruleset with none of its own: "my ruleset", or "my ruleset 2"...
    when a file already takes it, so Save is not disabled from the start."""
    taken = set(user_rulesets(ruleset_source.folder()))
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
        path = save_ruleset(
            ruleset, ruleset_source.folder(), overwrite=bool(state.get_widget(_SAVE_REPLACE))
        )
    except (RulesetError, FileExistsError) as error:
        state.set_clean_messages([("error", f"Not saved: {error}")])
        return
    chosen = f"file:{path.stem}"
    if not state.clean_draft_columns():  # as if taken now: its column rules not loaded
        ruleset = replace(ruleset, column_rules=())
    state.set_clean_draft(ruleset, chosen)
    state.set_clean_chosen(chosen)
    state.set_clean_messages([("success", f"Saved as {path}.")])
