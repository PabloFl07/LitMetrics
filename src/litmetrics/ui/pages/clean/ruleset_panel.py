"""The ruleset of the Cleaning page: which one is chosen, the copy being edited, and the files.

``prepare`` runs before the cleaning, without drawing anything: when the selector names
another ruleset than the one the copy was taken from, it takes that ruleset (its general rules
and limits, and the column rules this dataset can check; a ruleset without column rules keeps
the ones in use), and when the dataset changed it loads the ruleset's column rules for it.

``draw`` is the ruleset part of the side panel: a header with an "Edited" badge, the selector
with a menu (Load, Save as, Download), and the general rules in use, one card each, with the
button that edits them. The dot of a card (``rule_card``, also used by ``column_rules``) is green
while its rule is active, yellow when it is but matches nothing, and gray when it is turned off
in Steps; a rule turned off is still part of the ruleset, so it is saved and downloaded with the
others.
Saving writes ``CleanConfig.rulesets_dir/<name>.json`` (``ruleset.save_ruleset``) with the
general rules and the column rules in use (only those this dataset checks), as the user picks.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from litmetrics.config import CleanConfig
from litmetrics.core.clean import domain, phrasing
from litmetrics.core.clean.engine import Step, steps_by_rule
from litmetrics.core.clean.ruleset import (
    STANDARD,
    Ruleset,
    RulesetError,
    file_stem,
    load_ruleset,
    parse_ruleset,
    ruleset_json,
    ruleset_path,
    save_ruleset,
    standard_ruleset,
    user_rulesets,
)
from litmetrics.ui import state, text
from litmetrics.ui.pages.clean import rules_editor

_CFG = CleanConfig
# Ruleset selector: not a WIDGET_PREFIX key, a ruleset works on any dataset.
_SELECTOR = "clean_ruleset"
_STANDARD = f"builtin:{STANDARD}"
# Uploader of a ruleset file.
_UPLOADER = "clean_ruleset_upload"
# Name a ruleset is offered to be saved as when it has none of its own (the built-in one).
_NEW_NAME = "my ruleset"
# How each kind of message is shown.
_SHOW = {"error": st.error, "warning": st.warning, "info": st.info, "success": st.success}


def _folder() -> Path:
    return Path(_CFG.rulesets_dir).expanduser()


def _options() -> dict[str, str]:
    """Selector id -> label of every ruleset that can be chosen."""
    labels = {_STANDARD: "standard (built in)"}
    labels |= {f"file:{name}": f"{name} (saved)" for name in user_rulesets(_folder())}
    labels |= {f"session:{name}": f"{name} (uploaded)" for name in state.get_clean_rulesets()}
    return labels


def _read(chosen: str) -> Ruleset:
    """The ruleset of selector id ``chosen``.

    Raises:
        RulesetError: Its file cannot be read or is not a valid ruleset.
    """
    kind, _, name = chosen.partition(":")
    if kind == "file":
        return load_ruleset(_folder() / f"{name}.json")
    if kind == "session":
        return parse_ruleset(state.get_clean_rulesets()[name], f"{name}.json")
    return standard_ruleset()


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
    state.restore_widget(_SELECTOR, _STANDARD)
    if state.get_widget(_SELECTOR) not in _options():
        state.put_widget(_SELECTOR, _STANDARD)  # its file was removed; not drawn yet
    chosen = state.get_widget(_SELECTOR)
    error = None
    if state.clean_draft_source() != chosen:
        try:
            _take(_read(chosen), chosen, dataset_id, rules_df)
        except RulesetError as failure:
            error = str(failure)
    draft = state.get_clean_draft()
    if draft is None:  # the chosen ruleset failed on the first visit
        draft = standard_ruleset()
        state.set_clean_draft(draft)
    if state.clean_domain_for() != dataset_id:
        # A new dataset: the rules of the ruleset it can check (the old ones were dropped).
        kept, left_out = domain.applicable(draft.column_rules, rules_df(draft))
        state.set_clean_domain(kept)
        state.set_clean_domain_for(dataset_id, left_out)
    return draft, error


def _take(
    ruleset: Ruleset, chosen: str, dataset_id: str, rules_df: Callable[[Ruleset], pd.DataFrame]
) -> None:
    """Make ``ruleset`` the one being edited, with all its rules on. Its column rules
    replace those in use, keeping only those the dataset can check; a ruleset without any
    keeps those in use."""
    state.clear_clean_rules_off()  # before rules_df: rules turned off change what it gives
    state.set_clean_draft(ruleset, chosen)
    if ruleset.column_rules or state.clean_domain_for() != dataset_id:
        kept, left_out = domain.applicable(ruleset.column_rules, rules_df(ruleset))
        state.clear_clean_checks_off()
        state.set_clean_domain(kept)
        state.set_clean_domain_for(dataset_id, left_out)


# Side panel


def draw(
    draft: Ruleset, error: str | None, dataset_df: pd.DataFrame, steps: tuple[Step, ...]
) -> None:
    """Header, selector with its menu, and the general rules of ``draft`` with their Edit
    button. ``dataset_df`` is the dataset as the column rules see it: which of them it can
    check. ``steps`` are those of the run: which rules matched something."""
    for level, message in state.pop_clean_messages():
        _SHOW[level](text.md(message))
    labels = _options()
    # prepare() has set the selector: its value is known before it is drawn.
    chosen = state.get_widget(_SELECTOR)
    with st.container(horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center"):  # fmt: skip
        st.markdown("Ruleset", width="content")
        if not error and _edited(draft, chosen, dataset_df):
            st.badge("Edited", icon=":material/edit:", color="orange",
                     help="The rules in use differ from the ruleset chosen: save it to keep "
                     "the changes.")  # fmt: skip
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        state.kept_widget(
            st.selectbox, "Ruleset", list(labels), key=_SELECTOR, default=_STANDARD,
            format_func=labels.__getitem__, label_visibility="collapsed",
        )  # fmt: skip
        save = _menu(draft)
    if save:  # out of the menu: a dialog is not opened from inside a popover
        _save_dialog(draft)
    if error:
        st.error(f"This ruleset cannot be used:\n\n```\n{error}\n```", icon=":material/error:")
    _rules(draft, steps)


def _menu(draft: Ruleset) -> bool:
    """The "..." menu: Load (an uploader), Save as and Download. Returns whether Save as was
    clicked."""
    with st.popover("", icon=":material/more_horiz:", key="clean_ruleset_menu",
                    help="Load, save or download the ruleset"):  # fmt: skip
        st.file_uploader(
            "Load a ruleset (JSON)", type=["json"], key=_UPLOADER, on_change=_uploaded,
            help="A ruleset saved or downloaded from this page.",
        )  # fmt: skip
        save = st.button(
            "Save as", icon=":material/save:", width="stretch", key="clean_ruleset_save"
        )
        _download(draft)
        st.caption(f"Saved in {text.md(_CFG.rulesets_dir)}")
    return save


def _edited(draft: Ruleset, chosen: str, dataset_df: pd.DataFrame) -> bool:
    """Whether the rules in use differ from those the chosen ruleset gives this dataset: its
    general rules, its limits, or its column rules that ``dataset_df`` can check."""
    try:
        source = _read(chosen)
    except RulesetError:
        return False
    if (draft.rules, draft.limits) != (source.rules, source.limits):
        return True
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
    state.put_widget(_SELECTOR, f"session:{name}")
    state.set_clean_messages([("success", f"Loaded {ruleset.name} ({len(ruleset.rules)} rules).")])


def _download(draft: Ruleset) -> None:
    """The ruleset in use, with the column rules in use, as a JSON file."""
    ruleset = replace(draft, column_rules=state.get_clean_domain())
    try:
        stem = file_stem(draft.name)
    except RulesetError:
        stem = file_stem(_NEW_NAME)
    st.download_button(
        "Download", lambda: ruleset_json(ruleset), f"{stem}.json", "application/json",
        icon=":material/download:", on_click="ignore", width="stretch",
        key="clean_ruleset_download",
        help="The ruleset as a JSON file, to keep elsewhere or share. Load it here again.",
    )  # fmt: skip


# Keys of the fields of the Save as dialog.
_SAVE_NAME, _SAVE_DESCRIPTION = "clean_save_name", "clean_save_description"
_SAVE_GENERAL, _SAVE_COLUMNS, _SAVE_REPLACE = (
    "clean_save_general", "clean_save_columns", "clean_save_replace",
)  # fmt: skip
_SAVE_CONFIRM = "clean_save_confirm"


@st.dialog("Save ruleset as", icon=":material/save:")
def _save_dialog(draft: Ruleset) -> None:
    """Name, description and which rules to save; asks before replacing a file."""
    if state.get_widget(_SAVE_CONFIRM):
        # Saved by the button's callback: rerun the whole page, which closes the dialog. Not
        # from the button's own return: once the file exists it is drawn disabled (False).
        st.rerun()
    default = _NEW_NAME if draft.name == STANDARD else draft.name
    name = st.text_input("Name", value=default, key=_SAVE_NAME)
    st.text_input("Description", value=draft.description, key=_SAVE_DESCRIPTION)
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
    state.set_clean_draft(ruleset, chosen)
    state.put_widget(_SELECTOR, chosen)
    state.set_clean_messages([("success", f"Saved as {path}.")])
