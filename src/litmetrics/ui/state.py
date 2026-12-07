"""Single access point to st.session_state. No other module reads or writes it directly.

Keeping every key here means the rest of the app uses typed functions instead of strings, and
the rules about what is cleared when the dataset changes live in one place.

State kept per browser session:
    dataset     The active ``LoadedDataset``, or None.
    dataset_id  Content hash of the active dataset (see ``compute_dataset_id``).
    upload_id   Id of the last upload of the Load page that was processed (Streamlit's
                ``file_id``), so the file still in the uploader is not read again on reruns.
    source_id   Id of the last read that was done (an upload, or the upload plus the part read
                for files with several datasets), to skip it on later reruns.
    read_error  Reads that could not be done: read id -> message. One per read, so two failed
                reads (a broken upload and an empty table) do not overwrite each other and
                both stay unread.
    multipart   The active file with several datasets (``Source``, ``Parts``), or None. Its
                bytes stay in the session so another dataset can be read after the uploader
                forgot the file (it does when the user visits another page). Opening one of
                its datasets from memory opens it again (``reopen_multipart``).
    part        Dataset of that file picked by the user (None: the first one).
    part_ids    Datasets of that file read in this session: dataset id -> name of the part.
                Tells which part the active dataset is, even with another version of a file
                of the same name in memory.
    schema      Semantic types of the active dataset. Cleared when the dataset changes.
    skipped     Columns the user left out of Profile and Visualization. Cleared when the
                dataset changes.
    widget_prefs  Last value of the remembered widgets (``kept_widget``), by widget key.
                Streamlit drops the state of a widget that is not drawn in a run; these come
                back when it is drawn again (the options of a chart kind after drawing another
                kind, or after visiting another page). Those of ``WIDGET_PREFIX`` widgets are
                cleared when the dataset changes, like the widgets.
    chart_uploads  Chart configurations loaded so far in Visualization: part of the key of
                its uploader, which gets a new key after each load so it empties.
    chart_messages  What the last chart configuration load said, shown once.
    chart_filters  Ids of the row filters of the Visualization editor, in the order they are
                drawn. Each id names the widgets of one filter (its column and its values).
                Cleared when the dataset changes, like those widgets.
    clean_decisions  Cleaning page: the user's decision for each finding (finding key ->
                action id). Cleared when the dataset changes: keys name its columns.
    clean_domain  Cleaning page: the column rules checked on the active dataset (``Check``s).
                Cleared when the dataset changes.
    clean_domain_editor  Rows of the column rules editor: one id per rule, in order. Each id
                names the widgets of one rule. Cleared when the dataset changes.
    clean_domain_for  Id of the dataset the ruleset's column rules were last loaded for; None
                after the dataset changes, so the page loads those the new one can check.
    clean_left_out  Column rules of the ruleset the active dataset cannot check, one message
                each (rule and reason).
    clean_rulesets  Rulesets uploaded in this session: file stem -> JSON text. Kept when the
                dataset changes: a ruleset works on any dataset.
    clean_draft  The ruleset being edited (``Ruleset``): taken from the chosen one, changed by
                the rules editor, used by every run. The chosen ruleset is not changed until it
                is saved. Kept when the dataset changes.
    clean_chosen  Id of the ruleset chosen in the Cleaning panel: "none" (the default, no
                rules), "builtin:<name>", "file:<stem>" or "session:<stem>". Kept when the
                dataset changes.
    clean_box_open  Whether the ruleset box of the Cleaning panel is open: its header changes
                with the ruleset in use, which makes Streamlit draw a new, closed expander.
    clean_draft_source  Id of the ruleset ``clean_draft`` was taken from: when the
                choice differs, the page takes the chosen ruleset again.
    clean_draft_columns  Whether ``clean_draft`` was taken with the column rules of its
                ruleset (the "Use its column rules" option): when the option differs, the
                page loads them or takes them out.
    clean_rules_off  General rules of ``clean_draft`` turned off in Steps, by their sentence
                (``Rule.text``). Apart from the ruleset: turning one off does not edit it and
                is not saved with it. Cleared when another ruleset is chosen, kept when the
                dataset changes; a rule edited or removed leaves it.
    clean_checks_off  Column rules of ``clean_domain`` turned off in Steps, by their text
                (``Check.text``); not saved either. Cleared when the dataset changes or the
                ruleset chosen brings its own; a rule edited or removed leaves it.
    clean_messages  What the last ruleset action said (``(level, text)``), shown once.
    clean_editor  Rows of the general rules editor: one id per rule, in order. Each id
                names the widgets of one rule.
    clean_editor_next  Last id given to a row of either rules editor.
    compare_with  Id of the dataset in memory the Compare page compares the active one with
                (B), or None. Kept when the active dataset changes: the user often loads a
                new file to compare it with the one before.
    compare_swapped  Whether Compare shows B as the reference (A) and the active dataset as
                B. Back to False whenever A or B changes: a swap belongs to one pair.
    compare_column  Column shown in the detail of Compare, or None (the most changed one). A
                ``WIDGET_PREFIX`` key: it names a column, so it is cleared with the dataset.

The active dataset changes on a new read (``set_dataset``), when the user picks one kept in
memory (``switch_dataset``) or removes it (``clear_dataset``).
"""

from collections.abc import Callable, Iterable
from typing import Any

import streamlit as st

from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import Ruleset
from litmetrics.core.io.base import LoadedDataset, Source
from litmetrics.core.io.formats import Parts
from litmetrics.core.schema import Schema

# Keys

_DATASET = "dataset"
_DATASET_ID = "dataset_id"
_UPLOAD_ID = "upload_id"
_SOURCE_ID = "source_id"
_READ_ERROR = "read_error"
_SCHEMA = "schema"
_SKIPPED = "skipped_columns"
_WIDGET_PREFS = "widget_prefs"
_CHART_UPLOADS = "chart_config_uploads"
_CHART_MESSAGES = "chart_config_messages"
_CHART_FILTERS = "chart_filters"
_CLEAN_DECISIONS = "clean_decisions"
_CLEAN_DOMAIN = "clean_domain"
_CLEAN_DOMAIN_EDITOR = "clean_domain_editor"
_CLEAN_RULESETS = "clean_rulesets"
_CLEAN_DOMAIN_FOR = "clean_domain_for"
_CLEAN_LEFT_OUT = "clean_left_out"
_CLEAN_DRAFT = "clean_draft"
_CLEAN_DRAFT_SOURCE = "clean_draft_source"
_CLEAN_CHOSEN = "clean_chosen"
_CLEAN_BOX_OPEN = "clean_box_open"
_CLEAN_DRAFT_COLUMNS = "clean_draft_columns"
_CLEAN_RULES_OFF = "clean_rules_off"
_CLEAN_CHECKS_OFF = "clean_checks_off"
_CLEAN_MESSAGES = "clean_messages"
_CLEAN_EDITOR = "clean_editor"
_CLEAN_EDITOR_NEXT = "clean_editor_next"
_COMPARE_WITH = "compare_with"
_COMPARE_SWAPPED = "compare_swapped"

_MULTIPART = "multipart"
_PART = "part"
_PART_IDS = "part_ids"

# Key of the sidebar selector of the active dataset. Not WIDGET_PREFIX: it lists datasets, not
# columns, and is set to the active dataset before every draw (``sync_switcher``).
SWITCHER_WIDGET = "dataset_switcher"

# Key of the sidebar selector of the dataset of a file with several (a table). Like
# SWITCHER_WIDGET, set to the active one before every draw (``sync_part_switcher``).
PART_SWITCHER_WIDGET = "part_switcher"

# Key of the selector of B in the Compare page. Not WIDGET_PREFIX: it lists datasets, not
# columns; set to ``compare_with`` before every draw (``sync_compare_switcher``).
COMPARE_WIDGET = "compare_with_selector"

# Widgets whose value depends on the columns of the dataset use this prefix,
# so they are cleared when a new dataset is loaded.
WIDGET_PREFIX = "w_"

# Column picked in Compare. Not a widget, but it names a column: cleared like one.
_COMPARE_COLUMN = WIDGET_PREFIX + "compare_column"


# Initialization


def init_state() -> None:
    """Fill the missing keys. Called on every rerun from app.py.

    Existing values are kept, so it is safe to call it on every rerun.
    """
    for key, value in _defaults().items():
        if key not in st.session_state:
            st.session_state[key] = value


def _defaults() -> dict[str, Any]:
    return {
        _DATASET: None,
        _DATASET_ID: None,
        _UPLOAD_ID: None,
        _SOURCE_ID: None,
        _READ_ERROR: {},
        _MULTIPART: None,
        _PART: None,
        _PART_IDS: {},
        _SCHEMA: None,
        _SKIPPED: (),
        _WIDGET_PREFS: {},
        _CHART_UPLOADS: 0,
        _CHART_MESSAGES: (),
        _CHART_FILTERS: (),
        _CLEAN_DECISIONS: {},
        _CLEAN_DOMAIN: (),
        _CLEAN_DOMAIN_EDITOR: (),
        _CLEAN_RULESETS: {},
        _CLEAN_DOMAIN_FOR: None,
        _CLEAN_LEFT_OUT: (),
        _CLEAN_DRAFT: None,
        _CLEAN_DRAFT_SOURCE: None,
        _CLEAN_CHOSEN: "none",
        _CLEAN_BOX_OPEN: False,
        _CLEAN_DRAFT_COLUMNS: True,
        _CLEAN_RULES_OFF: frozenset(),
        _CLEAN_CHECKS_OFF: frozenset(),
        _CLEAN_MESSAGES: (),
        _CLEAN_EDITOR: (),
        _CLEAN_EDITOR_NEXT: 0,
        _COMPARE_WITH: None,
        _COMPARE_SWAPPED: False,
        _COMPARE_COLUMN: None,
    }


# Dataset: changing it (used by the load page)


def upload_changed(upload_id: str) -> bool:
    """Whether upload ``upload_id`` (the file in the uploader) was not processed yet.

    Kept apart from the reads (``source_changed``): reading a table, or opening a dataset
    from memory, must not make the file still in the uploader look new and be read again.
    """
    return st.session_state[_UPLOAD_ID] != upload_id


def mark_upload(upload_id: str) -> None:
    """Record that upload ``upload_id`` was processed (read, listed, or failed)."""
    st.session_state[_UPLOAD_ID] = upload_id


def mark_read(source_id: str) -> None:
    """Record read ``source_id`` as done without reading: its dataset is already active."""
    st.session_state[_SOURCE_ID] = source_id


def source_changed(source_id: str) -> bool:
    """Cheap check, done on every rerun, to know whether the file has to be read again.

    Streamlit reruns the page on every interaction while the file stays in the uploader, so
    without this check the file would be hashed and parsed again each time.
    """
    return st.session_state[_SOURCE_ID] != source_id


def set_dataset(dataset: LoadedDataset, dataset_id: str, source_id: str) -> bool:
    """Make ``dataset`` the active one. Return False if it was already active (same content).

    The upload is always marked as processed. The state that depends on the dataset (schema,
    column widgets) is only reset when the content is new, so uploading the same file again
    keeps the user's choices.
    """
    st.session_state[_SOURCE_ID] = source_id
    if st.session_state[_DATASET_ID] == dataset_id:
        return False
    _reset_dependent_state()
    st.session_state[_DATASET] = dataset
    st.session_state[_DATASET_ID] = dataset_id
    return True


def switch_dataset(dataset: LoadedDataset, dataset_id: str, schema: Schema) -> None:
    """Make a dataset kept in memory the active one, without reading any file.

    ``source_id`` is kept: the last read stays done, so ``reading.read_chosen_part`` does not
    read the table picked again and take the place of the dataset chosen. Does nothing if it
    is already active.
    """
    if st.session_state[_DATASET_ID] == dataset_id:
        return
    _reset_dependent_state()
    st.session_state[_DATASET] = dataset
    st.session_state[_DATASET_ID] = dataset_id
    st.session_state[_SCHEMA] = schema


def clear_dataset() -> None:
    """Leave the session with no active dataset (it was dropped from memory).

    The upload stays processed, so the file still in the uploader is not read again.
    """
    _reset_dependent_state()
    st.session_state[_DATASET] = None
    st.session_state[_DATASET_ID] = None


def get_read_error(source_id: str) -> str | None:
    """Message of the error of read ``source_id``, if reading it already failed."""
    return st.session_state[_READ_ERROR].get(source_id)


def set_read_error(source_id: str, message: str) -> None:
    """Remember that read ``source_id`` could not be done, so it is not tried again.

    Kept per read: a later failure of another read does not make this one be tried again.
    """
    st.session_state[_READ_ERROR] = {**st.session_state[_READ_ERROR], source_id: message}


# File with several datasets (tables of a database): kept so its selector outlives the uploader


def get_multipart() -> tuple[Source, Parts] | None:
    """The active file with several datasets and its datasets, or None (``set_multipart``)."""
    return st.session_state[_MULTIPART]


def set_multipart(source: Source, parts: Parts) -> None:
    """Keep ``source`` and its datasets, so another one can be read after leaving the page.

    The uploader forgets its file when another page is shown; without the bytes kept here,
    picking another table would need the file uploaded again. The previous choice of dataset
    is forgotten: the new file starts from its first one.
    """
    st.session_state[_MULTIPART] = (source, parts)
    st.session_state[_PART] = None
    st.session_state[_PART_IDS] = {}


def clear_multipart() -> None:
    """Forget the file with several datasets, and its bytes (a single-dataset file replaced it)."""
    st.session_state[_MULTIPART] = None
    st.session_state[_PART] = None
    st.session_state[_PART_IDS] = {}


def close_multipart() -> None:
    """Close the file with several datasets on the user's request, freeing its bytes.

    Its upload is marked as processed: if the file is still in the uploader, it is not listed
    and read again (which would open it back). The active dataset, if it is one of its
    datasets, stays. The datasets read from it still keep the file in memory
    (``LibraryEntry.file``): it is freed when they leave it.
    """
    if (multipart := st.session_state[_MULTIPART]) is None:
        return
    mark_upload(multipart[0].source_id)
    clear_multipart()


def reopen_multipart(source: Source, parts: Parts, part: str, dataset_id: str) -> None:
    """Open again ``source``, kept in memory with dataset ``dataset_id`` (its part ``part``).

    The file becomes the active file with several, with ``part`` picked. The parts already
    known stay when it is the file already open (the same upload).
    """
    current = st.session_state[_MULTIPART]
    if current is None or current[0].source_id != source.source_id:
        st.session_state[_PART_IDS] = {}
    st.session_state[_MULTIPART] = (source, parts)
    st.session_state[_PART] = part
    set_part_id(part, dataset_id)


def get_part() -> str | None:
    """Dataset of the active file with several picked by the user, or None (the first one)."""
    return st.session_state[_PART]


def set_part_id(name: str, dataset_id: str) -> None:
    """Remember that part ``name`` of the active file with several is dataset ``dataset_id``."""
    st.session_state[_PART_IDS] = {**st.session_state[_PART_IDS], dataset_id: name}


def part_of(dataset_id: str | None) -> str | None:
    """Part of the active file with several that is dataset ``dataset_id``, or None.

    None as well for a dataset of another file, even one with the same name: only the parts
    read from the file kept now are known (``set_part_id``).
    """
    return st.session_state[_PART_IDS].get(dataset_id)


def choose_part(name: str) -> None:
    """Pick dataset ``name`` of the active file with several, to read it on the next rerun.

    The last read is forgotten, so the dataset is read even if it was the last one read (the
    user may have switched to another dataset since): the read is a cache hit. The upload
    itself is not read again: it has its own marker (``upload_changed``).
    """
    st.session_state[_PART] = name
    st.session_state[_SOURCE_ID] = None


# Dataset: reading it (used by every page)


def get_dataset() -> LoadedDataset | None:
    return st.session_state[_DATASET]


def require_dataset() -> LoadedDataset:
    """Active dataset, for pages that cannot work without one.

    Raises:
        RuntimeError: No dataset is loaded. Pages should check ``get_dataset()`` first and
            show a message instead.
    """
    dataset = st.session_state[_DATASET]
    if dataset is None:
        raise RuntimeError("No dataset loaded")
    return dataset


def get_dataset_id() -> str | None:
    return st.session_state[_DATASET_ID]


def require_dataset_id() -> str:
    """Id of the active dataset, for code that runs only when one is loaded.

    Raises:
        RuntimeError: No dataset is loaded.
    """
    dataset_id = st.session_state[_DATASET_ID]
    if dataset_id is None:
        raise RuntimeError("No dataset loaded")
    return dataset_id


# Schema


def get_schema() -> Schema | None:
    return st.session_state[_SCHEMA]


def require_schema() -> Schema:
    """Schema of the active dataset, for code that runs only when one is loaded.

    Raises:
        RuntimeError: No schema was set (the Load page sets it with the dataset).
    """
    schema = st.session_state[_SCHEMA]
    if schema is None:
        raise RuntimeError("No schema for the active dataset")
    return schema


def set_schema(schema: Schema) -> None:
    st.session_state[_SCHEMA] = schema


# Columns left out of Profile and Visualization


def get_skipped_columns() -> tuple[str, ...]:
    """Columns the user chose to skip (phone numbers, codes...), in dataset order."""
    return st.session_state[_SKIPPED]


def set_skipped_columns(names: Iterable[str]) -> None:
    st.session_state[_SKIPPED] = tuple(names)


# Widgets


def widget_key(name: str) -> str:
    """Key for a widget that depends on the dataset columns (e.g. a column selector).

    Use it as ``key=state.widget_key("x_axis")`` so the widget is cleared with the dataset.
    """
    return WIDGET_PREFIX + name


def widget_value(key: str) -> Any:
    """Current value of widget ``key``, for its ``on_change`` callback."""
    return st.session_state[key]


def has_widget(key: str) -> bool:
    """Whether widget ``key`` has a value in this run."""
    return key in st.session_state


def get_widget(key: str) -> Any:
    """Value of widget ``key``, or None if it has none."""
    return st.session_state.get(key)


def set_widget(key: str, value: Any) -> None:
    """Change widget ``key``. Only from a callback, or before the widget is drawn in this run."""
    st.session_state[key] = value


# Remembered widgets: their value survives runs where they are not drawn


def _prefs() -> dict[str, Any]:
    return st.session_state[_WIDGET_PREFS]


def restore_widget(key: str, default: Any = None) -> None:
    """Before drawing widget ``key``: give it its remembered value if Streamlit dropped it,
    else ``default`` the first time (None: leave it to the widget).
    """
    if key in st.session_state:
        return
    prefs = _prefs()
    if key in prefs:
        st.session_state[key] = prefs[key]
    elif default is not None:
        st.session_state[key] = default


def remember_widget(key: str, value: Any) -> None:
    """Keep the value widget ``key`` was drawn with, for when it is drawn again."""
    _prefs()[key] = value


def put_widget(key: str, value: Any) -> None:
    """Give widget ``key`` the value ``value`` now and when it is drawn again. Only from a
    callback, or before the widget is drawn.
    """
    st.session_state[key] = value
    _prefs()[key] = value


def forget_widgets(keys: Iterable[str]) -> None:
    """Drop widgets ``keys`` and their remembered values: drawn again, they take their
    defaults. Only from a callback (or for widgets not drawn yet in this run).
    """
    prefs = _prefs()
    for key in keys:
        st.session_state.pop(key, None)
        prefs.pop(key, None)


def kept_widget[T](
    draw: Callable[..., T], label: str, *args: Any, key: str, default: Any = None, **kwargs: Any
) -> T:
    """``draw(label, *args, key=key, **kwargs)`` with the value it had the last time it was
    drawn, or ``default`` the first time.

    Never pass the default to the widget itself (``value=``, ``default=``): with a value
    already in its state Streamlit warns.
    """
    restore_widget(key, default)
    value = draw(label, *args, key=key, **kwargs)
    remember_widget(key, value)
    return value


# Chart configurations loaded in Visualization


def chart_config_uploads() -> int:
    """Chart configurations loaded so far: part of the key of the uploader."""
    return st.session_state[_CHART_UPLOADS]


def count_chart_config_upload() -> None:
    """One more configuration loaded: the uploader gets a new key, and so empties."""
    st.session_state[_CHART_UPLOADS] += 1


def set_chart_config_messages(messages: Iterable[tuple[str, str]]) -> None:
    """What the last configuration load said, as ``(level, text)``: error, warning, success."""
    st.session_state[_CHART_MESSAGES] = tuple(messages)


def pop_chart_config_messages() -> tuple[tuple[str, str], ...]:
    """The messages of the last configuration load, once: they are cleared."""
    messages = st.session_state[_CHART_MESSAGES]
    st.session_state[_CHART_MESSAGES] = ()
    return messages


# Row filters of Visualization


def get_chart_filters() -> tuple[int, ...]:
    """Ids of the row filters of the chart editor, in the order they are drawn."""
    return st.session_state[_CHART_FILTERS]


def set_chart_filters(ids: Iterable[int]) -> None:
    """Replace the row filters of the chart editor. Only from a callback, or before drawing."""
    st.session_state[_CHART_FILTERS] = tuple(ids)


# Compare: the dataset compared with the active one, and their order


def get_compare_with() -> str | None:
    """Id of the dataset Compare compares the active one with (B), or None."""
    return st.session_state[_COMPARE_WITH]


def set_compare_with(dataset_id: str | None) -> None:
    """Compare the active dataset with ``dataset_id``. A new B undoes a swap."""
    if st.session_state[_COMPARE_WITH] != dataset_id:
        st.session_state[_COMPARE_SWAPPED] = False
    st.session_state[_COMPARE_WITH] = dataset_id


def is_compare_swapped() -> bool:
    """Whether Compare takes B as the reference (A) and the active dataset as B."""
    return st.session_state[_COMPARE_SWAPPED]


def swap_compare() -> None:
    """Swap A and B in Compare. The active dataset does not change."""
    st.session_state[_COMPARE_SWAPPED] = not st.session_state[_COMPARE_SWAPPED]


def get_compare_column() -> str | None:
    """Column shown in the detail of Compare, or None when the user has not picked one."""
    # get: the key is dropped with the dataset and only filled again on the next run.
    return st.session_state.get(_COMPARE_COLUMN)


def set_compare_column(name: str) -> None:
    """Show column ``name`` in the detail of Compare."""
    st.session_state[_COMPARE_COLUMN] = name


def sync_compare_switcher() -> None:
    """Point the selector of B at ``compare_with``. Call it before drawing the selector."""
    st.session_state[COMPARE_WIDGET] = st.session_state[_COMPARE_WITH]


def sync_switcher() -> None:
    """Point the sidebar selector at the active dataset. Call it before drawing the selector.

    The active dataset also changes from the Load page; without this the selector would keep
    showing the one picked before.
    """
    st.session_state[SWITCHER_WIDGET] = st.session_state[_DATASET_ID]


def sync_part_switcher(part: str) -> None:
    """Point the sidebar selector of tables at ``part``, the active one. Call it before drawing.

    The active table also changes from the Load page and from the datasets in memory.
    """
    st.session_state[PART_SWITCHER_WIDGET] = part


# Cleaning page


def get_clean_decisions() -> dict[str, str]:
    """The user's decisions on the findings of the Cleaning page: finding key -> action id."""
    return dict(st.session_state[_CLEAN_DECISIONS])


def set_clean_decision(finding: str, action: str | None) -> None:
    """Decide ``finding`` (an action id), or forget its decision (None: the ruleset decides)."""
    decisions = dict(st.session_state[_CLEAN_DECISIONS])
    if action is None:
        decisions.pop(finding, None)
    else:
        decisions[finding] = action
    st.session_state[_CLEAN_DECISIONS] = decisions


def clear_clean_decisions() -> None:
    st.session_state[_CLEAN_DECISIONS] = {}


def get_clean_domain() -> tuple[Check, ...]:
    """Column rules checked on the active dataset, in the order the user wrote them."""
    return st.session_state[_CLEAN_DOMAIN]


def set_clean_domain(checks: Iterable[Check]) -> None:
    """Apply new column rules. Rules turned off that are no longer there are forgotten."""
    checks = tuple(checks)
    st.session_state[_CLEAN_DOMAIN] = checks
    st.session_state[_CLEAN_CHECKS_OFF] &= {check.text for check in checks}


def get_clean_checks_off() -> frozenset[str]:
    """The column rules turned off, by their text (``Check.text``)."""
    return st.session_state[_CLEAN_CHECKS_OFF]


def set_clean_check_on(check: str, on: bool) -> None:
    """Turn the column rule with text ``check`` on or off."""
    off = st.session_state[_CLEAN_CHECKS_OFF]
    st.session_state[_CLEAN_CHECKS_OFF] = off - {check} if on else off | {check}


def clear_clean_checks_off() -> None:
    """Turn every column rule on."""
    st.session_state[_CLEAN_CHECKS_OFF] = frozenset()


def get_domain_editor() -> tuple[int, ...]:
    """Rows of the column rules editor: one id per rule, in order."""
    return st.session_state[_CLEAN_DOMAIN_EDITOR]


def set_domain_editor(rows: tuple[int, ...]) -> None:
    st.session_state[_CLEAN_DOMAIN_EDITOR] = rows


def clean_domain_for() -> str | None:
    """Id of the dataset the ruleset's column rules were last loaded for, or None."""
    return st.session_state[_CLEAN_DOMAIN_FOR]


def set_clean_domain_for(dataset_id: str, left_out: Iterable[str]) -> None:
    """Record that the ruleset's column rules were loaded for ``dataset_id``, and why each of
    ``left_out`` was not."""
    st.session_state[_CLEAN_DOMAIN_FOR] = dataset_id
    st.session_state[_CLEAN_LEFT_OUT] = tuple(left_out)


def get_clean_left_out() -> tuple[str, ...]:
    """Column rules of the ruleset the active dataset cannot check: rule and reason each."""
    return st.session_state[_CLEAN_LEFT_OUT]


def get_clean_rulesets() -> dict[str, str]:
    """Rulesets uploaded in this session: file stem -> JSON text."""
    return dict(st.session_state[_CLEAN_RULESETS])


def add_clean_ruleset(name: str, text: str) -> None:
    st.session_state[_CLEAN_RULESETS] = {**st.session_state[_CLEAN_RULESETS], name: text}


def remove_clean_ruleset(name: str) -> None:
    """Forget the uploaded ruleset ``name``; nothing if it is not there."""
    rulesets = dict(st.session_state[_CLEAN_RULESETS])
    rulesets.pop(name, None)
    st.session_state[_CLEAN_RULESETS] = rulesets


def get_clean_draft() -> Ruleset | None:
    """The ruleset being edited, or None before the Cleaning page took one."""
    return st.session_state[_CLEAN_DRAFT]


def get_clean_chosen() -> str:
    """Id of the ruleset chosen in the Cleaning panel ("none", "file:<stem>"...)."""
    return st.session_state[_CLEAN_CHOSEN]


def set_clean_chosen(chosen: str) -> None:
    st.session_state[_CLEAN_CHOSEN] = chosen


def clean_box_open() -> bool:
    """Whether the ruleset box of the Cleaning panel is open."""
    return st.session_state[_CLEAN_BOX_OPEN]


def set_clean_box_open(open_: bool) -> None:
    st.session_state[_CLEAN_BOX_OPEN] = open_


def clean_draft_source() -> str | None:
    """Selector id of the ruleset the draft was taken from, or None."""
    return st.session_state[_CLEAN_DRAFT_SOURCE]


def set_clean_draft(ruleset: Ruleset, source: str | None = None) -> None:
    """Make ``ruleset`` the one being edited; ``source`` is the selector id it was taken
    from (None: the same as before, an edit). Rules turned off that it no longer has are
    forgotten."""
    st.session_state[_CLEAN_DRAFT] = ruleset
    st.session_state[_CLEAN_RULES_OFF] &= {rule.text for rule in ruleset.rules}
    if source is not None:
        st.session_state[_CLEAN_DRAFT_SOURCE] = source


def clean_draft_columns() -> bool:
    """Whether the draft was taken with the column rules of its ruleset."""
    return st.session_state[_CLEAN_DRAFT_COLUMNS]


def set_clean_draft_columns(columns: bool) -> None:
    st.session_state[_CLEAN_DRAFT_COLUMNS] = columns


def get_clean_rules_off() -> frozenset[str]:
    """The general rules turned off, by their sentence (``Rule.text``)."""
    return st.session_state[_CLEAN_RULES_OFF]


def set_clean_rule_on(rule: str, on: bool) -> None:
    """Turn the general rule with sentence ``rule`` on or off."""
    off = st.session_state[_CLEAN_RULES_OFF]
    st.session_state[_CLEAN_RULES_OFF] = off - {rule} if on else off | {rule}


def clear_clean_rules_off() -> None:
    """Turn every general rule on."""
    st.session_state[_CLEAN_RULES_OFF] = frozenset()


def set_clean_messages(messages: Iterable[tuple[str, str]]) -> None:
    """What a ruleset action said, as ``(level, text)``: error, warning, info or success."""
    st.session_state[_CLEAN_MESSAGES] = tuple(messages)


def pop_clean_messages() -> tuple[tuple[str, str], ...]:
    """The messages of the last ruleset action, once: they are cleared."""
    messages = st.session_state[_CLEAN_MESSAGES]
    st.session_state[_CLEAN_MESSAGES] = ()
    return messages


def get_rule_editor() -> tuple[int, ...]:
    """Rows of the general rules editor: one id per rule, in order. Each id names the widgets
    of its rule."""
    return st.session_state[_CLEAN_EDITOR]


def set_rule_editor(rows: tuple[int, ...]) -> None:
    st.session_state[_CLEAN_EDITOR] = rows


def new_editor_id() -> int:
    """An id no row of a rules editor has used in this session: names its widgets."""
    st.session_state[_CLEAN_EDITOR_NEXT] += 1
    return st.session_state[_CLEAN_EDITOR_NEXT]


# Internal helpers


def _reset_dependent_state() -> None:
    """Clear everything derived from the active dataset."""
    st.session_state[_SCHEMA] = None
    st.session_state[_SKIPPED] = ()
    st.session_state[_CHART_FILTERS] = ()
    st.session_state[_CLEAN_DECISIONS] = {}
    st.session_state[_CLEAN_DOMAIN] = ()
    st.session_state[_CLEAN_CHECKS_OFF] = frozenset()
    st.session_state[_CLEAN_DOMAIN_EDITOR] = ()
    st.session_state[_CLEAN_DOMAIN_FOR] = None
    st.session_state[_CLEAN_LEFT_OUT] = ()
    # A new A: a swap belongs to the pair it was made on. B is kept.
    st.session_state[_COMPARE_SWAPPED] = False
    st.session_state[_WIDGET_PREFS] = {
        k: v for k, v in _prefs().items() if not k.startswith(WIDGET_PREFIX)
    }
    # list(): the keys cannot be deleted while iterating over them.
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(WIDGET_PREFIX):
            del st.session_state[key]
