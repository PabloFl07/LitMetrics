"""The Cleaning page: the user's decisions, the column rules of the dataset, the ruleset being
edited and the rows of the rule editors.
"""

from collections.abc import Iterable

from litmetrics.core.clean.ops import Check
from litmetrics.core.clean.ruleset import Ruleset
from litmetrics.ui.state.slots import Slot

# The user's decision for each finding: finding key -> action id. Keys name columns.
_CLEAN_DECISIONS: Slot[dict[str, str]] = Slot("clean_decisions", {}, per_dataset=True)

# Column rules

# Those checked on the active dataset.
_CLEAN_DOMAIN: Slot[tuple[Check, ...]] = Slot("clean_domain", (), per_dataset=True)
# Id of the dataset the ruleset's column rules were last loaded for; None after the dataset
# changes, so the page loads those the new one can check.
_CLEAN_DOMAIN_FOR: Slot[str | None] = Slot("clean_domain_for", None, per_dataset=True)
# Column rules of the ruleset the active dataset cannot check, one message each (rule and reason).
_CLEAN_LEFT_OUT: Slot[tuple[str, ...]] = Slot("clean_left_out", (), per_dataset=True)
# Those turned off in Steps, by their text (``Check.text``); not saved with the ruleset. Cleared
# also when the ruleset chosen brings its own; a rule edited or removed leaves it.
_CLEAN_CHECKS_OFF: Slot[frozenset[str]] = Slot("clean_checks_off", frozenset(), per_dataset=True)

# Ruleset. Kept when the dataset changes: a ruleset works on any dataset.

# Rulesets uploaded in this session: file stem -> JSON text.
_CLEAN_RULESETS: Slot[dict[str, str]] = Slot("clean_rulesets", {})
# The ruleset being edited: taken from the chosen one, changed by the rules editor, used by every
# run. The chosen ruleset is not changed until it is saved.
_CLEAN_DRAFT: Slot[Ruleset | None] = Slot("clean_draft", None)
# Id of the ruleset chosen in the panel: "none" (no rules), "builtin:<name>", "file:<stem>" or
# "session:<stem>".
_CLEAN_CHOSEN: Slot[str] = Slot("clean_chosen", "none")
# Id of the ruleset the draft was taken from: when the choice differs, the page takes the chosen
# ruleset again.
_CLEAN_DRAFT_SOURCE: Slot[str | None] = Slot("clean_draft_source", None)
# Whether the draft was taken with the column rules of its ruleset (the "Use its column rules"
# option): when the option differs, the page loads them or takes them out.
_CLEAN_DRAFT_COLUMNS: Slot[bool] = Slot("clean_draft_columns", True)
# General rules of the draft turned off in Steps, by their sentence (``Rule.text``). Apart from
# the ruleset: turning one off does not edit it and is not saved with it. Cleared when another
# ruleset is chosen; a rule edited or removed leaves it.
_CLEAN_RULES_OFF: Slot[frozenset[str]] = Slot("clean_rules_off", frozenset())
# Whether the ruleset box is open: its header changes with the ruleset in use, which makes
# Streamlit draw a new, closed expander.
_CLEAN_BOX_OPEN: Slot[bool] = Slot("clean_box_open", False)
# What the last ruleset action said (``(level, text)``), shown once.
_CLEAN_MESSAGES: Slot[tuple[tuple[str, str], ...]] = Slot("clean_messages", ())

# Rule editors: one id per rule, in order. Each id names the widgets of one rule.

_CLEAN_EDITOR: Slot[tuple[int, ...]] = Slot("clean_editor", ())
_CLEAN_DOMAIN_EDITOR: Slot[tuple[int, ...]] = Slot("clean_domain_editor", (), per_dataset=True)
# Last id given to a row of either editor.
_CLEAN_EDITOR_NEXT: Slot[int] = Slot("clean_editor_next", 0)


# Decisions


def get_clean_decisions() -> dict[str, str]:
    """The user's decisions on the findings of the Cleaning page: finding key -> action id."""
    return dict(_CLEAN_DECISIONS.get())


def set_clean_decision(finding: str, action: str | None) -> None:
    """Decide ``finding`` (an action id), or forget its decision (None: the ruleset decides)."""
    decisions = dict(_CLEAN_DECISIONS.get())
    if action is None:
        decisions.pop(finding, None)
    else:
        decisions[finding] = action
    _CLEAN_DECISIONS.set(decisions)


def clear_clean_decisions() -> None:
    _CLEAN_DECISIONS.set({})


# Column rules


def get_clean_domain() -> tuple[Check, ...]:
    """Column rules checked on the active dataset, in the order the user wrote them."""
    return _CLEAN_DOMAIN.get()


def set_clean_domain(checks: Iterable[Check]) -> None:
    """Apply new column rules. Rules turned off that are no longer there are forgotten."""
    checks = tuple(checks)
    _CLEAN_DOMAIN.set(checks)
    _CLEAN_CHECKS_OFF.set(_CLEAN_CHECKS_OFF.get() & {check.text for check in checks})


def get_clean_checks_off() -> frozenset[str]:
    """The column rules turned off, by their text (``Check.text``)."""
    return _CLEAN_CHECKS_OFF.get()


def set_clean_check_on(check: str, on: bool) -> None:
    """Turn the column rule with text ``check`` on or off."""
    off = _CLEAN_CHECKS_OFF.get()
    _CLEAN_CHECKS_OFF.set(off - {check} if on else off | {check})


def clear_clean_checks_off() -> None:
    """Turn every column rule on."""
    _CLEAN_CHECKS_OFF.set(frozenset())


def clean_domain_for() -> str | None:
    """Id of the dataset the ruleset's column rules were last loaded for, or None."""
    return _CLEAN_DOMAIN_FOR.get()


def set_clean_domain_for(dataset_id: str, left_out: Iterable[str]) -> None:
    """Record that the ruleset's column rules were loaded for ``dataset_id``, and why each of
    ``left_out`` was not."""
    _CLEAN_DOMAIN_FOR.set(dataset_id)
    _CLEAN_LEFT_OUT.set(tuple(left_out))


def get_clean_left_out() -> tuple[str, ...]:
    """Column rules of the ruleset the active dataset cannot check: rule and reason each."""
    return _CLEAN_LEFT_OUT.get()


# Ruleset


def get_clean_rulesets() -> dict[str, str]:
    """Rulesets uploaded in this session: file stem -> JSON text."""
    return dict(_CLEAN_RULESETS.get())


def add_clean_ruleset(name: str, text: str) -> None:
    _CLEAN_RULESETS.set({**_CLEAN_RULESETS.get(), name: text})


def remove_clean_ruleset(name: str) -> None:
    """Forget the uploaded ruleset ``name``; nothing if it is not there."""
    rulesets = dict(_CLEAN_RULESETS.get())
    rulesets.pop(name, None)
    _CLEAN_RULESETS.set(rulesets)


def get_clean_draft() -> Ruleset | None:
    """The ruleset being edited, or None before the Cleaning page took one."""
    return _CLEAN_DRAFT.get()


def set_clean_draft(ruleset: Ruleset, source: str | None = None) -> None:
    """Make ``ruleset`` the one being edited; ``source`` is the selector id it was taken
    from (None: the same as before, an edit). Rules turned off that it no longer has are
    forgotten."""
    _CLEAN_DRAFT.set(ruleset)
    _CLEAN_RULES_OFF.set(_CLEAN_RULES_OFF.get() & {rule.text for rule in ruleset.rules})
    if source is not None:
        _CLEAN_DRAFT_SOURCE.set(source)


def clean_draft_source() -> str | None:
    """Selector id of the ruleset the draft was taken from, or None."""
    return _CLEAN_DRAFT_SOURCE.get()


def clean_draft_columns() -> bool:
    """Whether the draft was taken with the column rules of its ruleset."""
    return _CLEAN_DRAFT_COLUMNS.get()


def set_clean_draft_columns(columns: bool) -> None:
    _CLEAN_DRAFT_COLUMNS.set(columns)


def get_clean_chosen() -> str:
    """Id of the ruleset chosen in the Cleaning panel ("none", "file:<stem>"...)."""
    return _CLEAN_CHOSEN.get()


def set_clean_chosen(chosen: str) -> None:
    _CLEAN_CHOSEN.set(chosen)


def get_clean_rules_off() -> frozenset[str]:
    """The general rules turned off, by their sentence (``Rule.text``)."""
    return _CLEAN_RULES_OFF.get()


def set_clean_rule_on(rule: str, on: bool) -> None:
    """Turn the general rule with sentence ``rule`` on or off."""
    off = _CLEAN_RULES_OFF.get()
    _CLEAN_RULES_OFF.set(off - {rule} if on else off | {rule})


def clear_clean_rules_off() -> None:
    """Turn every general rule on."""
    _CLEAN_RULES_OFF.set(frozenset())


def clean_box_open() -> bool:
    """Whether the ruleset box of the Cleaning panel is open."""
    return _CLEAN_BOX_OPEN.get()


def set_clean_box_open(open_: bool) -> None:
    _CLEAN_BOX_OPEN.set(open_)


def set_clean_messages(messages: Iterable[tuple[str, str]]) -> None:
    """What a ruleset action said, as ``(level, text)``: error, warning, info or success."""
    _CLEAN_MESSAGES.set(tuple(messages))


def pop_clean_messages() -> tuple[tuple[str, str], ...]:
    """The messages of the last ruleset action, once: they are cleared."""
    messages = _CLEAN_MESSAGES.get()
    _CLEAN_MESSAGES.set(())
    return messages


# Rule editors


def get_rule_editor() -> tuple[int, ...]:
    """Rows of the general rules editor: one id per rule, in order. Each id names the widgets
    of its rule."""
    return _CLEAN_EDITOR.get()


def set_rule_editor(rows: tuple[int, ...]) -> None:
    _CLEAN_EDITOR.set(rows)


def get_domain_editor() -> tuple[int, ...]:
    """Rows of the column rules editor: one id per rule, in order."""
    return _CLEAN_DOMAIN_EDITOR.get()


def set_domain_editor(rows: tuple[int, ...]) -> None:
    _CLEAN_DOMAIN_EDITOR.set(rows)


def new_editor_id() -> int:
    """An id no row of a rules editor has used in this session: names its widgets."""
    _CLEAN_EDITOR_NEXT.set(_CLEAN_EDITOR_NEXT.get() + 1)
    return _CLEAN_EDITOR_NEXT.get()
