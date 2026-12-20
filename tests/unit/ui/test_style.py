"""Unit tests of ``ui/style.py`` and of the stylesheets of the style variants."""

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from litmetrics.config import StyleConfig
from litmetrics.ui import style

# Stylesheets of single pages, loaded by every variant.
PAGES = ["styles_clean.css", "styles_pages.css"]
# Variants that load styles_base.css before their own stylesheet.
SHARED = [0, 1, 2, 3]


def _rules(text: str) -> set[str]:
    """Top-level rules of a stylesheet, without comments and with normalized spaces."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    rules, depth, start = set(), 0, 0
    for i, char in enumerate(text):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                rules.add(re.sub(r"\s+", " ", text[start : i + 1]).strip())
                start = i + 1
    return rules


@pytest.mark.parametrize("number", SHARED)
def test_shared_variants_load_the_base_first(number):
    """Shared variants load ``styles_base.css`` first, and every file exists.

    Case: the base loads after the variant and overrides it, or a file is missing.
    Affects: ui/style.py (stylesheets), ui/styles/
    How: lists the stylesheets of each shared variant.
    """
    paths = style.stylesheets(number)
    assert paths[0].name == "styles_base.css"
    assert all(p.is_file() for p in paths)


@pytest.mark.parametrize("number", StyleConfig.standalone_variants)
def test_standalone_variants_skip_the_base(number):
    """Standalone variants load the rules of the pages and their own stylesheet, not the base.

    Case: the base rules leak into a variant designed without them, or a page loses its layout
    (sticky panel of Cleaning, rows of Compare) in a standalone variant.
    Affects: ui/style.py (stylesheets), config.py (StyleConfig.standalone_variants)
    How: lists the stylesheets of each standalone variant.
    """
    names = [p.name for p in style.stylesheets(number)]
    assert names == [*PAGES, f"styles_{number}.css"]


@pytest.mark.parametrize("number", [*SHARED, *StyleConfig.standalone_variants])
@pytest.mark.parametrize("page", PAGES)
def test_no_stylesheet_repeats_a_rule_of_a_page(number, page):
    """The rules of a page live only in the stylesheet of the pages.

    Case: a Cleaning or Compare rule copied into the base or into a variant (as variant 4 once
    had to, being standalone) is later changed in one copy only, and the variants drift apart.
    Affects: ui/style.py (stylesheets), ui/styles/styles_clean.css, ui/styles/styles_pages.css
    and every other stylesheet
    How: compares the top-level rules of the file with those of every other stylesheet the
    variant loads.
    """
    paths = style.stylesheets(number)
    own = next(p for p in paths if p.name == page)
    shared = _rules(own.read_text(encoding="utf-8"))
    for path in paths:
        if path != own:
            assert not shared & _rules(path.read_text(encoding="utf-8")), path.name


@pytest.mark.parametrize("number", SHARED)
def test_variants_do_not_repeat_a_shared_rule(number):
    """No variant repeats a rule that is in ``styles_base.css``.

    Case: a rule copied into each variant is later fixed in one place only.
    Affects: ui/styles/styles_base.css, ui/styles/styles_<n>.css
    How: compares the top-level rules of the base and of each variant.
    """
    base = _rules(style.stylesheets(number)[0].read_text(encoding="utf-8"))
    own = _rules(style.stylesheet(number).read_text(encoding="utf-8"))
    assert not base & own


def test_no_variant_uses_the_header_blur():
    """No stylesheet uses ``backdrop-filter``.

    Case: the header is opaque in every theme, so the blur costs paint time for nothing.
    Affects: ui/styles/styles*.css
    How: searches every stylesheet for the property.
    """
    for path in style.stylesheet(0).parent.glob("styles*.css"):
        assert "backdrop-filter" not in path.read_text(encoding="utf-8"), path.name


def _keys(text: str) -> set[str]:
    """Element keys a stylesheet targets (``.st-key-x``, ``[class*="st-key-x_"]``)."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return set(re.findall(r"st-key-([A-Za-z0-9_]+)", text))


@pytest.mark.parametrize("number", StyleConfig.standalone_variants)
def test_standalone_variants_style_every_key_of_the_base(number):
    """A variant that does not load ``styles_base.css`` targets every element the base does.

    Case: a rule added to the base only (the invisible buttons over the rows of Compare, the
    label of its swap button) is missing from a standalone variant, where those buttons and
    labels show up on screen and stop working as intended.
    Affects: ui/styles/styles_base.css, ui/styles/styles_<n>.css of standalone variants
    How: compares the ``st-key-`` selectors of the base and of each standalone stylesheet.
    """
    base = _keys(style.stylesheets(SHARED[0])[0].read_text(encoding="utf-8"))
    own = _keys(style.stylesheet(number).read_text(encoding="utf-8"))
    assert base <= own, sorted(base - own)


def _pattern(node: ast.expr) -> str | None:
    """Regular expression of the texts an expression can build ("clean_.*_box" for an f-string
    with a name inside), or None if it is not text or nothing of it is known."""
    match node:
        case ast.Constant(value=str(value)):
            return re.escape(value)
        case ast.JoinedStr(values=parts):
            texts = [_pattern(p) if isinstance(p, ast.Constant) else ".*" for p in parts]
            return "".join(str(t) for t in texts)
        case ast.BinOp(left=left, op=ast.Add()):
            start = _pattern(left)
            return f"{start}.*" if start else None
    return None


def _key_patterns(source: str) -> Iterator[str]:
    """Patterns of the widget keys a module can build: its texts, and what ``style.card`` and
    ``state.widget_key`` put before theirs."""
    prefixes = {"card": "card_", "widget_key": "w_"}
    # The bare text of a prefixed key is not a key.
    inner = set()
    # Breadth first: a call is seen before its arguments.
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            prefix, pattern = prefixes.get(node.func.attr), _pattern(node.args[0])
            if prefix and pattern:
                inner.add(node.args[0])
                yield prefix + pattern
        elif isinstance(node, ast.expr) and node not in inner and (pattern := _pattern(node)):
            yield pattern


def _unmatched(css: str, patterns: set[str]) -> list[str]:
    """Selectors of ``css`` on a ``st-key-`` that no key fits. ``[class*="st-key-x_"]`` takes
    any key that starts by ``x_``; ``.st-key-x`` only ``x``."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    whole = set(re.findall(r"\.st-key-(\w+)", css))
    starts = set(re.findall(r'\[class\*="st-key-(\w+)"\]', css))
    # What is written of a key before its first unknown part.
    heads = {p.split(".*")[0] for p in patterns}
    found = {key for key in whole | starts if any(re.fullmatch(p, key) for p in patterns)}
    found |= {key for key in starts if any(head.startswith(key) for head in heads)}
    return sorted((whole | starts) - found)


def test_every_key_a_stylesheet_targets_exists():
    """Every element the stylesheets target by key is drawn by some page with that key.

    Case: a key is renamed in Python (many are f-strings, so a search does not find them) and
    its rules stop applying without any error: the page only looks wrong.
    Affects: ui/styles/*.css, every ``key=`` of ui/
    How: reads the ``st-key-`` selectors of each stylesheet and looks for a text of ``ui/``
    that can build that key. A part of a key held in a variable (``idle_`` in the rules of
    Cleaning) fits any text. A made-up selector checks that a missing key is reported.
    """
    ui = Path(style.__file__).parent
    # style.py defines ``card``: its own f-string would match any card.
    modules = [p for p in ui.rglob("*.py") if p.name != "style.py"]
    texts = {p for path in modules for p in _key_patterns(path.read_text(encoding="utf-8"))}
    # An f-string that starts by a name fits anything. "headline" is drawn by style.py.
    patterns = {t for t in texts if not t.startswith(".*")} | {"headline"}
    for path in (ui / "styles").glob("*.css"):
        assert not _unmatched(path.read_text(encoding="utf-8"), patterns), path.name
    assert _unmatched(".st-key-no_such_key {}", patterns) == ["no_such_key"]
