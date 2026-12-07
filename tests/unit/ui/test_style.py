"""Unit tests of ``ui/style.py`` and of the stylesheets of the style variants."""

import re

import pytest

from litmetrics.config import StyleConfig
from litmetrics.ui import style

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
    """Standalone variants load the Cleaning rules and their own stylesheet, not the base.

    Case: the base rules leak into a variant designed without them, or the Cleaning page
    loses its layout (sticky panel, step headers) in a standalone variant.
    Affects: ui/style.py (stylesheets), config.py (StyleConfig.standalone_variants)
    How: lists the stylesheets of each standalone variant.
    """
    names = [p.name for p in style.stylesheets(number)]
    assert names == ["styles_clean.css", f"styles_{number}.css"]


@pytest.mark.parametrize("number", [*SHARED, *StyleConfig.standalone_variants])
def test_no_stylesheet_repeats_a_cleaning_rule(number):
    """The rules of the Cleaning page live only in ``styles_clean.css``.

    Case: a Cleaning rule copied into the base or into a variant (as variant 4 once had to,
    being standalone) is later changed in one copy only, and the variants drift apart.
    Affects: ui/style.py (stylesheets), ui/styles/styles_clean.css and every other stylesheet
    How: compares the top-level rules of ``styles_clean.css`` with those of every other
    stylesheet the variant loads.
    """
    paths = style.stylesheets(number)
    clean = next(p for p in paths if p.name == "styles_clean.css")
    shared = _rules(clean.read_text(encoding="utf-8"))
    for path in paths:
        if path != clean:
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
