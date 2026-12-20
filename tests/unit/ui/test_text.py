"""Unit tests of ``ui/text.py``: text shown to the user.

Names of files, tables and columns come from the user's data and are drawn as Markdown;
unescaped, ``sales_2024`` turns into italics and ``:red[...]`` into colored text.
"""

import pytest

from litmetrics.ui import text


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sales_2024", r"sales\_2024"),
        ("*draft*", r"\*draft\*"),
        ("cost $5 to $9", r"cost \$5 to \$9"),
        (":red[alert]", r"\:red\[alert\]"),
        (":material/home:", r"\:material/home\:"),
        ("a<b>", r"a\<b\>"),
        (r"C:\data", r"C\:\\data"),
        ("plain name (v2).db", "plain name (v2).db"),
    ],
    ids=["underscore", "asterisks", "dollars", "color", "icon", "html", "backslash", "plain"],
)
def test_md_escapes_what_markdown_would_read(name, expected):
    """Every character Streamlit's Markdown would interpret is escaped, and nothing else.

    Case: a name is shown in italics, as LaTeX (``$``), colored, as an icon, or as HTML.
    Affects: ui/text.py (md), used wherever a page draws a user's name as Markdown
    How: escapes one name per Markdown feature and a plain one.
    """
    assert text.md(name) == expected


def test_md_accepts_any_value():
    """Non-string names (a column called 2024) are escaped as their text.

    Case: ``md`` raises on an integer column name.
    Affects: ui/text.py (md)
    How: escapes the integer 2024.
    """
    assert text.md(2024) == "2024"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("*price*", "`*price*`"),
        ("a`b", "`` a`b ``"),
        ("x``y`", "``` x``y` ```"),
        ("`quoted`", "`` `quoted` ``"),
        ("two\nlines", "`two lines`"),
    ],
    ids=["plain", "one-backtick", "longest-run", "ends", "line-break"],
)
def test_code_keeps_names_with_backticks_in_one_span(name, expected):
    """A name in inline code shows whole, even when it holds backticks.

    Case: a column named ``a`b`` closes the code span early and the rest of the line is read
    as Markdown (Issues list, spelling variants of the inspector).
    Affects: ui/text.py (code)
    How: wraps names with no backtick, one, a run of two, backticks at both ends and a line
    break, and checks the fence is longer than any run inside.
    """
    assert text.code(name) == expected


@pytest.mark.parametrize(
    ("n", "expected"),
    [(512, "512 B"), (1536, "1.5 KB"), (5 * 1024**2, "5.0 MB"), (3 * 1024**3, "3.0 GB")],
)
def test_format_bytes(n, expected):
    """Sizes use the largest unit that keeps the number above 1, in powers of 1024.

    Case: sizes shown as "0.0 GB" or in powers of 1000 (not what the OS shows).
    Affects: ui/text.py (format_bytes)
    How: formats one size per unit.
    """
    assert text.format_bytes(n) == expected


@pytest.mark.parametrize(
    ("message", "parts", "expected"),
    [
        (
            "Outside 0 to 5500. More than 4.5 robust deviations.",
            ("0", "5500", "4.5"),
            "Outside **0** to **5500**. More than **4.5** robust deviations.",
        ),
        ("Outside 0 to 5500.", ("0",), "Outside **0** to 5500."),
        ("Below 12.5, not 12.", ("12",), "Below 12.5, not **12**."),
        ("Outside 'a_b' to 9.", ("'a_b'",), r"Outside **'a\_b'** to 9."),
        ("Nothing to bold.", (), "Nothing to bold."),
    ],
    ids=["range-and-threshold", "zero-inside-number", "prefix-of-decimal", "escaped", "no-parts"],
)
def test_md_bold_bolds_whole_parts_only(message, parts, expected):
    """Each part is bold where it stands as a whole number or word, and the rest is escaped.

    Case: the "0" of an outlier range bolding the zeros inside "5500", "12" bolding the start
    of "12.5", or a part with Markdown characters drawn unescaped.
    Affects: ui/text.py (md_bold), used by the steps of the Cleaning page
    How: renders each message and compares the Markdown.
    """
    assert text.md_bold(message, parts) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(192254.6, "192,255", id="large"),
        pytest.param(-1234.5, "-1,234", id="negative"),
        pytest.param(12.3456, "12.35", id="small"),
        pytest.param(0.00012345, "0.0001234", id="tiny"),
        pytest.param(float("nan"), "—", id="undefined"),
    ],
)
def test_measures_are_written_to_be_read(value, expected):
    """A measure reads as a plain number, however large.

    Case: a median of 21,817 is written "2.182e+04", or an undefined one as "nan".
    Affects: ui/text.py (number)
    How: writes a value of each size.
    """
    assert text.number(value) == expected
