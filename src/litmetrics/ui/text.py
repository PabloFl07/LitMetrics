"""Text shown to the user: numbers, sizes, and names that must not be read as Markdown.

Names that come from the user's files (file, table, sheet and column names) can hold any
character. Streamlit draws ``st.markdown``, ``st.caption`` and widget labels as Markdown, where
``*draft*`` turns italic, ``$x$`` turns into a formula and ``:red[x]`` turns red: ``md``
escapes them so they show as written.
"""

import math
import re

from litmetrics.core import markdown

# What only Streamlit gives a meaning to inside a line: formulas (``$``) and the colon of its
# directives (``:red[x]`` loses its ``:red`` even with the brackets escaped, and
# ``:material/home:`` turns into an icon). Others (``(``, ``.``, ``-``, ``#``) only mean
# something at the start of a line or after a link, and names are never there.
_STREAMLIT_EXTRA = "$:"


def md(name: object) -> str:
    """``name`` as Markdown that shows it exactly as written. Also for whole messages that
    quote names (``ReadError``, chart notes): they hold no Markdown of their own.
    """
    return markdown.escape(name, _STREAMLIT_EXTRA)


def md_bold(message: str, parts: tuple[str, ...]) -> str:
    """``message`` as Markdown shown as written (``md``), with each of ``parts`` in bold.

    A part is bold only as a whole word or number: "0" in "Outside 0 to 5500" bolds the first
    "0", not the zeros of 5500. A dot after a part still ends it ("to 5523.17. More").
    """
    if not parts:
        return md(message)
    # Longest first: "12.5" is tried before "12".
    words = "|".join(re.escape(p) for p in sorted(parts, key=len, reverse=True))
    pattern = re.compile(rf"(?<![\w.])({words})(?![\w]|\.\w)")
    pieces = pattern.split(message)
    # split() puts the matched parts at the odd positions.
    return "".join(f"**{md(p)}**" if i % 2 else md(p) for i, p in enumerate(pieces) if p)


def code(name: object) -> str:
    """``name`` as inline code, shown exactly as written even when it holds backticks."""
    return markdown.code(name)


def format_bytes(n: int) -> str:
    """Size in the largest unit that keeps it above 1: "512 B", "1.5 MB"."""
    size = float(n)
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def amount(n: int, unit: str) -> str:
    """``n`` with its unit, singular for one: "1 column", "1,218 values". Units are plurals
    in "s"."""
    return f"{n:,} {unit.removesuffix('s') if n == 1 else unit}"


def number(v: float) -> str:
    """A measure: a whole number from 1,000 on ("192,255"), else up to four significant digits
    ("12.35"). A dash when it is undefined.
    """
    if v is None or math.isnan(v):
        return "—"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.4g}"
