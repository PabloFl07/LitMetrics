"""Text shown to the user: sizes, and names that must not be read as Markdown.

Names that come from the user's files (file, table, sheet and column names) can hold any
character. Streamlit draws ``st.markdown``, ``st.caption`` and widget labels as Markdown, where
``*draft*`` turns italic, ``$x$`` turns into a formula and ``:red[x]`` turns red: ``md``
escapes them so they show as written.
"""

import re

# Characters that change how a name is drawn inside a line: emphasis (``*``, ``_``, ``~``),
# code (`````), links (``[``, ``]``), formulas (``$``), HTML (``<``, ``>``), the backslash
# itself, and the colon of Streamlit's directives: ``:red[x]`` loses its ``:red`` even with
# the brackets escaped, and ``:material/home:`` turns into an icon. Others (``(``, ``.``,
# ``-``, ``#``) only mean something at the start of a line or after a link, and names are
# never there. CommonMark lets a backslash escape any of them.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_~\[\]$<>:])")
# Runs of backticks inside a name: inline code needs a longer fence around them.
_BACKTICKS = re.compile(r"`+")


def md(name: object) -> str:
    """``name`` as Markdown that shows it exactly as written. Also for whole messages that
    quote names (``ReadError``, chart notes): they hold no Markdown of their own.
    """
    return _MARKDOWN_SPECIAL.sub(r"\\\1", str(name))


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
    """``name`` as inline code, shown exactly as written even when it holds backticks.

    Inside a code span nothing is read as Markdown, but a backtick in the name would close
    it: the fence is one backtick longer than the longest run in the name, with spaces so a
    backtick at either end is not taken as part of the fence (CommonMark).
    """
    value = " ".join(str(name).splitlines())
    longest = max((len(run) for run in _BACKTICKS.findall(value)), default=0)
    if not longest:
        return f"`{value}`"
    fence = "`" * (longest + 1)
    return f"{fence} {value} {fence}"


def format_bytes(n: int) -> str:
    """Size in the largest unit that keeps it above 1: "512 B", "1.5 MB"."""
    size = float(n)
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
