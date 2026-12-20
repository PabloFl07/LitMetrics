"""Markdown of names and values that come from the user's files, which can hold any character:
escaped to be read as written, in the app (``ui/text.py``) and in the reports
(``core/rendering.py``).
"""

import re

# Characters with a meaning in any Markdown: emphasis (``*``, ``_``, ``~``), code (`````),
# links (``[``, ``]``), HTML (``<``, ``>``) and the backslash itself.
_SPECIAL = "\\`*_~[]<>"
# Runs of backticks inside a name: inline code needs a longer fence around them.
_BACKTICKS = re.compile(r"`+")


def escape(value: object, extra: str = "") -> str:
    """``value`` as Markdown that shows it exactly as written.

    Args:
        value: The name or message. It holds no Markdown of its own.
        extra: Other characters to escape, those only some readers give a meaning to (``$``
            and ``:`` in Streamlit, ``|`` in the tables of GitHub).
    """
    return re.sub(f"([{re.escape(_SPECIAL + extra)}])", r"\\\1", str(value))


def one_line(value: object) -> str:
    """``value`` as text in one line: line breaks become spaces."""
    return " ".join(str(value).splitlines())


def code(value: object) -> str:
    """``value`` as inline code, shown exactly as written even when it holds backticks.

    Inside a code span nothing is read as Markdown, but a backtick in the name would close
    it: the fence is one backtick longer than the longest run in the name, with spaces so a
    backtick at either end is not taken as part of the fence (CommonMark).
    """
    name = one_line(value)
    longest = max((len(run) for run in _BACKTICKS.findall(name)), default=0)
    if not longest:
        return f"`{name}`"
    fence = "`" * (longest + 1)
    return f"{fence} {name} {fence}"
