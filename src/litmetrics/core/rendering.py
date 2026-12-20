"""Jinja environments of the reports (``core/report.py``, ``core/clean/report.py``), one for
Markdown and one for HTML, over the templates of ``core/templates/``.
"""

from functools import cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from litmetrics.core import markdown

# Templates are files next to this module, so they ship with the installed package.
_TEMPLATES = Path(__file__).resolve().parent / "templates"
# Characters escaped in the reports besides those of any Markdown: they are read on GitHub and
# by converters, where braces, ``#`` and ``|`` have a meaning.
_REPORT_EXTRA = "{}#|"


@cache
def markdown_environment() -> Environment:
    """The environment of the Markdown templates, built once.

    No autoescape: the output is Markdown, escaped by the filters where it holds names.
    ``StrictUndefined`` makes a name missing from the context raise instead of printing nothing.
    """
    env = Environment(
        loader=FileSystemLoader(_TEMPLATES),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    env.filters |= {"code": _code, "cell": _cell, "text": _text, "num": _num, "pct": _pct}
    return env


@cache
def html_environment() -> Environment:
    """The environment of the HTML templates, with autoescape: names and values are escaped."""
    return Environment(
        loader=FileSystemLoader(_TEMPLATES),
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
        undefined=StrictUndefined,
    )


def _cell(value: object) -> str:
    """``value`` as text that stays in one table cell: ``|`` escaped, line breaks as spaces."""
    return markdown.one_line(value).replace("|", "\\|")


def _text(value: object) -> str:
    """``value`` as plain text: Markdown characters escaped, line breaks as spaces."""
    return markdown.escape(markdown.one_line(value), _REPORT_EXTRA)


def _code(value: object, cell: bool = True) -> str:
    """``value`` as inline code; with ``cell``, safe inside a table cell.

    In a cell ``|`` is escaped even in code: GitHub splits table cells on it before reading
    the code span. Elsewhere the backslash would be shown.
    """
    return markdown.code(_cell(value) if cell else value)


def _num(value: int) -> str:
    return f"{int(value):,}"


def _pct(value: float) -> str:
    return f"{float(value):.1f}"
