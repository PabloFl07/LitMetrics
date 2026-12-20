"""Which columns A and B share, and how each one is compared."""

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from litmetrics.core.schema import Schema, SemanticType

# What the values compared by KS are, so the page can write them: numbers, dates as seconds,
# or lengths of text in characters.
type ValueKind = Literal["number", "date", "length"]


class Method(Enum):
    """How a column is compared: the name of its distance, as the page shows it, and, for KS,
    what the values are.
    """

    NUMBERS = ("KS", "number")
    DATES = ("KS", "date")
    LENGTHS = ("KS on lengths", "length")
    CATEGORIES = ("TVD", None)
    IDENTIFIERS = ("shared values", None)

    def __init__(self, label: str, value_kind: ValueKind | None) -> None:
        self.label = label
        self.value_kind = value_kind


_METHODS: dict[SemanticType, Method] = {
    SemanticType.NUMERIC: Method.NUMBERS,
    SemanticType.DATETIME: Method.DATES,
    SemanticType.TEXT: Method.LENGTHS,
    SemanticType.CATEGORICAL: Method.CATEGORIES,
    SemanticType.BOOLEAN: Method.CATEGORIES,
    SemanticType.IDENTIFIER: Method.IDENTIFIERS,
}


@dataclass(frozen=True)
class Structure:
    """Columns of A and B, by where they are.

    Attributes:
        common: Columns in both, in the order of A.
        only_a: Columns of A missing from B, in the order of A.
        only_b: Columns of B missing from A, in the order of B.
    """

    common: tuple[str, ...]
    only_a: tuple[str, ...]
    only_b: tuple[str, ...]


def compare_structure(schema_a: Schema, schema_b: Schema) -> Structure:
    """Columns in both datasets and in only one of them."""
    names_a = [c.name for c in schema_a.columns]
    names_b = [c.name for c in schema_b.columns]
    in_a, in_b = set(names_a), set(names_b)
    return Structure(
        common=tuple(n for n in names_a if n in in_b),
        only_a=tuple(n for n in names_a if n not in in_b),
        only_b=tuple(n for n in names_b if n not in in_a),
    )


def comparison_type(type_a: SemanticType, type_b: SemanticType) -> SemanticType:
    """Type a common column is compared as: its type if both sides agree, else categorical.

    Ids that are numbers on one side are compared as ids: a missing or a repeated value is
    enough for a column of integers not to look like one (``schema.infer_semantic_type``).

    A column whose type changed ("yes" / "no" written as 1 / 0) holds other values: compared
    as text categories, the change shows as a large distance.
    """
    if {type_a, type_b} == {SemanticType.IDENTIFIER, SemanticType.NUMERIC}:
        return SemanticType.IDENTIFIER
    return type_a if type_a is type_b else SemanticType.CATEGORICAL


def method_of(name: str, schema_a: Schema, schema_b: Schema) -> Method:
    """How common column ``name`` is compared, from its type in each side."""
    return _METHODS[comparison_type(schema_a.type_of(name), schema_b.type_of(name))]
