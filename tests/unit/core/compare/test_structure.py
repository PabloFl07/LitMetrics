"""Unit tests of ``core/compare/structure.py``: the columns both sides share and their method."""

import pandas as pd

from litmetrics.core import compare
from litmetrics.core.schema import SemanticType, infer_schema


def test_structure_keeps_the_order_of_each_side():
    """Common and A-only columns follow A; B-only columns follow B.

    Case: columns gathered in a set come out in a different order on every run.
    Affects: core/compare/structure.py (compare_structure)
    How: A = (b, a, c), B = (d, a, b): common (b, a), only in A (c), only in B (d).
    """
    schema_a = infer_schema(pd.DataFrame({"b": [1], "a": [1], "c": [1]}))
    schema_b = infer_schema(pd.DataFrame({"d": [1], "a": [1], "b": [1]}))
    structure = compare.compare_structure(schema_a, schema_b)
    assert structure == compare.Structure(("b", "a"), ("c",), ("d",))


def test_a_column_whose_type_changed_is_compared_as_categories():
    """ "yes" / "no" written as 1 / 0 is a change, not two unrelated distributions.

    Case: KS run on a boolean that became a number fails, or compares nothing. Ids that are
    plain numbers on one side are still ids.
    Affects: core/compare/structure.py (comparison_type)
    How: checks the type of a changed and of an unchanged column.
    """
    changed = compare.comparison_type(SemanticType.BOOLEAN, SemanticType.NUMERIC)
    assert changed is SemanticType.CATEGORICAL
    ids = compare.comparison_type(SemanticType.IDENTIFIER, SemanticType.NUMERIC)
    assert ids is SemanticType.IDENTIFIER
    same = compare.comparison_type(SemanticType.NUMERIC, SemanticType.NUMERIC)
    assert same is SemanticType.NUMERIC
