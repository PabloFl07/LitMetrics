"""The result of a cleaning run as a dataset: the one the app uses and the one it exports.

Besides the data and its types (``schema.prepare_cleaned``), it carries what the loader said of the
original and is still true: the values it could not read that are still empty, and the columns it
changed. Without it, an export of the clean dataset would not warn of them.
"""

import numpy as np
import pandas as pd

from litmetrics.core.clean import ops
from litmetrics.core.clean.engine import CleanRun
from litmetrics.core.io.base import LoadedDataset
from litmetrics.core.schema import Schema, prepare_cleaned


def clean_dataset(run: CleanRun, dataset: LoadedDataset) -> tuple[LoadedDataset, Schema]:
    """The result of ``run`` on ``dataset``, typed, with its schema: the name of the original with
    "(clean)" and the same format."""
    applied = sum(s.applied for s in run.steps)
    names = {
        old: new for op in run.ops if isinstance(op, ops.RenameColumns) for old, new in op.pairs
    }
    unread = _still_unread(run, dataset, names)
    changed = {names.get(old, old): note for old, note in dataset.changed.items()}
    return prepare_cleaned(
        LoadedDataset(
            run.df,
            f"{dataset.name} (clean)",
            dataset.format,
            {**dataset.details, "Cleaned": f"ruleset {run.ruleset}, {applied} steps applied"},
            unparsed={name: len(values) for name, values in unread.items()},
            unparsed_values=unread,
            changed={name: note for name, note in changed.items() if name in run.df.columns},
        )
    )


def _still_unread(
    run: CleanRun, dataset: LoadedDataset, names: dict[str, str]
) -> dict[str, pd.Series]:
    """``dataset.unparsed_values`` that are still empty in the result of ``run``, by the new name
    of their column and indexed by their row there: not those filled, nor in rows or columns
    dropped."""
    lost = {old: values for old, values in dataset.unparsed_values.items() if len(values)}
    if not lost:
        return {}
    origins = _origins(dataset.df, run.ops)
    unread = {}
    for old, values in lost.items():
        name = names.get(old, old)
        if name not in run.df.columns:
            continue
        rows = np.flatnonzero(np.isin(origins, values.index))
        rows = rows[run.df[name].isna().to_numpy()[rows]]
        unread[name] = values.loc[origins[rows]].set_axis(rows)
    return unread


def _origins(df: pd.DataFrame, applied: tuple[ops.Op, ...]) -> np.ndarray:
    """For each row ``applied`` leaves of ``df``, its position in ``df``. The operations are
    replayed only when some of them drops rows."""
    origins = np.arange(len(df))
    if not any(op.drops_rows for op in applied):
        return origins
    for op in applied:
        if op.drops_rows:
            origins = origins[~np.asarray(op.rows(df), dtype=bool)]
        df = op.apply(df)
    return origins
