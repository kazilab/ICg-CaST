"""Shared input checks for calibration tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data_sources.common import read_local_table


def finite_numbers(values: pd.Series, *, source: str) -> pd.Series:
    """Parse numeric strings and reject missing, non-numeric and infinite values."""
    numbers = pd.to_numeric(values, errors="coerce")
    # pandas can turn dates and durations into integer ticks.
    if (
        values.dtype.kind in "mM"
        or numbers.dtype.kind == "c"
        or numbers.isna().any()
        or not np.isfinite(numbers).all()
    ):
        raise ValueError(f"{source} column {values.name!r} must contain finite numeric values")
    return numbers.astype(float)


def _clean_identifier(value: object) -> object:
    if isinstance(value, str):
        return value.strip() or None
    return value if pd.api.types.is_scalar(value) else None


def calibration_table(
    table: pd.DataFrame | str | Path,
    *,
    source: str,
    keys: tuple[str, ...],
    value: str | None = None,
) -> pd.DataFrame:
    """Copy required columns in order, checking keys before merging or grouping."""
    frame = table if isinstance(table, pd.DataFrame) else read_local_table(table)
    columns = list(keys)
    if value is not None:
        columns.append(value)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise KeyError(f"{source} missing required columns: {sorted(missing)}")
    selected = frame[columns].copy()
    if not selected.columns.is_unique:
        raise ValueError(f"{source} requires distinct columns: {columns}")
    for key in keys:
        ids = selected[key].map(_clean_identifier)
        if ids.isna().any() or ids.isin([np.inf, -np.inf]).any():
            raise ValueError(f"{source} column {key!r} contains missing or invalid identifiers")
        selected[key] = ids
    if value is not None:
        selected[value] = finite_numbers(selected[value], source=source)
    return selected
