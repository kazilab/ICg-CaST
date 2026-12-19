"""Local COSMIC mutational-signature matrix adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import DataSourceBundle, make_bundle, read_local_table


def _context_labels(contexts: pd.Series | list[str]) -> list[str]:
    """Keep the original order while requiring 96 distinct channel labels."""
    if isinstance(contexts, pd.Series):
        if contexts.isna().any():
            raise ValueError("COSMIC context labels cannot be missing")
        contexts = contexts.astype(str).str.strip().tolist()
    if (
        not isinstance(contexts, list)
        or len(contexts) != 96
        or any(not isinstance(label, str) or not label.strip() for label in contexts)
        or len(set(contexts)) != 96
    ):
        raise ValueError("signature_labels must contain 96 distinct non-empty context labels")
    return list(contexts)


def _profile_values(name: str, values: object) -> tuple[np.ndarray, float]:
    """Check a source column or saved profile and return its values and mass."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("signature names must be non-empty strings")
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"signature {name!r} must contain numeric values") from exc
    if arr.shape != (96,):
        raise ValueError(f"signature {name!r} must be a vector of 96 values")
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError(f"signature {name!r} must contain finite, non-negative values")
    with np.errstate(over="ignore"):
        total = float(arr.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"signature {name!r} must have positive finite total mass")
    return arr, total


def load_cosmic_sbs_matrix(path: str | Path, context_column: str = "context") -> DataSourceBundle:
    """Load a local 96-channel SBS signature matrix.

    The loader expects one row per trinucleotide context and one or more
    non-negative numeric signature columns. It records provenance but does not
    download COSMIC files or resolve licensing.
    """
    data = read_local_table(path)
    if data.empty or len(data) != 96:
        raise ValueError(f"COSMIC SBS matrices must contain 96 contexts; got {len(data)}")
    if context_column not in data.columns:
        if context_column != "context":
            raise ValueError(f"missing COSMIC context column {context_column!r}")
        context_column = data.columns[0]
    _context_labels(data[context_column])
    signature_cols = [c for c in data.columns if c != context_column]
    if not signature_cols:
        raise ValueError("COSMIC SBS matrix must include at least one signature column")
    for column in signature_cols:
        _profile_values(column, data[column])
    metadata = {
        "adapter": "cosmic",
        "context_column": context_column,
        "n_contexts": int(len(data)),
        "n_signatures": int(len(signature_cols)),
        "signature_columns": signature_cols,
    }
    return make_bundle(path, "COSMIC Mutational Signatures", data, metadata=metadata)
