"""COSMIC-driven mutational signature calibration."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..data_sources.common import DataSourceBundle
from ..data_sources.cosmic import _context_labels, _profile_values


def _normalized_profiles(
    labels: list[str] | pd.Series, profiles: Mapping[str, object]
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Validate the same 96-channel layout for local tables and saved bundles."""
    labels = _context_labels(labels)
    if not isinstance(profiles, Mapping) or not profiles:
        raise ValueError("signature_profiles must map at least one signature name to a vector")

    normalized = {}
    for name, values in profiles.items():
        arr, total = _profile_values(name, values)
        normalized[name] = arr / total
    return labels, normalized


def calibrate_signatures_from_cosmic(
    bundle: DataSourceBundle,
    name_map: Mapping[str, str] | None = None,
    signature_columns: list[str] | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Build normalised 96-channel signature profiles from a COSMIC adapter bundle.

    Args:
        bundle: result of ``load_cosmic_sbs_matrix(...)``. Already validated to
            be a 96-context matrix with non-negative signature columns.
        name_map: optional ``{cosmic_column -> internal_name}`` rename, e.g.
            ``{"SBS4": "SBS4_like"}`` to drop calibrated profiles into the
            simulator's toy archetype mapping without touching constants.
        signature_columns: restrict to a subset of signature columns. Defaults
            to all columns reported by the COSMIC adapter metadata.

    Returns:
        ``(labels, profiles)`` where ``labels`` is the 96 trinucleotide contexts
        from the COSMIC file (in file order) and ``profiles`` maps each
        (renamed) signature name to a length-96 probability vector.
    """
    if bundle.metadata.get("adapter") != "cosmic":
        raise ValueError("calibrate_signatures_from_cosmic expects a COSMIC adapter bundle")
    data = bundle.data
    contexts = data[bundle.metadata["context_column"]]
    available = bundle.metadata["signature_columns"]
    columns = available if signature_columns is None else signature_columns
    renames = name_map or {}
    unknown = set(renames).difference(available)
    if unknown:
        raise KeyError(f"unknown COSMIC name map columns: {sorted(unknown)}")
    profiles = {}
    for col in columns:
        if col not in available or col not in data.columns:
            raise KeyError(f"signature column not in COSMIC bundle: {col!r}")
        name = renames.get(col, col)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"invalid signature name for COSMIC column {col!r}")
        name = name.strip()
        if name in profiles:
            raise ValueError(f"duplicate output signature name: {name!r}")
        profiles[name] = data[col].to_numpy()
    return _normalized_profiles(contexts, profiles)
