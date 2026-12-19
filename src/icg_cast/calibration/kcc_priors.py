"""ToxCast-driven KCC prior calibration."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..constants import KCC_NAMES
from ..data_sources.common import DataSourceBundle
from ._tables import calibration_table

_KCC_ID_PATTERN = re.compile(r"\bkcc\s*(\d+)\b(?!\.\d)")
_KCC_NAME_INDEX = {
    alias.casefold(): index
    for index, name in enumerate(KCC_NAMES)
    for alias in (name, f"kcc{index + 1}", f"kcc{index + 1}_{name}")
}


def _resolve_kcc_index(value: object) -> int | None:
    """Resolve a canonical name, simulator column or single KCC token to a zero-based index."""
    text = str(value).strip().casefold()
    matches = _KCC_ID_PATTERN.findall(text)
    if len(matches) == 1:
        text = f"kcc{matches[0].lstrip('0')}"
    return _KCC_NAME_INDEX.get(text)


def calibrate_kcc_priors_from_toxcast(
    toxcast_bundle: DataSourceBundle,
    mapping: pd.DataFrame | str | Path,
    chemical_column: str = "chemical_id",
    assay_column: str = "assay",
    hitcall_column: str = "hit_call",
    mapping_assay_column: str = "assay",
    mapping_kcc_column: str = "kcc_id",
) -> dict[str, tuple[float, ...]]:
    """Build per-chemical KCC priors from ToxCast hit calls and an assay-to-KCC mapping.

    Each prior is the mean of the mapped hit calls, which must be finite
    and in [0, 1]. Repeated assay-KCC pairs count once. Unmapped KCCs
    default to 0.0. Chemical identifiers become archetype names.
    """
    if toxcast_bundle.metadata.get("adapter") != "toxcast":
        raise ValueError("calibrate_kcc_priors_from_toxcast expects a ToxCast adapter bundle")
    data = calibration_table(
        toxcast_bundle.data,
        source="ToxCast bundle",
        keys=(chemical_column, assay_column),
        value=hitcall_column,
    )
    data.columns = ["chemical", "assay", "hit"]
    if not data["hit"].between(0.0, 1.0).all():
        raise ValueError(f"ToxCast bundle column {hitcall_column!r} must contain values in [0, 1]")

    targets = calibration_table(mapping, source="mapping", keys=(mapping_assay_column, mapping_kcc_column))
    targets.columns = ["assay", "kcc"]
    indices = targets["kcc"].map(_resolve_kcc_index)
    if indices.isna().any():
        invalid = targets.loc[indices.isna(), "kcc"].iloc[0]
        raise ValueError(f"mapping column {mapping_kcc_column!r} has unrecognised KCC identifier {invalid!r}")
    targets["kcc"] = indices.astype(int)
    merged = data.merge(targets.drop_duplicates(), on="assay", how="inner")
    if merged.empty:
        raise ValueError("no assays shared between ToxCast bundle and mapping")

    priors = (
        merged.groupby(["chemical", "kcc"], observed=True)["hit"]
        .mean()
        .unstack(fill_value=0.0)
        .reindex(columns=range(len(KCC_NAMES)), fill_value=0.0)
    )
    priors.index = priors.index.map(str)
    if not priors.index.is_unique:
        raise ValueError(f"ToxCast column {chemical_column!r} contains identifiers that collide as text")
    return {chemical: tuple(row) for chemical, *row in priors.itertuples(name=None)}
