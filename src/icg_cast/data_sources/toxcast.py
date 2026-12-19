"""Local EPA ToxCast/CompTox export adapter."""

from __future__ import annotations

from pathlib import Path

from .common import DataSourceBundle, load_table_bundle, optional_table_summary


def load_toxcast_summary(path: str | Path, mapping_path: str | Path | None = None) -> DataSourceBundle:
    """Load a user-supplied ToxCast summary table and optional KCC mapping."""
    bundle = load_table_bundle(path, "EPA ToxCast/CompTox", "toxcast")
    bundle.metadata.update(optional_table_summary(mapping_path, "mapping"))
    return bundle
