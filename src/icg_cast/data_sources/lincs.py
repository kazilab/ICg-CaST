"""Local LINCS L1000 signature adapter."""

from __future__ import annotations

from pathlib import Path

from .common import DataSourceBundle, load_table_bundle, optional_table_summary


def load_lincs_signatures(path: str | Path, metadata_path: str | Path | None = None) -> DataSourceBundle:
    """Load a local LINCS signature matrix and optional metadata table."""
    bundle = load_table_bundle(path, "LINCS L1000 / Connectivity Map", "lincs")
    bundle.metadata.update(optional_table_summary(metadata_path, "metadata"))
    return bundle
