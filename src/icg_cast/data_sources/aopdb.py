"""Local EPA AOP-DB export adapter."""

from __future__ import annotations

from pathlib import Path

from .common import DataSourceBundle, load_table_bundle


def load_aopdb_export(path: str | Path, table: str | None = None) -> DataSourceBundle:
    """Load an AOP-DB export, recording the selected table for SQLite files."""
    bundle = load_table_bundle(path, "EPA AOP-DB", "aopdb", table=table)
    bundle.metadata["table"] = bundle.data.attrs.get("sqlite_table", "auto")
    return bundle
