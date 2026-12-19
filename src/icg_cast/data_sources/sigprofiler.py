"""Local SigProfiler output adapter."""

from __future__ import annotations

from pathlib import Path

from .common import DataSourceBundle, load_table_bundle


def load_sigprofiler_activities(path: str | Path) -> DataSourceBundle:
    """Load a local SigProfiler activity table."""
    bundle = load_table_bundle(path, "SigProfilerExtractor", "sigprofiler")
    bundle.metadata["columns"] = list(bundle.data.columns)
    return bundle
