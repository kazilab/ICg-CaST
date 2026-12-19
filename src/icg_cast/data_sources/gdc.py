"""Local NCI Genomic Data Commons manifest adapter."""

from __future__ import annotations

from pathlib import Path

from .common import DataSourceBundle, load_table_bundle


def load_gdc_manifest(path: str | Path) -> DataSourceBundle:
    """Load a local GDC/TCGA/CPTAC manifest or open-access metadata table."""
    bundle = load_table_bundle(path, "NCI Genomic Data Commons", "gdc")
    bundle.metadata["controlled_access_warning"] = "do not commit patient-level controlled-access data"
    return bundle
