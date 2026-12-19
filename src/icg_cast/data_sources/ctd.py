"""Local Comparative Toxicogenomics Database adapter."""

from __future__ import annotations

from pathlib import Path

from .common import DataSourceBundle, load_table_bundle


def load_ctd_chemical_gene_disease(path: str | Path) -> DataSourceBundle:
    """Load a local CTD chemical-gene-disease or related export table."""
    bundle = load_table_bundle(path, "Comparative Toxicogenomics Database", "ctd")
    bundle.metadata["columns"] = list(bundle.data.columns)
    return bundle
