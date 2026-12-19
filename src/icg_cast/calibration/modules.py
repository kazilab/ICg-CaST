"""LINCS-driven transcriptomic module calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data_sources.common import DataSourceBundle
from ._tables import calibration_table


def calibrate_transcript_modules_from_lincs(
    bundle: DataSourceBundle,
    module_map: pd.DataFrame | str | Path,
    perturbagen_column: str = "perturbagen",
    gene_column: str = "gene",
    score_column: str = "score",
    module_gene_column: str = "gene",
    module_module_column: str = "module",
) -> pd.DataFrame:
    """Aggregate LINCS gene-level scores into per-(perturbagen, module) priors.

    Args:
        bundle: result of ``load_lincs_signatures(...)``. Expected long-form
            with one row per (perturbagen, gene) and finite numeric scores.
        module_map: DataFrame or path to a CSV/TSV mapping genes to
            transcriptomic modules. Must contain the columns named by
            ``module_gene_column`` and ``module_module_column``. Repeated
            gene-module pairs count once.
        perturbagen_column / gene_column / score_column: column names in the
            LINCS table.

    Returns:
        Long-form DataFrame with columns
        ``[perturbagen, module, mean_score, n_genes]``.
    """
    if bundle.metadata.get("adapter") != "lincs":
        raise ValueError("calibrate_transcript_modules_from_lincs expects a LINCS adapter bundle")
    data = calibration_table(
        bundle.data, source="LINCS bundle", keys=(perturbagen_column, gene_column), value=score_column
    )
    data.columns = ["perturbagen", "gene", "score"]
    mapping = calibration_table(
        module_map, source="module_map", keys=(module_gene_column, module_module_column)
    )
    mapping.columns = ["gene", "module"]
    merged = data.merge(mapping.drop_duplicates(), on="gene", how="inner")
    if merged.empty:
        raise ValueError("no genes shared between LINCS table and module_map")
    with np.errstate(over="ignore", invalid="ignore"):
        priors = merged.groupby(["perturbagen", "module"], as_index=False, observed=True).agg(
            mean_score=("score", "mean"), n_genes=("gene", "nunique")
        )
    if not np.isfinite(priors["mean_score"]).all():
        raise ValueError("LINCS aggregation produced a non-finite mean_score")
    return priors
