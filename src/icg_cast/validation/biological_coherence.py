"""Summaries of counterfactual directions and per-feature importance tables."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..models import _real_vector, biological_coherence_summary

__all__ = [
    "biological_coherence_score",
    "effect_weighted_biological_coherence",
    "biological_coherence_summary",
    "pathway_attribution_consistency",
    "severity_effect_weighted_biological_coherence",
    "severity_weighted_biological_coherence",
]


def biological_coherence_score(counterfactual: pd.DataFrame) -> float:
    """Fraction of directional counterfactual tests whose observed sign matched."""
    summary = biological_coherence_summary(counterfactual)
    return float(summary["biological_coherence_score"].item())


def effect_weighted_biological_coherence(counterfactual: pd.DataFrame) -> float:
    """Effect-size-weighted fraction of directional tests whose sign matched."""
    summary = biological_coherence_summary(counterfactual)
    return float(summary["effect_weighted_coherence"].item())


def severity_weighted_biological_coherence(
    counterfactual: pd.DataFrame,
    severity_column: str = "intervention_severity_weight",
) -> float:
    """Intervention-severity-weighted fraction of directional tests whose sign matched."""
    summary = biological_coherence_summary(counterfactual, severity_column=severity_column)
    return float(summary["severity_weighted_coherence"].item())


def severity_effect_weighted_biological_coherence(
    counterfactual: pd.DataFrame,
    severity_column: str = "intervention_severity_weight",
) -> float:
    """Severity- and effect-size-weighted fraction of directional sign matches."""
    summary = biological_coherence_summary(counterfactual, severity_column=severity_column)
    return float(summary["severity_effect_weighted_coherence"].item())


def pathway_attribution_consistency(
    importance: pd.DataFrame,
    pathway_map: Mapping[str, str],
    feature_column: str = "feature",
    importance_column: str = "permutation_importance_mean_auc_drop",
) -> pd.DataFrame:
    """Aggregate per-feature importance into per-pathway shares.

    Args:
        importance: long-form importance table (e.g. from ``train_baselines``).
        pathway_map: mapping ``feature -> pathway_name``. Features not in the
            map are pooled into an ``unmapped`` row.
        feature_column / importance_column: column names in ``importance``.

    Returns:
        DataFrame with one row per pathway, columns
        ``[pathway, n_features, total_importance, total_importance_clipped,
        share_of_total]``. The share sums to 1.0 across rows when clipped
        total importance is positive. Each pathway's signed total is clipped
        after aggregation. Shares are undefined when all totals are nonpositive.
    """
    if feature_column not in importance.columns:
        raise KeyError(f"importance missing column {feature_column!r}")
    if importance_column not in importance.columns:
        raise KeyError(f"importance missing column {importance_column!r}")

    df = importance[[feature_column, importance_column]].copy()
    if not df.columns.is_unique:
        raise ValueError("feature and importance columns must be distinct and unique")
    # Keep caller-provided names such as 'pathway' separate from aggregation columns.
    df.columns = ["feature", "importance"]
    features = df["feature"]
    if features.isna().any() or features.astype(str).str.strip().eq("").any():
        raise ValueError(f"{feature_column} must contain non-empty feature names")
    values = _real_vector(df["importance"], importance_column)
    if not np.isfinite(values).all():
        raise ValueError(f"{importance_column} must contain finite values")
    if not pd.api.types.is_numeric_dtype(df["importance"]):
        df["importance"] = values
    df["pathway"] = features.astype(object).map(pathway_map).fillna("unmapped")
    grouped = df.groupby("pathway", as_index=False).agg(
        n_features=("feature", "nunique"),
        total_importance=("importance", "sum"),
    )
    grouped["total_importance_clipped"] = grouped["total_importance"].clip(lower=0)
    with np.errstate(over="ignore"):
        total = float(grouped["total_importance_clipped"].sum())
    if not np.isfinite(total) or not np.isfinite(grouped["total_importance"]).all():
        raise ValueError(f"{importance_column} must have finite pathway totals")
    if total > 0:
        grouped["share_of_total"] = grouped["total_importance_clipped"] / total
    else:
        grouped["share_of_total"] = np.nan
    return grouped.sort_values("total_importance_clipped", ascending=False).reset_index(drop=True)
