"""Compare the frozen reference oracle with the active biological risk equation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..biology.biological_risk_equation import biological_risk_equation
from ..oracle.reference_risk_oracle import reference_risk_oracle


def compute_oracle_biology_disagreement(
    cohort: pd.DataFrame,
    use_priors: bool = False,
    seed: int = 42,
    output_dir: str | Path = "outputs/audit",
) -> dict[str, Any]:
    """Compare final-state risks in row order, using one coefficient draw per cohort.

    Both functions receive the same complete state table. The oracle checks
    required columns and accepts the same aliases as the biology equation.
    Correlation is undefined for a single subject or constant risks.
    """
    if cohort.empty:
        raise ValueError("The oracle audit requires at least one subject with final states.")
    oracle = np.asarray(reference_risk_oracle(cohort), dtype=float)
    biology = np.asarray(biological_risk_equation(cohort, use_priors=use_priors, seed=seed), dtype=float)
    if not (np.isfinite(oracle).all() and np.isfinite(biology).all()):
        raise ValueError("Oracle and biological risks must be finite for every subject.")

    disagreement = np.abs(oracle - biology)
    metrics = {
        "mean_absolute_disagreement": float(disagreement.mean()),
        "max_disagreement": float(disagreement.max()),
        "correlation": float(np.corrcoef(oracle, biology)[0, 1]) if np.ptp(oracle) and np.ptp(biology) else None,
        "oracle_mean": float(oracle.mean()),
        "biology_mean": float(biology.mean()),
        "n_samples": len(cohort),
    }
    details = pd.DataFrame({"oracle_risk": oracle, "biology_risk": biology, "disagreement": disagreement})
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    details.to_csv(outdir / "oracle_biology_disagreement.csv", index=False)
    (outdir / "oracle_biology_summary.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metrics


def print_audit_summary(metrics: dict[str, Any]) -> None:
    """Print the comparison without assuming a particular output directory."""
    correlation = metrics["correlation"]
    formatted = "undefined" if correlation is None else f"{correlation:.4f}"
    print("\n=== Oracle vs Biology Disagreement Audit ===")
    print(f"Mean absolute disagreement: {metrics['mean_absolute_disagreement']:.4f}")
    print(f"Max disagreement:           {metrics['max_disagreement']:.4f}")
    print(f"Pearson correlation:        {formatted}")
    print(f"Oracle mean risk:           {metrics['oracle_mean']:.4f}")
    print(f"Biology mean risk:          {metrics['biology_mean']:.4f}")
    print(f"Samples audited:            {metrics['n_samples']}")
