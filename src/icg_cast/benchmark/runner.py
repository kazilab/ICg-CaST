"""Fit and evaluate the same MB-CNet experiment from the CLI and workbench."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..biology.biological_risk_equation import biological_risk_equation
from ..bottleneck import DEFAULT_BOTTLENECK_UNITS, MechanismBottleneckClassifier, make_bottleneck_variant
from ..coefficients import CoefficientRegistry, use_registry
from ..conformity import score_conformity
from ..interventions import (
    EXPECTED_DIRECTIONS_PRIOR,
    INTERVENTIONS,
    dgp_directions,
    risk_function_directions,
)
from ..models import predictive_metrics
from ..oracle.reference_risk_oracle import reference_risk_oracle
from .generators import generate
from .identity import benchmark_context, benchmark_identity, benchmark_registry, source_identity

# Preserve both CSV formats. The "scored" flag refers to the structural prior.
_INTERVENTION_COLUMNS = [
    "intervention",
    "mean_risk_before",
    "mean_risk_after",
    "mean_risk_change",
    "expected_direction_prior",
    "scored",
    "passes_prior",
    "passes_dgp",
    "expected_direction_dgp",
    "passes_oracle",
    "expected_direction_oracle",
    "passes_biology",
    "expected_direction_biology",
]


@dataclass(frozen=True, eq=False)
class FittedBenchmark:
    """Keep the original split for scoring and for the stage-two sensitivity audit."""

    cohort_name: str
    variant_name: str
    seed: int
    months: int
    test_size: float
    cohort: pd.DataFrame
    model: MechanismBottleneckClassifier
    x_train: pd.DataFrame
    y_train: np.ndarray
    x_test: pd.DataFrame
    y_test: np.ndarray
    states_test: pd.DataFrame
    started_at: float
    generate_seconds: float
    fit_seconds: float
    registry: CoefficientRegistry = field(default_factory=benchmark_registry, repr=False)


def _omics_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c.startswith(("tx_", "epi_", "sig_activity_", "kcc", "host_")) or c in ("dose", "mut_total_count")
    ]


@benchmark_context()
def fit_benchmark(
    *,
    cohort_name: str,
    variant_name: str,
    seed: int,
    n: int,
    months: int,
    test_size: float,
) -> FittedBenchmark:
    """Generate the cohort and fit the model for the same prediction horizon."""
    started_at = perf_counter()
    cohort, _ = generate(cohort_name, n=n, months=months, seed=seed)
    generate_seconds = perf_counter() - started_at
    feature_cols = _omics_feature_columns(cohort)
    bottleneck_cols = [c for c in DEFAULT_BOTTLENECK_UNITS if c in cohort]
    y = cohort["future_cancer_transition_event"].astype(int).to_numpy()
    train_idx, test_idx = train_test_split(
        np.arange(len(cohort)), test_size=test_size, stratify=y, random_state=seed
    )
    x_train = cohort[feature_cols + bottleneck_cols].iloc[train_idx]
    y_train = y[train_idx]
    model = make_bottleneck_variant(variant_name, feature_cols, bottleneck_cols, seed=seed, months=months)
    fit_start = perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = perf_counter() - fit_start
    test = cohort.iloc[test_idx]
    return FittedBenchmark(
        cohort_name=cohort_name,
        variant_name=variant_name,
        seed=seed,
        months=months,
        test_size=test_size,
        cohort=cohort,
        model=model,
        x_train=x_train,
        y_train=y_train,
        x_test=test[feature_cols],
        y_test=y[test_idx],
        states_test=test[bottleneck_cols],
        started_at=started_at,
        generate_seconds=generate_seconds,
        fit_seconds=fit_seconds,
    )


def evaluate_benchmark(
    fitted: FittedBenchmark,
    *,
    responsive_threshold: float,
    include_metadata: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Score with the registry selected at fit time, even after an override ends."""
    with use_registry(fitted.registry):
        return _evaluate_benchmark(fitted, responsive_threshold, include_metadata)


def _evaluate_benchmark(
    fitted: FittedBenchmark, responsive_threshold: float, include_metadata: bool,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Return summary, recovery and intervention results, keeping source paths out of web downloads."""
    model = fitted.model._without_interventions()
    x_test = fitted.x_test
    states_test = fitted.states_test
    predict_start = perf_counter()
    proba = model.predict_proba(x_test)[:, 1]
    predict_seconds = perf_counter() - predict_start
    metrics = predictive_metrics(fitted.y_test, proba)
    recovery = model.score_recovery(x_test, states_test)
    directions = {
        "prior": EXPECTED_DIRECTIONS_PRIOR,
        "dgp": dgp_directions(fitted.cohort_name),
        "oracle": risk_function_directions(states_test, INTERVENTIONS, reference_risk_oracle),
        "biology": risk_function_directions(states_test, INTERVENTIONS, biological_risk_equation),
    }
    scores, table = score_conformity(model, x_test, INTERVENTIONS, directions, threshold=responsive_threshold)
    intervention = table.rename(columns={"scored_prior": "scored"})[_INTERVENTION_COLUMNS]
    summary: dict[str, Any] = {
        "cohort": fitted.cohort_name,
        "variant": fitted.variant_name,
        "seed": fitted.seed,
    }
    if include_metadata:
        summary["config"] = {
            "n": len(fitted.cohort),
            "months": fitted.months,
            "test_size": fitted.test_size,
            "responsive_threshold": responsive_threshold,
        }
        summary["benchmark_identity"] = benchmark_identity(fitted.cohort_name).to_dict()
        summary["source_identity"] = source_identity()
    summary.update(
        {
            "n_train": len(fitted.y_train),
            "n_test": len(fitted.y_test),
            "auroc": metrics["roc_auc"],
            "auprc": metrics["average_precision"],
            "brier": metrics["brier_score"],
            "recovery_r2_mean": float(recovery["recovery_r2"].mean()),
            **{f"{name}_conformity": score for name, score in scores.items()},
            "conformity_rule": "fixed responsive threshold (icg_cast.conformity)",
        }
    )
    if include_metadata:
        summary["wall_clock_seconds"] = {
            "generate": fitted.generate_seconds,
            "fit": fitted.fit_seconds,
            "predict": predict_seconds,
            "total": perf_counter() - fitted.started_at,
        }
    else:
        summary["months"] = fitted.months
        summary["response_threshold"] = float(responsive_threshold)
    return summary, recovery, intervention
