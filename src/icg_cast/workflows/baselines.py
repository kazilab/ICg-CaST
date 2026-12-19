"""Train, evaluate and report the same baseline models in both interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .._branding import PROJECT_NAME
from ..io import ensure_dir
from ..models import (
    biological_coherence_summary,
    evaluate_bundle,
    evaluate_bundle_predictions,
    train_baselines,
)
from ..plotting import plot_metrics


@dataclass
class Evaluation:
    metrics: pd.DataFrame
    calibration: pd.DataFrame
    full_cohort: bool
    paths: dict[str, Path]


@dataclass
class Training:
    metrics: pd.DataFrame
    importance: pd.DataFrame
    coherence: pd.DataFrame
    bundle: dict[str, Any]
    paths: dict[str, Path]
    evaluation: Evaluation | None = None


def _write_model_card(
    path: Path,
    bundle: dict[str, Any],
    scores: pd.Series,
    coherence: pd.DataFrame,
    *,
    scope: str,
) -> Path:
    lines = [
        f"# {PROJECT_NAME} Baseline Model Card",
        "",
        "## Intended Use",
        "Synthetic theory-development experiments only.",
        "",
        "## Prohibited Use",
        "Do not use this model for clinical, individual-risk, environmental safety, or regulatory decisions.",
        "",
        "## Training Data",
        f"Synthetic {PROJECT_NAME} cohort generated under explicit simulation assumptions.",
        "",
        "## Model",
        f"- model: {bundle['model_name']}",
        f"- feature set: {bundle['feature_set']}",
        f"- target: {bundle.get('target', 'future_cancer_transition_event')}",
        f"- number of features: {len(bundle['feature_columns'])}",
        f"- seed: {bundle.get('seed')}",
        f"- package version: {bundle.get('package_version')}",
        "",
        f"## {scope}",
        f"- ROC AUC: {scores['roc_auc']}",
        f"- average precision: {scores['average_precision']}",
        f"- Brier score: {scores['brier_score']}",
        "",
        "## Counterfactual Coherence",
        f"- biological coherence score: {coherence['biological_coherence_score'].iloc[0]}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_evaluation(
    outdir: Path,
    bundle: dict[str, Any],
    metrics: pd.DataFrame,
    calibration: pd.DataFrame,
    counterfactual: pd.DataFrame,
    coherence: pd.DataFrame,
    *,
    full_cohort: bool,
) -> Evaluation:
    """Keep the model card and all evaluation tables on the same split."""
    paths = {
        "evaluation metrics": outdir / "evaluation_metrics.csv",
        "calibration": outdir / "calibration_metrics.csv",
        "evaluation counterfactuals": outdir / "evaluation_counterfactual_tests.csv",
        "evaluation biological coherence": outdir / "evaluation_biological_coherence.csv",
    }
    metrics.to_csv(paths["evaluation metrics"], index=False)
    calibration.to_csv(paths["calibration"], index=False)
    counterfactual.to_csv(paths["evaluation counterfactuals"], index=False)
    coherence.to_csv(paths["evaluation biological coherence"], index=False)
    paths["evaluation model card"] = _write_model_card(
        outdir / "evaluation_model_card.md",
        bundle,
        metrics.iloc[0],
        coherence,
        scope="Full-cohort evaluation"
        if full_cohort
        else "Evaluation on the stored test split used for model selection",
    )
    return Evaluation(metrics, calibration, full_cohort, paths)


def run_evaluation(
    cohort: pd.DataFrame, bundle: dict[str, Any], outdir: str | Path, *, full_cohort: bool
) -> Evaluation:
    """Evaluate a saved bundle. Only call a split held out if it actually exists."""
    if not full_cohort and bundle.get("test_index") is None:
        raise ValueError("This model has no stored test split. Choose full-cohort evaluation explicitly.")
    tables = evaluate_bundle(cohort, bundle, use_heldout=not full_cohort)
    return _write_evaluation(ensure_dir(outdir), bundle, *tables, full_cohort=full_cohort)


def run_training(
    cohort: pd.DataFrame,
    outdir: str | Path,
    *,
    seed: int,
    target: str,
    test_size: float,
    plots: bool,
    evaluate: bool = False,
    full_cohort: bool = False,
) -> Training:
    """Export the chosen model and optionally evaluate it on this same cohort."""
    outdir = ensure_dir(outdir)
    metrics, importance, counterfactual, bundle = train_baselines(
        cohort, seed=seed, target=target, test_size=test_size
    )
    # The table is sorted globally. The bundle is chosen within one feature set.
    selected = metrics.loc[
        (metrics["model"] == bundle["model_name"]) & (metrics["feature_set"] == bundle["feature_set"])
    ]
    if len(selected) != 1:
        raise ValueError("Expected exactly one metrics row for the saved model and feature set.")
    coherence = biological_coherence_summary(counterfactual)
    paths = {
        "metrics": outdir / "model_metrics.csv",
        "importance": outdir / "permutation_importance.csv",
        "counterfactuals": outdir / "counterfactual_tests.csv",
        "biological coherence": outdir / "biological_coherence.csv",
        "model bundle": outdir / "model_bundle.joblib",
    }
    metrics.to_csv(paths["metrics"], index=False)
    importance.to_csv(paths["importance"], index=False)
    counterfactual.to_csv(paths["counterfactuals"], index=False)
    coherence.to_csv(paths["biological coherence"], index=False)
    joblib.dump(bundle, paths["model bundle"])
    paths["model card"] = _write_model_card(
        outdir / "model_card.md",
        bundle,
        selected.iloc[0],
        coherence,
        scope="Selected model metrics on the test split used for model selection",
    )
    if plots:
        paths["plot"] = plot_metrics(metrics, outdir)

    result = Training(metrics, importance, coherence, bundle, paths)
    if evaluate and full_cohort:
        result.evaluation = run_evaluation(cohort, bundle, outdir, full_cohort=True)
    elif evaluate:
        # The same model and rows were just used for the counterfactual tests.
        scores, calibration = evaluate_bundle_predictions(cohort, bundle)
        result.evaluation = _write_evaluation(
            outdir, bundle, scores, calibration, counterfactual, coherence, full_cohort=False
        )
    return result
