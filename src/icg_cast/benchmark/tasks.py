"""ICg-Bench task implementations.

Each task accepts a fitted model and returns a flat dictionary of metrics.
Risk and transfer tasks use `predict_proba`. Latent recovery uses
`predict_bottleneck`, and the intervention task uses `InterventionModel`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

from ..conformity import DEFAULT_RESPONSE_THRESHOLD, InterventionModel, score_conformity
from ..models import predictive_metrics, validate_binary_target


class _SupportsProba(Protocol):
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


class _SupportsBottleneck(Protocol):
    def predict_bottleneck(self, X: pd.DataFrame) -> pd.DataFrame: ...


def task_risk_prediction(
    model: _SupportsProba,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Score held-out probabilities with the same metrics as the benchmark runner."""
    metrics = predictive_metrics(y_test, model.predict_proba(X_test)[:, 1])
    return {
        "auroc": metrics["roc_auc"],
        "auprc": metrics["average_precision"],
        "brier": metrics["brier_score"],
        "mean_proba": metrics["mean_predicted_risk"],
        "event_rate": metrics["event_rate"],
    }


def task_latent_recovery(
    model: _SupportsBottleneck,
    X_test: pd.DataFrame,
    S_true: pd.DataFrame,
) -> dict[str, float]:
    """Per-state R^2 of the bottleneck against true qAOP state."""
    S_hat = model.predict_bottleneck(X_test)
    common = [c for c in S_true.columns if c in S_hat.columns]
    if not common:
        raise ValueError("S_true and S_hat share no columns")
    per_state = {
        f"r2__{c}": float(r2_score(S_true[c].to_numpy(), S_hat[c].to_numpy()))
        for c in common
    }
    per_state["r2_mean"] = float(np.mean(list(per_state.values())))
    per_state["n_states"] = int(len(common))
    return per_state


def task_intervention_conformity(
    model: InterventionModel,
    X_test: pd.DataFrame,
    interventions: Mapping[str, Mapping[str, float]],
    expected_directions: Mapping[str, int],
    threshold: float = DEFAULT_RESPONSE_THRESHOLD,
) -> dict[str, float]:
    """Mechanism counterfactual conformity for bottleneck-aware models.

    `interventions` maps intervention name -> {bottleneck_unit: scale_factor}.
    `expected_directions` maps intervention name -> -1 / 0 / +1.

    Uses the canonical fixed responsive rule in :mod:`icg_cast.conformity`:
    a scored intervention passes only if its mean predicted-risk change has
    the expected sign and magnitude ``>= threshold``. A model that does not
    respond scores 0, not 1. (Earlier versions credited ``|delta| <= 1e-3``
    as a pass; that tolerant rule is available only as
    :func:`icg_cast.conformity.tolerant_conformity`, for illustration.)
    """
    scores, table = score_conformity(
        model, X_test, interventions, {"task": expected_directions}, threshold=threshold
    )
    out: dict[str, float] = {
        "conformity_score": scores["task"],
        "n_scored": float(table["scored_task"].sum()),
        "response_threshold": float(threshold),
    }
    for row in table.itertuples(index=False):
        out[f"delta__{row.intervention}"] = float(row.mean_risk_change)
    return out


def task_cross_host_generalization(
    model: _SupportsProba,
    X_source_test: pd.DataFrame,
    y_source_test: np.ndarray,
    X_target_test: pd.DataFrame,
    y_target_test: np.ndarray,
) -> dict[str, float]:
    """Source vs. target AUROC under a host-distribution shift.

    The model is assumed to be already fitted on a *source* cohort. This task
    only evaluates; it never re-fits.
    """
    validate_binary_target(y_source_test, "source cohort labels")
    validate_binary_target(y_target_test, "target cohort labels")
    src_proba = model.predict_proba(X_source_test)[:, 1]
    tgt_proba = model.predict_proba(X_target_test)[:, 1]
    src_auc = float(roc_auc_score(y_source_test, src_proba))
    tgt_auc = float(roc_auc_score(y_target_test, tgt_proba))
    return {
        "auroc_source": src_auc,
        "auroc_target": tgt_auc,
        "transfer_gap": float(src_auc - tgt_auc),
    }
