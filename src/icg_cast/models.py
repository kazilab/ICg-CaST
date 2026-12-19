"""Baseline feature-set definitions and modeling helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET_DERIVED_COLUMNS: tuple[str, ...] = (
    "future_event_probability",
    "high_risk_transition_state",
    "state_final_latent_risk",
    "state_auc_latent_risk",
)


def validate_no_target_leakage(
    features: Sequence[str],
    target: str = "future_cancer_transition_event",
    feature_set: str = "feature set",
) -> None:
    """Raise when a model feature list contains endpoint-derived columns."""
    forbidden = {target, *TARGET_DERIVED_COLUMNS}
    leaky = sorted(
        {
            col
            for col in features
            if col in forbidden or col.startswith("future_") or col == "high_risk_transition_state" or "latent_risk" in col
        }
    )
    if leaky:
        raise ValueError(f"{feature_set} contains target-derived feature(s): {', '.join(leaky)}")


def feature_sets(df: pd.DataFrame, target: str = "future_cancer_transition_event") -> dict[str, list[str]]:
    """Return deterministic feature groups used by baseline models.

    ``qAOP_state`` intentionally preserves the historical combined final-state
    plus AUC state view for continuity, even though those two summaries can be
    strongly collinear. ``qAOP_state_final`` and ``qAOP_state_auc`` expose the
    split views for reports that need to inspect that sensitivity directly.
    """
    sets: dict[str, list[str]] = {}
    sets["chemical_KCC_host"] = [
        c for c in df.columns if c.startswith("kcc") or c.startswith("host_") or c == "dose"
    ]
    sets["qAOP_state_final"] = [
        c
        for c in df.columns
        if c.startswith("state_final_") and "latent_risk" not in c
    ]
    sets["qAOP_state_auc"] = [
        c
        for c in df.columns
        if c.startswith("state_auc_") and "latent_risk" not in c
    ]
    sets["qAOP_state"] = [
        c
        for c in df.columns
        if (c.startswith("state_final_") or c.startswith("state_auc_")) and "latent_risk" not in c
    ]
    sets["transcriptomic"] = [c for c in df.columns if c.startswith("tx_")]
    sets["epigenomic"] = [c for c in df.columns if c.startswith("epi_")]
    sets["mutational_signature"] = [c for c in df.columns if c.startswith("sig_activity_") or c == "mut_total_count"]
    sets["multiomics_plus_qAOP"] = sorted(set().union(*sets.values()))
    for set_name, cols in sets.items():
        validate_no_target_leakage(cols, target=target, feature_set=set_name)
    return sets


def _binary_labels(y: np.ndarray, context: str, *, require_both: bool = True) -> np.ndarray:
    """Check labels before integer conversion can truncate a fractional target."""
    values = np.asarray(y)
    if values.ndim != 1 or not values.size:
        raise ValueError(f"{context} must be a non-empty one-dimensional array")
    invalid = f"{context} must contain finite binary labels encoded as 0/1"
    try:
        values = _real_vector(values, context)
    except ValueError as exc:
        raise ValueError(invalid) from exc
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError(invalid)
    if require_both and values.min() == values.max():
        raise ValueError(f"{context} has one class ({int(values[0])}); increase n/months or change seed")
    return values.astype(int)


def validate_binary_target(y: np.ndarray, context: str = "target") -> None:
    """Require a binary target containing both 0 and 1."""
    _binary_labels(y, context)


def _baseline_models(seed: int) -> dict[str, object]:
    return {
        "logistic_l2": make_pipeline(
            SimpleImputer(strategy="mean", add_indicator=True),
            StandardScaler(with_mean=True),
            LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs"),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="mean", add_indicator=True),
            RandomForestClassifier(
                n_estimators=180,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
        ),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="mean", add_indicator=True),
            ExtraTreesClassifier(
                n_estimators=180,
                max_features="sqrt",
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
        ),
    }


def train_baselines(
    df: pd.DataFrame,
    seed: int,
    target: str = "future_cancer_transition_event",
    test_size: float = 0.30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Train baseline models and save split positions relative to the input row order."""
    from . import __version__
    from .counterfactuals import counterfactual_tests

    y = _binary_labels(df[target].to_numpy(), "target")
    fsets = feature_sets(df, target=target)
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    validate_binary_target(y_train, context="train target")
    validate_binary_target(y_test, context="test target")

    metrics = []
    best_model = None
    best_auc = -np.inf
    best_cols: list[str] = []
    best_name = ""

    for set_name, cols in fsets.items():
        x_train = train_df[cols]
        x_test = test_df[cols]

        for model_name, model in _baseline_models(seed).items():
            model.fit(x_train, y_train)
            proba = model.predict_proba(x_test)[:, 1]
            auc = roc_auc_score(y_test, proba)
            ap = average_precision_score(y_test, proba)
            brier = brier_score_loss(y_test, proba)
            metrics.append(
                {
                    "feature_set": set_name,
                    "model": model_name,
                    "n_features": len(cols),
                    "roc_auc": auc,
                    "average_precision": ap,
                    "brier_score": brier,
                }
            )
            if set_name == "multiomics_plus_qAOP" and auc > best_auc:
                best_auc = auc
                best_model = model
                best_cols = cols
                best_name = model_name

    if best_model is None:
        raise RuntimeError("no multiomics_plus_qAOP model was fit")
    x_test = test_df[best_cols]
    perm = permutation_importance(best_model, x_test, y_test, n_repeats=4, random_state=seed, scoring="roc_auc")
    importance = pd.DataFrame(
        {
            "feature": best_cols,
            "permutation_importance_mean_auc_drop": perm.importances_mean,
            "permutation_importance_sd": perm.importances_std,
            "best_multiomics_model": best_name,
        }
    ).sort_values("permutation_importance_mean_auc_drop", ascending=False)

    counterfactual = counterfactual_tests(best_model, test_df, best_cols)
    metrics_df = pd.DataFrame(metrics).sort_values(["roc_auc", "average_precision"], ascending=False)
    bundle: dict[str, object] = {
        "model": best_model,
        "model_name": best_name,
        "feature_set": "multiomics_plus_qAOP",
        "feature_columns": best_cols,
        "target": target,
        "seed": seed,
        "test_size": test_size,
        "train_index": train_idx.tolist(),
        "test_index": test_idx.tolist(),
        "package_version": __version__,
    }
    return metrics_df, importance, counterfactual, bundle


def train_and_evaluate(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Backward-compatible helper returning metrics, importance, and counterfactual table."""
    metrics, importance, counterfactual, _bundle = train_baselines(df, seed=seed)
    return metrics, importance, counterfactual


def predictive_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Binary predictive metrics for a fitted classifier."""
    y = _binary_labels(y, "evaluation target")
    proba = _probabilities(proba, y)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "average_precision": float(average_precision_score(y, proba)),
        "brier_score": float(brier_score_loss(y, proba)),
        "event_rate": float(np.mean(y)),
        "mean_predicted_risk": float(np.mean(proba)),
        "n": float(len(y)),
    }


def _real_vector(values: np.ndarray | pd.Series, context: str) -> np.ndarray:
    """Convert metric inputs without silently discarding imaginary or date components."""
    array = np.asarray(values)
    invalid = f"{context} must be a one-dimensional array of real numbers"
    if array.ndim != 1 or array.dtype.kind in "cMm":
        raise ValueError(invalid)
    if array.dtype.kind == "O" and any(
        isinstance(value, (complex, np.complexfloating, np.datetime64, np.timedelta64)) for value in array
    ):
        raise ValueError(invalid)
    try:
        return array.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(invalid) from exc


def _probabilities(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    values = _real_vector(proba, "proba")
    if values.shape != y.shape:
        raise ValueError("proba and target must have matching shapes")
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("proba must lie in [0, 1]")
    return values


def calibration_metrics(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Return simple aggregate calibration diagnostics.

    The table always contains ``n_bins`` bin rows plus one summary row. Empty
    bins retain their skeleton with ``n=0`` and NaN rates, matching
    ``validation.calibration.calibration_curve``. Bins use the conventional
    left-closed, right-open intervals ``[low, high)``, except the final bin
    includes ``proba == 1``.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    n_bins = int(n_bins)
    y = _binary_labels(y, "calibration target", require_both=False)
    proba = _probabilities(proba, y)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_id = np.digitize(proba, bins[1:-1], right=False)
    ece = 0.0
    rows = []
    for i in range(n_bins):
        mask = bin_id == i
        count = int(np.sum(mask))
        if count:
            observed = float(np.mean(y[mask]))
            predicted = float(np.mean(proba[mask]))
            weight = float(np.mean(mask))
            ece += weight * abs(observed - predicted)
        else:
            observed = np.nan
            predicted = np.nan
        rows.append(
            {
                "bin": i,
                "bin_low": float(bins[i]),
                "bin_high": float(bins[i + 1]),
                "n": count,
                "observed_event_rate": observed,
                "mean_predicted_risk": predicted,
            }
        )
    summary = {
        "bin": "summary",
        "bin_low": np.nan,
        "bin_high": np.nan,
        "n": int(len(y)),
        "observed_event_rate": float(np.mean(y)),
        "mean_predicted_risk": float(np.mean(proba)),
        "expected_calibration_error": float(ece),
    }
    return pd.concat([pd.DataFrame(rows), pd.DataFrame([summary])], ignore_index=True)


def _weighted_directional_coherence(
    correct: np.ndarray,
    weights: np.ndarray,
    *,
    context: str,
) -> float:
    if not np.isfinite(weights).all() or np.any(weights < 0.0):
        raise ValueError(f"{context} weights must be finite and non-negative")
    with np.errstate(over="ignore"):
        denom = float(weights.sum())
    if not np.isfinite(denom):
        raise ValueError(f"{context} weights must have a finite sum")
    return float(weights[correct].sum() / denom) if denom > 0 else float("nan")


def _directions(rows: pd.DataFrame, column: str) -> np.ndarray:
    values = _real_vector(rows[column], column)
    if not np.isin(values, (-1, 0, 1)).all():
        raise ValueError(f"{column} must contain only -1, 0 or 1")
    return values


def _counterfactual_signs(counterfactual: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return expected directions, a scoring mask and matches for scored rows only."""
    expected = _directions(counterfactual, "expected_direction")
    scored = expected != 0
    if not scored.any():
        return expected, scored, np.empty(0, dtype=bool)
    observed = _directions(counterfactual.loc[scored], "observed_direction")
    return expected, scored, observed == expected[scored]


def counterfactual_direction_table(counterfactual: pd.DataFrame) -> pd.DataFrame:
    """Annotate sign matches; an intervention with no expected direction is unscored."""
    expected, scored, correct = _counterfactual_signs(counterfactual)
    matched = pd.Series(pd.NA, index=counterfactual.index, dtype="boolean")
    matched.loc[scored] = correct
    signs = pd.Series(expected, index=counterfactual.index)
    return counterfactual.assign(
        expected_sign=signs.map({-1: "decrease", 0: "neutral", 1: "increase"}),
        coherent=matched,
    )


def biological_coherence_summary(
    counterfactual: pd.DataFrame,
    severity_column: str = "intervention_severity_weight",
) -> pd.DataFrame:
    """Score sign matches, weighting effects by the magnitude of the signed mean change."""
    _, mask, correct = _counterfactual_signs(counterfactual)
    result = {
        "tested_intervention_count": len(correct),
        "correct_direction_count": int(correct.sum()),
        "biological_coherence_score": float(correct.mean()) if correct.size else np.nan,
        "effect_weighted_coherence": np.nan,
        "severity_weighted_coherence": np.nan,
        "severity_effect_weighted_coherence": np.nan,
    }
    if not correct.size:
        return pd.DataFrame([result])

    scored = counterfactual.loc[mask]
    # Older exports use the word "absolute" for a signed difference in probability.
    delta_column = (
        "mean_signed_risk_change" if "mean_signed_risk_change" in scored else "mean_absolute_risk_change"
    )
    deltas = None
    if delta_column in scored:
        deltas = np.abs(_real_vector(scored[delta_column], delta_column))
        result["effect_weighted_coherence"] = _weighted_directional_coherence(
            correct, deltas, context=delta_column
        )
    if severity_column in scored:
        severity = _real_vector(scored[severity_column], severity_column)
        result["severity_weighted_coherence"] = _weighted_directional_coherence(
            correct, severity, context=severity_column
        )
        if deltas is not None:
            with np.errstate(over="ignore"):
                weights = severity * deltas
            result["severity_effect_weighted_coherence"] = _weighted_directional_coherence(
                correct, weights, context=f"{severity_column} * {delta_column}"
            )
    return pd.DataFrame([result])


def _split_positions(values: object, name: str, size: int) -> list[int]:
    # Keep mixed inputs as objects so [True, 2] cannot silently become [1, 2].
    positions = np.asarray(values, dtype=object)
    if positions.ndim != 1 or not positions.size or any(
        isinstance(i, (bool, np.timedelta64)) or not isinstance(i, (int, np.integer)) or not 0 <= i < size
        for i in positions
    ):
        raise ValueError(f"{name} must contain a non-empty list of integer positions within the cohort.")
    if len(set(positions)) != len(positions):
        raise ValueError(f"{name} contains duplicate positions.")
    return positions.tolist()


def _evaluation_rows(df: pd.DataFrame, bundle: dict[str, object], use_heldout: bool) -> pd.DataFrame:
    if not use_heldout or bundle.get("test_index") is None:
        return df
    test = _split_positions(bundle["test_index"], "test_index", len(df))
    if bundle.get("train_index") is not None:
        train = _split_positions(bundle["train_index"], "train_index", len(df))
        if len(train) + len(test) != len(df) or not set(train).isdisjoint(test):
            raise ValueError("Stored train and test splits must cover the original cohort without overlap.")
    return df.iloc[test]


def evaluate_bundle_predictions(
    df: pd.DataFrame,
    bundle: dict[str, object],
    use_heldout: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute predictive and calibration tables without running interventions.

    Held-out evaluation requires the original cohort in its training-time row order.
    """
    feature_columns = list(bundle["feature_columns"])
    target = str(bundle.get("target", "future_cancer_transition_event"))
    validate_no_target_leakage(feature_columns, target=target, feature_set="model bundle")
    eval_df = _evaluation_rows(df, bundle, use_heldout)
    y = eval_df[target].to_numpy()
    proba = bundle["model"].predict_proba(eval_df[feature_columns])[:, 1]
    return pd.DataFrame([predictive_metrics(y, proba)]), calibration_metrics(y, proba)


def evaluate_bundle(
    df: pd.DataFrame,
    bundle: dict[str, object],
    use_heldout: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate a saved baseline model bundle on a cohort."""
    from .counterfactuals import counterfactual_tests

    eval_df = _evaluation_rows(df, bundle, use_heldout)
    metrics, calibration = evaluate_bundle_predictions(eval_df, bundle, use_heldout=False)
    counterfactual = counterfactual_tests(bundle["model"], eval_df, list(bundle["feature_columns"]))
    coherence = biological_coherence_summary(counterfactual)
    return metrics, calibration, counterfactual, coherence
