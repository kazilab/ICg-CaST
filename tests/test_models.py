from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from icg_cast import SimConfig, models, simulate_cohort
from icg_cast.models import (
    biological_coherence_summary,
    calibration_metrics,
    evaluate_bundle,
    evaluate_bundle_predictions,
    feature_sets,
    predictive_metrics,
    train_baselines,
    validate_binary_target,
    validate_no_target_leakage,
)


@pytest.fixture(scope="module")
def trained_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    cohort, _ = simulate_cohort(SimConfig(n=80, months=72, seed=7))
    metrics, importance, counterfactual, bundle = train_baselines(cohort, seed=7)
    return cohort, metrics, importance, counterfactual, bundle


def test_feature_sets_exclude_target_derived_columns(trained_outputs) -> None:
    cohort = trained_outputs[0]
    forbidden = {
        "future_cancer_transition_event",
        "future_event_probability",
        "high_risk_transition_state",
        "state_final_latent_risk",
        "state_auc_latent_risk",
    }

    for set_name, cols in feature_sets(cohort).items():
        assert forbidden.isdisjoint(cols), set_name
        validate_no_target_leakage(cols, feature_set=set_name)


def test_feature_sets_report_split_and_combined_qaop_views(trained_outputs) -> None:
    cohort = trained_outputs[0]
    sets = feature_sets(cohort)

    assert sets["qAOP_state_final"]
    assert sets["qAOP_state_auc"]
    assert set(sets["qAOP_state"]) == set(sets["qAOP_state_final"]).union(
        sets["qAOP_state_auc"]
    )


@pytest.mark.parametrize(
    "column",
    [
        "future_cancer_transition_event",
        "future_event_probability",
        "high_risk_transition_state",
        "state_final_latent_risk",
        "state_auc_latent_risk",
    ],
)
def test_target_leakage_guard_rejects_endpoint_columns(column: str) -> None:
    with pytest.raises(ValueError, match="target-derived"):
        validate_no_target_leakage(["dose", column])


def test_train_baselines_output_schema(trained_outputs) -> None:
    _cohort, metrics, importance, counterfactual, bundle = trained_outputs

    assert {"feature_set", "model", "n_features", "roc_auc", "average_precision", "brier_score"}.issubset(
        metrics.columns
    )
    assert {"logistic_l2", "random_forest", "extra_trees"}.issubset(set(metrics["model"]))
    assert "multiomics_plus_qAOP" in set(metrics["feature_set"])
    assert metrics[["roc_auc", "average_precision", "brier_score"]].apply(np.isfinite).all().all()

    assert {
        "feature",
        "permutation_importance_mean_auc_drop",
        "permutation_importance_sd",
        "best_multiomics_model",
    }.issubset(importance.columns)
    assert len(importance) == len(bundle["feature_columns"])
    assert bundle["target"] == "future_cancer_transition_event"
    validate_no_target_leakage(bundle["feature_columns"], target=str(bundle["target"]))

    assert {
        "intervention",
        "expected_direction",
        "observed_direction",
        "failed_directionality_test",
        "mean_absolute_risk_change",
        "intervention_severity_weight",
    }.issubset(counterfactual.columns)


def test_train_baselines_handles_partial_observability_nans() -> None:
    cohort, _ = simulate_cohort(SimConfig(n=80, months=36, seed=17))
    omics_cols = [
        c for c in cohort.columns if c.startswith(("tx_", "epi_"))
    ]
    cohort.loc[cohort.index[::3], omics_cols] = np.nan

    metrics, importance, counterfactual, bundle = train_baselines(cohort, seed=17)

    assert not metrics.empty
    assert metrics[["roc_auc", "average_precision", "brier_score"]].apply(np.isfinite).all().all()
    assert not importance.empty
    assert not counterfactual.empty
    assert bundle["feature_set"] == "multiomics_plus_qAOP"


@pytest.mark.parametrize("index", [np.arange(19, -1, -1), np.repeat(np.arange(10) + 100, 2)])
def test_split_positions_keep_features_and_targets_aligned(index, monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep one perfectly predictive feature so any label misalignment is visible at evaluation.
    y = np.tile([0, 1], 10)
    cohort = pd.DataFrame({"dose": y, "event": y}, index=index)
    monkeypatch.setattr(models, "_baseline_models", lambda seed: {"logistic": LogisticRegression()})
    monkeypatch.setattr(models, "feature_sets", lambda df, target: {"multiomics_plus_qAOP": ["dose"]})
    metrics, _, _, bundle = train_baselines(cohort, seed=7, target="event")
    assert sorted(bundle["train_index"] + bundle["test_index"]) == list(range(len(y)))
    assert metrics.iloc[0]["roc_auc"] == 1
    for heldout in (True, False):
        prediction, calibration = evaluate_bundle_predictions(cohort, bundle, use_heldout=heldout)
        assert prediction.iloc[0]["roc_auc"] == 1
        assert prediction.iloc[0]["n"] == (len(bundle["test_index"]) if heldout else len(y))
        full_metrics, full_calibration, _, _ = evaluate_bundle(cohort, bundle, use_heldout=heldout)
        pd.testing.assert_frame_equal(prediction, full_metrics)
        pd.testing.assert_frame_equal(calibration, full_calibration)


@pytest.mark.parametrize("bad_label", [0.5, 2, -1, np.nan, np.inf, "unknown", pd.NA])
def test_invalid_labels_are_rejected_before_integer_conversion(bad_label) -> None:
    cohort = pd.DataFrame({"dose": [0.1, 0.9, 0.2], "event": [0, 1, bad_label]})
    y = cohort["event"].to_numpy()
    proba = cohort["dose"].to_numpy()
    model = LogisticRegression().fit(cohort[["dose"]], [0, 1, 0])
    bundle = {"model": model, "target": "event", "feature_columns": ["dose"]}
    with pytest.raises(ValueError, match="finite binary labels"):
        validate_binary_target(y)
    with pytest.raises(ValueError, match="finite binary labels"):
        train_baselines(cohort, seed=7, target="event")
    with pytest.raises(ValueError, match="finite binary labels"):
        evaluate_bundle(cohort, bundle)
    with pytest.raises(ValueError, match="finite binary labels"):
        predictive_metrics(y, proba)
    with pytest.raises(ValueError, match="finite binary labels"):
        calibration_metrics(y, proba)


def test_single_class_labels_are_valid_only_for_calibration() -> None:
    y = np.zeros(2)
    proba = np.array([0.1, 0.2])
    assert calibration_metrics(y, proba).iloc[-1]["observed_event_rate"] == 0
    with pytest.raises(ValueError, match="one class"):
        predictive_metrics(y, proba)
    with pytest.raises(ValueError, match="non-empty"):
        validate_binary_target(np.array([]))


def test_evaluate_bundle_output_schema(trained_outputs) -> None:
    cohort, _metrics, _importance, _counterfactual, bundle = trained_outputs
    metrics, calibration, counterfactual, coherence = evaluate_bundle(cohort, bundle)

    assert {"roc_auc", "average_precision", "brier_score", "event_rate", "mean_predicted_risk", "n"}.issubset(
        metrics.columns
    )
    assert metrics[["roc_auc", "average_precision", "brier_score"]].apply(np.isfinite).all().all()

    assert {
        "bin",
        "bin_low",
        "bin_high",
        "n",
        "observed_event_rate",
        "mean_predicted_risk",
        "expected_calibration_error",
    }.issubset(calibration.columns)
    assert "summary" in set(calibration["bin"].astype(str))

    assert {"intervention", "expected_direction", "observed_direction", "failed_directionality_test"}.issubset(
        counterfactual.columns
    )
    assert counterfactual["failed_directionality_test"].map(type).eq(bool).all()

    assert {
        "tested_intervention_count",
        "correct_direction_count",
        "biological_coherence_score",
        "effect_weighted_coherence",
        "severity_weighted_coherence",
        "severity_effect_weighted_coherence",
    }.issubset(coherence.columns)
    score = float(coherence["biological_coherence_score"].iloc[0])
    assert 0.0 <= score <= 1.0


def test_calibration_metrics_keeps_empty_bin_skeleton() -> None:
    y = np.array([0, 1, 1])
    proba = np.array([0.05, 0.25, 0.95])

    table = calibration_metrics(y, proba, n_bins=5)
    bins = table[table["bin"] != "summary"]

    assert len(bins) == 5
    assert bins["n"].tolist() == [1, 1, 0, 0, 1]
    assert bins.loc[bins["n"] == 0, "observed_event_rate"].isna().all()
    assert bins.loc[bins["n"] == 0, "mean_predicted_risk"].isna().all()


def test_calibration_metrics_uses_left_closed_bins() -> None:
    y = np.array([0, 1, 1])
    proba = np.array([0.0, 0.2, 1.0])

    table = calibration_metrics(y, proba, n_bins=5)
    bins = table[table["bin"] != "summary"]

    assert bins["n"].tolist() == [1, 1, 0, 0, 1]
    assert bins["mean_predicted_risk"].tolist()[:2] == [0.0, 0.2]
    assert bins["mean_predicted_risk"].iloc[-1] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad_proba",
    [
        np.array([-0.01, 0.5]),
        np.array([0.5, 1.01]),
        np.array([0.5, np.nan]),
    ],
)
def test_calibration_metrics_rejects_invalid_probabilities(bad_proba: np.ndarray) -> None:
    y = np.array([0, 1])

    with pytest.raises(ValueError, match=r"proba must lie in \[0, 1\]"):
        calibration_metrics(y, bad_proba, n_bins=5)


def test_biological_coherence_summary_scores_directionality() -> None:
    counterfactual = pd.DataFrame(
        [
            {"expected_direction": -1, "observed_direction": -1},
            {"expected_direction": -1, "observed_direction": 1},
            {"expected_direction": 0, "observed_direction": 1},
        ]
    )

    summary = biological_coherence_summary(counterfactual)

    assert summary["tested_intervention_count"].iloc[0] == 2
    assert summary["correct_direction_count"].iloc[0] == 1
    assert summary["biological_coherence_score"].iloc[0] == pytest.approx(0.5)


def test_effect_weights_use_magnitude_of_mean_signed_change() -> None:
    table = pd.DataFrame(
        {
            "expected_direction": [-1, -1, -1],
            "observed_direction": [-1, 0, 1],
            "mean_signed_risk_change": [-0.12, 0, 0.04],
            "mean_risk_change_magnitude": [0.20, 0.40, 0.05],
        }
    )
    summary = biological_coherence_summary(table).iloc[0]
    assert summary["biological_coherence_score"] == pytest.approx(1 / 3)
    assert summary["effect_weighted_coherence"] == pytest.approx(0.75)
