"""The public task API and the benchmark runner should agree."""

import warnings

import numpy as np
import pandas as pd
import pytest

from icg_cast.benchmark import (
    BenchmarkResult,
    load_variant,
    run_benchmark,
    task_cross_host_generalization,
    task_risk_prediction,
)
from icg_cast.benchmark.conformity_bootstrap import bootstrap_conformity
from icg_cast.benchmark.scoring import results_to_dataframe


class _RiskModel:
    def predict_proba(self, X):
        risk = X["risk"].to_numpy()
        return np.column_stack([1 - risk, risk])


def test_brier_preserves_exact_probabilities_and_rejects_out_of_range_values():
    X = pd.DataFrame({"risk": [0.0, 1.0]})
    model = _RiskModel()
    assert task_risk_prediction(model, X, np.array([0, 1])) == {
        "auroc": 1.0,
        "auprc": 1.0,
        "brier": 0.0,
        "mean_proba": 0.5,
        "event_rate": 0.5,
    }
    assert task_risk_prediction(model, X, np.array([1, 0]))["brier"] == 1.0
    with pytest.raises(ValueError):
        task_risk_prediction(model, X * 2, np.array([0, 1]))


def test_transfer_gap_requires_two_classes_in_each_cohort():
    X = pd.DataFrame({"risk": [0.1, 0.9]})
    y = np.array([0, 1])
    model = _RiskModel()
    assert task_cross_host_generalization(model, X, y, X, 1 - y) == {
        "auroc_source": 1.0,
        "auroc_target": 0.0,
        "transfer_gap": 1.0,
    }
    with pytest.raises(ValueError, match="source cohort labels"):
        task_cross_host_generalization(model, X, y * 0, X, y)
    with pytest.raises(ValueError, match="target cohort labels"):
        task_cross_host_generalization(model, X, y, X, y * 0)


@pytest.mark.parametrize(
    ("changes", "draws", "reason"),
    [([], 3, "subject"), ([np.nan], 3, "finite"), ([np.inf], 0, "finite"), ([0.2], -1, "n_bootstrap")],
)
def test_bootstrap_rejects_invalid_inputs(changes, draws, reason):
    with pytest.raises(ValueError, match=reason):
        bootstrap_conformity(
            None,
            pd.DataFrame(index=range(len(changes))),
            {"a": {}},
            {"a": 1},
            {"a": -1},
            deltas=np.asarray(changes)[:, None],
            n_bootstrap=draws,
        )


def test_unscored_direction_set_has_undefined_interval_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = bootstrap_conformity(
            None,
            pd.DataFrame(index=range(3)),
            {"a": {}},
            {"a": 0},
            {"a": 1},
            deltas=np.full((3, 1), 0.1),
            n_bootstrap=10,
        )
    assert np.isnan(result["prior_conformity"]).all()
    assert result["dgp_conformity"] == (1.0, 1.0, 1.0)


def test_flat_scores_preserve_recorded_identity_without_backfilling_history():
    variant = load_variant("linear_lowhet")
    current = run_benchmark(variant, "model", "v1", {"risk_prediction": {"auroc": 0.9}})
    previous = BenchmarkResult(variant.name, variant.hash(), "old", "v0")
    assert not any(key.startswith("identity__") for key in previous.to_row())
    frame = results_to_dataframe([current, previous])
    assert frame.loc[0, "rp__auroc"] == 0.9
    for key, value in current.benchmark_identity.items():
        assert frame.loc[0, f"identity__{key}"] == value
        assert pd.isna(frame.loc[1, f"identity__{key}"])
