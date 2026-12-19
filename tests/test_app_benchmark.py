"""Compatibility checks for the workbench benchmark and its downloads."""

import json
from unittest.mock import patch

import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from icg_cast.app.benchmark import _benchmark
from icg_cast.bottleneck import MechanismBottleneckClassifier
from icg_cast.conformity import responsive_passes
from icg_cast.interventions import EXPECTED_DIRECTIONS_PRIOR, INTERVENTIONS, dgp_directions


def test_benchmark_reuses_predictions_and_preserves_exports(tmp_path, monkeypatch):
    # Keep the real fit and scoring path, with a single tree for a fast test.
    model = MechanismBottleneckClassifier
    monkeypatch.setattr(model, "_stage1", lambda self: DecisionTreeRegressor(random_state=self.random_state))
    outdir = tmp_path / "staging"
    cohort = "misspecified_signs_v2"
    threshold = 0.012
    with patch.object(model, "predict_proba", autospec=True, side_effect=model.predict_proba) as predict:
        result = _benchmark(
            cohort_name=cohort,
            variant_name="sign_constrained",
            seed=7,
            n=120,
            months=72,
            test_size=0.25,
            responsive_threshold=threshold,
            outdir=outdir,
        )
    # One prediction for discrimination, one reference and one per intervention.
    assert predict.call_count == 2 + len(INTERVENTIONS)
    assert set(result) == {"outdir", "summary", "recovery", "intervention"}
    assert result["outdir"] == outdir
    assert len(pd.read_csv(outdir / f"{cohort}_sign_constrained_cohort.csv")) == 120
    pd.testing.assert_frame_equal(pd.read_csv(outdir / "bottleneck_recovery.csv"), result["recovery"])
    summary = json.loads((outdir / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary == result["summary"]
    assert summary["months"] == 72
    assert (summary["n_train"], summary["n_test"], summary["response_threshold"]) == (90, 30, threshold)

    # CSV has no integer width. NumPy 1.x uses 32-bit native integers on Windows.
    direction_sets = ("prior", "dgp", "oracle", "biology")
    table = pd.read_csv(
        outdir / "intervention_conformity.csv",
        dtype={f"expected_direction_{name}": int for name in direction_sets},
    )
    pd.testing.assert_frame_equal(table, result["intervention"])
    assert list(table) == [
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
    assert table["intervention"].tolist() == list(INTERVENTIONS)
    assert table["expected_direction_prior"].tolist() == [EXPECTED_DIRECTIONS_PRIOR[k] for k in INTERVENTIONS]
    dgp = dgp_directions(cohort)
    assert table["expected_direction_dgp"].tolist() == [dgp[k] for k in INTERVENTIONS]
    assert table["scored"].equals(table["expected_direction_prior"] != 0)
    for name in direction_sets:
        expected = table[f"expected_direction_{name}"].to_numpy()
        passes = responsive_passes(table["mean_risk_change"].to_numpy(), expected, threshold=threshold)
        assert table[f"passes_{name}"].tolist() == passes.tolist()
        assert summary[f"{name}_conformity"] == passes[expected != 0].mean()
