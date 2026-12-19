"""Edge cases shared by the public validation helpers and the legacy tables."""

import numpy as np
import pandas as pd
import pytest

from icg_cast.models import counterfactual_direction_table, predictive_metrics
from icg_cast.validation import (
    biological_coherence_summary,
    calibration_curve,
    calibration_metrics,
    expected_calibration_error,
    pathway_attribution_consistency,
    severity_effect_weighted_biological_coherence,
    severity_weighted_biological_coherence,
)


@pytest.mark.parametrize("bins", [True, 0, -1, 1.5])
def test_calibration_rejects_invalid_bin_counts(bins):
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0, 1], [1, 0], n_bins=bins)


@pytest.mark.parametrize(
    "values",
    [[0.2j, 1], np.array([np.complex128(1j), 1], dtype=object), np.array([0, 1], dtype="timedelta64[D]")],
)
def test_metrics_reject_non_real_inputs_before_conversion(values):
    for metric in (calibration_metrics, predictive_metrics):
        with pytest.raises(ValueError, match="proba"):
            metric([0, 1], values)
        with pytest.raises(ValueError, match="finite binary labels"):
            metric(values, [0.2, 0.8])


def test_calibration_curve_keeps_empty_bins_and_excludes_summary():
    predicted, observed, counts = calibration_curve([0, 1], [0, 1], n_bins=np.int64(3))
    np.testing.assert_equal(predicted, [0, np.nan, 1])
    np.testing.assert_equal(observed, [0, np.nan, 1])
    np.testing.assert_equal(counts, [1, 0, 1])
    assert expected_calibration_error([0, 0], [0, 1], n_bins=1) == 0.5


@pytest.mark.parametrize("expected", [[], [0, 0]])
def test_unscored_rows_need_no_observation_and_keep_the_summary(expected):
    rows = pd.DataFrame({"expected_direction": expected})
    assert counterfactual_direction_table(rows)["coherent"].isna().all()
    result = biological_coherence_summary(rows).iloc[0]
    assert result.iloc[:2].tolist() == [0, 0]
    assert result.iloc[2:].isna().all()


def test_direction_annotations_and_scores_agree_on_neutral_rows():
    rows = pd.DataFrame(
        {
            "expected_direction": ["-1", "0", "1"],
            "observed_direction": [-1, np.nan, 0],
            "weight": [0, np.nan, 0],
            "mean_absolute_risk_change": [-0.1, np.nan, 0.2],
        },
        index=[5, 5, 3],
    )
    annotated = counterfactual_direction_table(rows)
    assert annotated["expected_sign"].tolist() == ["decrease", "neutral", "increase"]
    assert annotated["coherent"].tolist() == [True, pd.NA, False]
    summary = biological_coherence_summary(rows, severity_column="weight").iloc[0]
    assert summary["tested_intervention_count"] == 2
    assert summary["biological_coherence_score"] == annotated["coherent"].mean() == 0.5
    assert summary["effect_weighted_coherence"] == pytest.approx(1 / 3)
    assert np.isnan(severity_weighted_biological_coherence(rows, "weight"))
    assert np.isnan(severity_effect_weighted_biological_coherence(rows, "weight"))


@pytest.mark.parametrize("column", ["expected_direction", "observed_direction"])
@pytest.mark.parametrize("value", [np.nan, 1.2, 2])
def test_invalid_directions_are_not_truncated(column, value):
    rows = pd.DataFrame({"expected_direction": [1], "observed_direction": [1]})
    rows[column] = value
    for metric in (counterfactual_direction_table, biological_coherence_summary):
        with pytest.raises(ValueError, match=column):
            metric(rows)


@pytest.mark.parametrize("weight", [-1, np.nan, np.inf, 1e308])
def test_coherence_rejects_invalid_severity_weights_or_totals(weight):
    rows = pd.DataFrame({"expected_direction": [1, 1], "observed_direction": [0, 1], "w": weight})
    with pytest.raises(ValueError, match="w weights"):
        severity_weighted_biological_coherence(rows, "w")


def test_pathway_column_can_hold_feature_names_without_losing_unique_feature_counts():
    rows = pd.DataFrame({"pathway": pd.Categorical(["a", "b", "a", "c"]), "score": [2, -3, 1, -1]})
    table = pathway_attribution_consistency(rows, {"a": "x", "b": "x"}, "pathway", "score")
    grouped = table.set_index("pathway")
    assert grouped["total_importance"].dtype == rows["score"].dtype
    assert grouped.loc["x", "n_features"] == 2
    assert grouped.loc["x", "total_importance"] == 0
    assert grouped.loc["unmapped", "total_importance"] == -1
    assert grouped["share_of_total"].isna().all()


def test_pathway_name_can_also_be_an_input_score_column():
    rows = pd.DataFrame({"id": ["a", "b"], "pathway": ["0.25", "0.75"]})
    table = pathway_attribution_consistency(rows, {"a": "x", "b": "x"}, "id", "pathway")
    assert table["total_importance"].item() == 1
    with pytest.raises(ValueError, match="distinct"):
        pathway_attribution_consistency(rows, {}, "id", "id")


@pytest.mark.parametrize("name,score", [(None, 1), (" ", 1), ("a", np.nan), ("a", np.inf), ("a", 1j)])
def test_attribution_rejects_missing_features_and_invalid_importance(name, score):
    rows = pd.DataFrame({"id": [name], "score": [score]})
    with pytest.raises(ValueError, match="id|score"):
        pathway_attribution_consistency(rows, {}, "id", "score")
