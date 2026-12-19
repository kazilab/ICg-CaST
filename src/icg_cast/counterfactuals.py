"""Feature-space counterfactual stress tests for baseline models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .interventions import COUNTERFACTUAL_FEATURE_INTERVENTIONS


def counterfactual_tests(model, test_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Summarize changes in predicted probability after each feature perturbation.

    Signed changes are the perturbed prediction minus the original prediction.
    Magnitudes take the absolute value for each subject before aggregation.
    The historical mean_absolute_risk_change and median_absolute_risk_change
    columns are retained as aliases for the signed changes.

    Direction is based on the sign of the mean change. A zero mean receives
    no coherence credit, even when individual changes cancel out. The legacy
    failed_directionality_test flag identifies reversals only.
    """
    base_x = test_df[cols].copy()
    base_pred = model.predict_proba(base_x)[:, 1]
    tests = []

    for name, spec in COUNTERFACTUAL_FEATURE_INTERVENTIONS.items():
        x_cf = base_x.copy()
        for col, factor in spec.column_scales.items():
            if col in x_cf.columns:
                x_cf[col] = x_cf[col] * float(factor)
        cf_pred = model.predict_proba(x_cf)[:, 1]
        delta = cf_pred - base_pred
        expected = int(spec.expected_direction)
        mean_change = float(np.mean(delta))
        median_change = float(np.median(delta))
        magnitude = np.abs(delta)
        observed = int(np.sign(mean_change))
        if expected == 0:
            status = "unscored"
        elif observed == 0:
            status = "no_change"
        elif observed == expected:
            status = "matched"
        else:
            status = "reversed"
        tests.append(
            {
                "intervention": name,
                "mean_predicted_risk_before": float(np.mean(base_pred)),
                "mean_predicted_risk_after": float(np.mean(cf_pred)),
                "mean_absolute_risk_change": mean_change,
                "median_absolute_risk_change": median_change,
                "intervention_severity_weight": float(spec.resolved_severity_weight()),
                "expected_direction": expected,
                "observed_direction": observed,
                "failed_directionality_test": status == "reversed",
                "direction_status": status,
                "mean_signed_risk_change": mean_change,
                "median_signed_risk_change": median_change,
                "mean_risk_change_magnitude": float(np.mean(magnitude)),
                "median_risk_change_magnitude": float(np.median(magnitude)),
            }
        )
    return pd.DataFrame(tests).sort_values("mean_signed_risk_change")
