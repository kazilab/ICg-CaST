"""Prior sensitivity audit for MB-CNet stage-2 sign constraints.

For each bottleneck unit, refits stage 2 with that coordinate *unconstrained*
(sign ``0``) while keeping the remaining signs at the structural prior. Reports
the change in responsive DGP conformity (and optionally AUROC on test) relative
to the fully constrained model.

This answers: "which elicited signs are *binding* for the counterfactual audit
on this cohort?"
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from icg_cast.bottleneck import MechanismBottleneckClassifier
from icg_cast.conformity import intervention_deltas, responsive_conformity


def prior_sensitivity(
    mb: MechanismBottleneckClassifier,
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_test: pd.DataFrame,
    y_test: np.ndarray | pd.Series,
    interventions: Mapping[str, Mapping[str, float | int]],
    expected_directions_dgp: Mapping[str, int],
    *,
    responsive_threshold: float = 0.005,
) -> pd.DataFrame:
    """Per-bottleneck-unit relaxation audit.

    Parameters
    ----------
    mb:
        A *fitted* :class:`MechanismBottleneckClassifier` with
        ``stage2_kind`` in ``{'sign_constrained', 'sign_constrained_augmented'}``.
        Calibrated logistic (``v0_1``) and overrides without a sign parameter
        raise ``ValueError``.
    X_train, y_train:
        Same training rows used to fit ``mb`` (needed to refit stage 2).
    X_test, y_test:
        Held-out evaluation.
    interventions, expected_directions_dgp:
        Same protocol as the benchmark sweep.

    Returns
    -------
    DataFrame with columns
        ``bottleneck_unit``, ``prior_sign``, ``baseline_responsive_dgp``, ``relaxed_responsive_dgp``,
        ``delta_responsive_dgp``, ``baseline_auroc``, ``relaxed_auroc``, ``delta_auroc``.
    """
    if mb.stage2_kind not in ("sign_constrained", "sign_constrained_augmented"):
        raise ValueError(
            "prior_sensitivity requires sign_constrained or sign_constrained_augmented; "
            f"got {mb.stage2_kind!r}"
        )

    # Use the signs actually fitted, even if the active coefficient registry changed.
    params = mb.stage2_.get_params(deep=False)
    sign_param = "signs" if "signs" in params else "coef_signs"
    if sign_param not in params:
        raise ValueError("prior_sensitivity requires a stage-2 estimator with a signs or coef_signs parameter")
    signs_full = list(params[sign_param])
    training = mb._prepare_stage2(X_train, y_train)
    y_te = np.asarray(y_test, dtype=int).ravel()
    expected = np.asarray([expected_directions_dgp[name] for name in interventions])

    view = mb._without_interventions()

    def score() -> tuple[float, float]:
        proba, deltas = intervention_deltas(view, X_test, interventions)
        responsive = responsive_conformity(deltas.mean(axis=0), expected, threshold=responsive_threshold)
        return responsive, float(roc_auc_score(y_te, proba))

    base_resp, base_auc = score()
    rows: list[dict[str, float | str]] = []

    for j, unit in enumerate(mb.bottleneck_units_):
        relaxed = list(signs_full)
        relaxed[j] = 0
        view.stage2_ = clone(mb.stage2_).set_params(**{sign_param: relaxed})
        training.fit(view.stage2_)
        r_resp, r_auc = score()
        rows.append({
            "bottleneck_unit": unit,
            "prior_sign": int(signs_full[j]),
            "baseline_responsive_dgp": base_resp,
            "relaxed_responsive_dgp": r_resp,
            "delta_responsive_dgp": float(r_resp - base_resp),
            "baseline_auroc": base_auc,
            "relaxed_auroc": r_auc,
            "delta_auroc": float(r_auc - base_auc),
        })

    return pd.DataFrame(rows)
