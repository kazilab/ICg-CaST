"""A prior audit must change exactly one sign at a time."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor

from icg_cast.audit import prior_sensitivity
from icg_cast.bottleneck import MechanismBottleneckClassifier, _StandardisedSignConstrained
from icg_cast.coefficients import registry, use_registry


@pytest.mark.parametrize(
    ("variant", "seed"),
    [("sign_constrained", 13), ("sign_constrained_augmented", 13), ("sign_constrained_augmented", None)],
)
def test_relaxed_fits_reuse_training_rows_and_leave_fitted_model_intact(monkeypatch, variant, seed):
    rng = np.random.default_rng(42)
    dna, immune = units = ("state_final_DNA_adducts", "state_final_immune_clearance")
    X = pd.DataFrame({"tx_a": rng.random(60), "tx_b": rng.random(60)})
    X[dna], X[immune] = X["tx_a"] ** 2, X["tx_b"] ** 2
    y = (X["tx_a"] < X["tx_b"]).astype(int)
    train, test = X.iloc[:40], X.iloc[40:]
    interventions = {"reduce": {dna: 0.3}, "boost": {immune: 1.8}}
    directions = {"reduce": -1, "boost": -1}
    model = MechanismBottleneckClassifier(
        bottleneck_units=units,
        stage1_estimator=DecisionTreeRegressor(max_depth=2, random_state=5),
        stage2_kind=variant,
        augment_interventions=interventions,
        augment_cumulative_risk_fn=lambda rows: (1 + rows[dna] - rows[immune]).to_numpy(),
        augment_hazard_scale=0.4,
        augment_samples_per_intervention=3,
        random_state=seed,
    )
    fits = []
    original_fit = _StandardisedSignConstrained.fit

    def record_fit(estimator, states, labels, **kwargs):
        fits.append((estimator, states.copy(), labels.copy(), kwargs))
        return original_fit(estimator, states, labels, **kwargs)

    monkeypatch.setattr(_StandardisedSignConstrained, "fit", record_fit)
    model.fit(train, y.iloc[:40])
    original = model.stage2_
    unedited_auc = roc_auc_score(y.iloc[40:], model.predict_proba(test)[:, 1])
    model.intervene(dna, scale=0.1, shift=0.25)
    edited = model.predict_proba(test)
    changed = registry().replace_card("dynamics.latent_risk.dna_coupling", effect_direction=-1)
    with (
        use_registry(changed),
        patch.object(model, "_prepare_stage2", wraps=model._prepare_stage2) as prepare,
    ):
        report = prior_sensitivity(model, train, y.iloc[:40], test, y.iloc[40:], interventions, directions)

    prepare.assert_called_once()
    assert model.stage2_ is original
    np.testing.assert_array_equal(model.predict_proba(test), edited)
    assert report.bottleneck_unit.tolist() == list(units)
    assert report.prior_sign.tolist() == original.signs == [1, -1]
    assert (report.baseline_auroc == unedited_auc).all()

    assert len(fits) == 3
    _, states, labels, kwargs = fits[0]
    predictions = model.stage1_.predict(train[list(model.feature_columns_)].to_numpy())
    np.testing.assert_array_equal(states.iloc[:40], predictions)
    np.testing.assert_array_equal(labels[:40], y.iloc[:40])
    if variant == "sign_constrained_augmented":
        assert len(states) == 7 * len(train)
        np.testing.assert_array_equal(kwargs["sample_weight"][:40], np.ones(40))
        np.testing.assert_array_equal(kwargs["sample_weight"][40:], np.full(240, 1 / 6))
    else:
        assert len(states) == len(train)
        assert kwargs == {}
    for (estimator, rows, targets, options), signs in zip(fits[1:], ([0, -1], [1, 0]), strict=True):
        assert estimator.get_params() == {**original.get_params(), "signs": signs}
        pd.testing.assert_frame_equal(rows, states, check_exact=True)
        np.testing.assert_array_equal(targets, labels)
        assert options.keys() == kwargs.keys()
        for key in kwargs:
            np.testing.assert_array_equal(options[key], kwargs[key])


def test_unconstrained_override_cannot_be_audited_as_sign_constrained():
    X = pd.DataFrame({"tx_a": [0.0, 0.2, 0.8, 1.0], "state_final_ROS": [0.0, 0.1, 0.9, 1.0]})
    y = np.array([0, 0, 1, 1])
    model = MechanismBottleneckClassifier(
        bottleneck_units=("state_final_ROS",),
        stage1_estimator=DecisionTreeRegressor(),
        stage2_kind="sign_constrained",
        stage2_estimator=LogisticRegression(),
    ).fit(X, y)
    with pytest.raises(ValueError, match="signs or coef_signs"):
        prior_sensitivity(model, X, y, X, y, {}, {})
