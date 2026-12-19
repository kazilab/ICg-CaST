"""Verify point-to-prior selection, draw bounds and the study sampler interface."""

import numpy as np
import pytest

from icg_cast.coefficients import CoefficientCard, get_prior_params, sample_card_prior
from icg_cast.coefficients.priors import _auto_distribution, _lognormal_sample


@pytest.mark.parametrize(
    ("center", "expected"),
    [(-2, "signed_lognormal"), (0, "normal"), (0.25, "logit_normal"), (1, "lognormal")],
)
def test_prior_description_matches_automatic_sampling(center, expected):
    card = CoefficientCard("example", center, evidence_level="E3")
    assert get_prior_params("E3", center) == {"distribution": expected, "sigma": 0.18}
    assert _auto_distribution(card, np.array([center])) == expected


def test_study_generator_and_callable_use_the_same_lognormal_draw():
    centers = np.array([0.25])
    expected = centers * np.exp(np.random.default_rng(42).normal(0.0, 0.3, size=1))
    for source in (np.random.default_rng(42), np.random.default_rng(42).normal):
        np.testing.assert_array_equal(_lognormal_sample(centers, source, sigma=0.3, params={}), expected)


@pytest.mark.parametrize(
    ("distribution", "value", "bounds", "expected"),
    [
        ("normal", 0.0, {"low": 1.0, "sd": 0.0}, 1.0),
        ("lognormal", 3.0, {"high": 2.0, "sigma": 0.0}, 2.0),
        ("signed_lognormal", -3.0, {"low": -2.0, "high": -1.0, "sigma": 0.0}, -2.0),
    ],
)
def test_bounds_apply_on_original_coefficient_scale(distribution, value, bounds, expected):
    card = CoefficientCard("example", value, prior_distribution=distribution, prior_params=bounds)
    assert sample_card_prior(card, np.random.default_rng(4)) == expected


def test_signed_vector_uses_matching_absolute_sd_for_zero_centers():
    values = (-2.0, 0.0, 3.0)
    params = {"sd": [0.1, 0.2, 0.3]}
    card = CoefficientCard("vector", values, prior_distribution="signed_lognormal", prior_params=params)
    rng = np.random.default_rng(123)
    expected = np.sign(values) * rng.normal(np.abs(values), params["sd"])
    expected[1] = rng.normal(0.0, 0.2)
    np.testing.assert_array_equal(sample_card_prior(card, np.random.default_rng(123)), expected)
    assert list(card.prior_params["sd"]) == params["sd"]


@pytest.mark.parametrize(
    ("distribution", "params", "message"),
    [
        ("normal", {"sd": [1.0, 2.0]}, "sd"),
        ("normal", {"sd": -1}, "sd"),
        ("normal", {"scale": -1}, "scale"),
        ("normal", {"low": 2, "high": 1}, "low"),
        ("lognormal", {"sigma": "NaN"}, "sigma"),
        ("lognormal", {"sigma": -1}, "sigma"),
        ("lognormal", {"sigma": 10000}, "finite"),
        ("logit_normal", {"high": "inf"}, "high"),
        ("logit_normal", {"eps": 0}, "eps"),
        ("logit_normal", {"eps": 0.5}, "eps"),
        ("dirichlet", {"concentration": 0}, "concentration"),
        ("dirichlet", {"concentration": -1}, "concentration"),
    ],
)
def test_invalid_prior_parameters_and_nonfinite_draws_fail(distribution, params, message):
    value = [0.25, 0.75] if distribution == "dirichlet" else 0.25
    with pytest.raises(ValueError, match=message):
        card = CoefficientCard("example", value, prior_distribution=distribution, prior_params=params)
        sample_card_prior(card, np.random.default_rng(42))
