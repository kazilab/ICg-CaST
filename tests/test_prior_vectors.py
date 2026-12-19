"""Seeded scalar and correlated prior draws."""

import numpy as np
import pytest
from scipy.special import logit

from icg_cast.coefficients import (
    prior_sigma_for_evidence,
    sample_coefficient,
    sample_coefficient_vector,
    sample_correlated_coefficients,
)

NAMES = ["bounded", "positive", "negative", "zero", "fixed.seed"]
CENTERS = [0.25, 2.0, -3.0, 0.0, 19.0]
LEVELS = ["E1", "E2", "E3", "E4", "E5"]


def test_independent_vector_matches_scalar_stream() -> None:
    rng = np.random.default_rng(42)
    expected = [
        sample_coefficient(name, center, level, rng=rng)
        for name, center, level in zip(NAMES, CENTERS, LEVELS, strict=True)
    ]
    np.testing.assert_array_equal(sample_coefficient_vector(NAMES, CENTERS, LEVELS, seed=42), expected)
    np.testing.assert_array_equal(
        sample_correlated_coefficients(NAMES, CENTERS, LEVELS, correlation=0, seed=42), expected
    )


@pytest.mark.parametrize("sampler", [sample_coefficient_vector, sample_correlated_coefficients])
def test_vector_lengths_and_scalar_case(sampler) -> None:
    with pytest.raises(ValueError, match="same length"):
        sampler(NAMES, CENTERS[:-1], LEVELS)
    with pytest.raises(ValueError, match="same length"):
        sampler(NAMES, CENTERS, LEVELS[:-1])
    assert sampler([], [], []).shape == (0,)
    single = sampler(["rate"], [0.4], ["E2"], seed=10)
    assert single.tolist() == [sample_coefficient("rate", 0.4, "E2", seed=10)]


@pytest.mark.parametrize("rho", [-0.5001, 1.01, np.inf, np.nan])
def test_rejects_invalid_common_correlation(rho) -> None:
    with pytest.raises(ValueError, match="correlation"):
        sample_correlated_coefficients(NAMES[:3], CENTERS[:3], LEVELS[:3], correlation=rho)


def test_correlated_stream_is_seedable_and_preserves_fixed_cards() -> None:
    rng = np.random.default_rng(42)
    first = sample_correlated_coefficients(NAMES, CENTERS, LEVELS, rng=rng)
    second = sample_correlated_coefficients(NAMES, CENTERS, LEVELS, rng=rng)
    np.testing.assert_array_equal(first, sample_correlated_coefficients(NAMES, CENTERS, LEVELS, seed=42))
    assert first[-1] == second[-1] == CENTERS[-1]
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("rho", [1.0, -1 / 3])
def test_singular_correlations_apply_before_scalar_transformations(rho) -> None:
    sample = sample_correlated_coefficients(NAMES[:4], CENTERS[:4], LEVELS[:4], rho, seed=11)
    shifts = np.array(
        [
            logit(sample[0]) - logit(CENTERS[0]),
            np.log(sample[1] / CENTERS[1]),
            np.log(sample[2] / CENTERS[2]),
            sample[3],
        ]
    )
    latent = shifts / [prior_sigma_for_evidence(level) for level in LEVELS[:4]]
    if rho == 1:
        np.testing.assert_allclose(latent, latent[0])
    else:
        assert latent.sum() == pytest.approx(0, abs=1e-12)
