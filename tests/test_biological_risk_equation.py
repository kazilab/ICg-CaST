"""Input shape, coefficient selection and isolation for the biology API."""

from importlib import import_module
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from icg_cast import biological_risk_equation as risk
from icg_cast.biology import biological_risk_equation, get_biology_version
from icg_cast.coefficients import active_registry, registry, sampled_registry, use_registry


def test_public_api_and_return_shapes():
    assert risk is biological_risk_equation
    assert get_biology_version() == "v0.2-registry-backed"
    frame = pd.DataFrame({"state_final_ROS": [0.8]}, index=[9])
    expected = risk(ros=0.8)
    assert isinstance(expected, float)
    assert risk(frame.iloc[0]) == risk(ROS=[0.8]) == expected
    np.testing.assert_array_equal(risk(frame), [expected])
    assert risk(frame.iloc[:0]).shape == (0,)
    assert risk(ROS=-0.1) == risk(ros=0.0) == risk()


def test_only_state_vectors_determine_subject_count():
    row = {"metadata": ["a", "b", "c"], "state_final_ROS": 0.3}
    assert risk(row) == risk(ros=0.3)
    actual = risk(row, ros=[0.1, 0.2], driver_count_proxy=[2], clone_fraction=0.4)
    expected = [risk(ros=x, driver_count=2, clone_fraction=0.4) for x in (0.1, 0.2)]
    np.testing.assert_array_equal(actual, expected)
    assert row["state_final_ROS"] == 0.3


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_are_rejected_before_clipping(value):
    with pytest.raises(ValueError, match="ros.*finite"):
        risk(ros=[0.2, value])


def test_invalid_shapes_cannot_produce_a_matrix_of_risks():
    with pytest.raises(ValueError, match="one-dimensional"):
        risk(ros=np.array([[0.1], [0.2]]))
    with pytest.raises(ValueError, match="duplicate columns"):
        risk(pd.DataFrame([[0.1, 0.2]], columns=["ROS", "ROS"]))
    with pytest.raises(ValueError, match="subjects"):
        risk(ros=[0.1, 0.2], dna_adducts=[1, 2, 3])


def test_invalid_or_ambiguous_inputs_report_the_problem():
    with pytest.raises(TypeError, match="dna_adduct"):
        risk(dna_adduct=1.0)
    with pytest.raises(TypeError, match="mapping"):
        risk([1.0, 2.0])
    with pytest.raises(ValueError, match="numeric"):
        risk(ROS="missing")
    with pytest.raises(ValueError, match="Multiple keywords"):
        risk(ros=0.1, ROS=0.2)
    with pytest.raises(ValueError, match="DataFrame"):
        risk(pd.DataFrame({"ROS": [0.1]}), ros=0.2)


def test_prior_draw_uses_active_coefficients_without_swapping_registries():
    selected = registry().replace_card("dynamics.latent_risk.intercept", default_value=-3.0)
    states = pd.DataFrame({"ROS": [0.1, 0.2, 0.4]})
    with use_registry(sampled_registry(selected, seed=7)):
        expected = risk(states)
    with use_registry(selected):
        point = risk(states)
        # The package also exports a function named registry, which shadows the module on Python 3.10.
        registry_module = import_module("icg_cast.coefficients.registry")
        with patch.object(registry_module, "clear_registry_derived_caches") as clear:
            actual = risk(states, use_priors=True, seed=7)
            clear.assert_not_called()
        assert active_registry() is selected
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(risk(states), point)
        assert not np.array_equal(actual, point)
