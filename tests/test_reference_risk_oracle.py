from __future__ import annotations

import json
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from icg_cast.benchmark.oracle_audit import compute_oracle_biology_disagreement, print_audit_summary
from icg_cast.biology.biological_risk_equation import biological_risk_equation
from icg_cast.coefficients import sampled_registry, use_registry
from icg_cast.oracle import get_oracle_version, reference_risk_oracle


def test_frozen_v1_oracle_is_independent_of_active_coefficients() -> None:
    row = {
        "dna_adducts": 0.1,
        "ros": 0.2,
        "inflammation": 0.3,
        "epigenetic_age": 0.4,
        "proliferation": 0.5,
        "driver_count": 0.6,
        "clone_fraction": 0.7,
        "immune_clearance": 0.8,
    }
    frame = (
        pd.DataFrame([dict.fromkeys(row, 0.0), row], index=[8, 2])
        .rename(columns={"dna_adducts": "DNA_adducts", "ros": "ROS", "driver_count": "driver_count_proxy"})
        .add_prefix("state_final_")
    )
    expected = [0.0005527786369235996, 0.06316548009402713]
    assert get_oracle_version() == "v1.0"
    assert reference_risk_oracle(row) == pytest.approx(expected[1], rel=1e-13, abs=0)
    with use_registry(sampled_registry(seed=17)):
        assert reference_risk_oracle(**row) == pytest.approx(expected[1], rel=1e-13, abs=0)
        np.testing.assert_allclose(reference_risk_oracle(frame), expected, rtol=1e-13)
        assert reference_risk_oracle(frame.iloc[:1]).shape == (1,)


def test_reference_risk_oracle_rejects_missing_state_alias_by_default() -> None:
    with pytest.raises(KeyError, match="dna_adducts"):
        reference_risk_oracle(dna_adduct=1.0)


def test_biological_risk_equation_allows_partial_state_inputs() -> None:
    risk = biological_risk_equation(dna_adducts=1.0)

    assert isinstance(risk, float)
    assert 0.0 <= risk <= 1.0


@pytest.fixture
def states():
    return pd.DataFrame(
        {
            "dna_adducts": [0.2, 1.0, 0.8],
            "ros": 0.4,
            "inflammation": 0.3,
            "epigenetic_age": 0.5,
            "proliferation": 0.2,
            "clone_fraction": 0.4,
            "driver_count": 1,
            "immune_clearance": 0.1,
        },
        index=[4, 8, 2],
    )


def test_oracle_audit_uses_aliases_and_one_prior_draw_per_cohort(tmp_path, states):
    biology_module = import_module("icg_cast.biology.biological_risk_equation")
    with patch.object(biology_module, "sampled_registry", wraps=sampled_registry) as draw:
        metrics = compute_oracle_biology_disagreement(states, True, 17, tmp_path)
    draw.assert_called_once_with(seed=17)
    details = pd.read_csv(tmp_path / "oracle_biology_disagreement.csv")
    np.testing.assert_allclose(details.oracle_risk, reference_risk_oracle(states))
    np.testing.assert_allclose(
        details.biology_risk, biological_risk_equation(states, use_priors=True, seed=17)
    )
    assert metrics["mean_absolute_disagreement"] == pytest.approx(details.disagreement.mean())
    assert metrics["correlation"] == pytest.approx(details.oracle_risk.corr(details.biology_risk))


@pytest.mark.parametrize("size", [1, 3])
def test_oracle_audit_constant_risks_write_valid_json(tmp_path, states, size, capsys):
    metrics = compute_oracle_biology_disagreement(states.iloc[[0] * size], output_dir=tmp_path)
    summary = (tmp_path / "oracle_biology_summary.json").read_text(encoding="utf-8")
    assert json.loads(summary) == metrics
    assert metrics["correlation"] is None
    print_audit_summary(metrics)
    output = capsys.readouterr().out
    assert "undefined" in output and "outputs/audit" not in output


def test_oracle_audit_fails_before_writing_incomplete_comparisons(tmp_path, states):
    with pytest.raises(KeyError, match="ros"):
        compute_oracle_biology_disagreement(states.drop(columns="ros"), output_dir=tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        compute_oracle_biology_disagreement(states.iloc[:0], output_dir=tmp_path)
    with pytest.raises(ValueError, match="finite"):
        compute_oracle_biology_disagreement(states.assign(ros=np.nan), output_dir=tmp_path)
    assert not list(tmp_path.iterdir())
