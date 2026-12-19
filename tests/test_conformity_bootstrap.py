"""Canonical conformity rule, bootstrap point/interval agreement, and call-site drift (plan B0)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from icg_cast.benchmark.conformity_bootstrap import (
    bootstrap_conformity,
    prior_conformity_from_table,
    responsive_conformity_from_table,
    responsive_passes_from_table,
)
from icg_cast.benchmark.tasks import task_intervention_conformity
from icg_cast.bottleneck import MechanismBottleneckClassifier
from icg_cast.conformity import (
    DEFAULT_RESPONSE_THRESHOLD,
    conformity_table,
    intervention_deltas,
    responsive_conformity,
    responsive_passes,
    score_conformity,
    tolerant_conformity,
)


class _NoOpBottleneckModel:
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba = np.full(len(X), 0.5, dtype=float)
        return np.column_stack([1.0 - proba, proba])

    def clear_interventions(self) -> None:
        pass

    def intervene(self, unit: str, scale: float) -> None:
        pass


class _LinearResponseModel:
    """Risk = base_i + sum_u slope_u * (scale_u - 1) * x_i; exact, known responses."""

    def __init__(self, slopes: dict[str, float]) -> None:
        self.slopes = slopes
        self.active: dict[str, float] = {}

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        x = X["x"].to_numpy(dtype=float)
        risk = 0.3 + 0.01 * x
        for unit, scale in self.active.items():
            risk = risk + self.slopes.get(unit, 0.0) * (scale - 1.0) * x
        return np.column_stack([1.0 - risk, risk])

    def clear_interventions(self) -> None:
        self.active = {}

    def intervene(self, unit: str, scale: float) -> None:
        self.active[unit] = float(scale)


PANEL = {
    "strong_down": {"a": 0.5},
    "weak_down": {"b": 0.5},
    "silent": {"c": 0.5},
    "wrong_way": {"d": 0.5},
    "unscored": {"a": 2.0},
}
SLOPES = {"a": 0.05, "b": 0.004, "c": 0.0, "d": -0.03}
PRIOR = {"strong_down": -1, "weak_down": -1, "silent": -1, "wrong_way": -1, "unscored": 0}
DGP = {**PRIOR, "wrong_way": +1}
X = pd.DataFrame({"x": np.linspace(0.5, 1.5, 40)})


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------


def test_zero_or_tiny_delta_never_passes() -> None:
    assert prior_conformity_from_table(np.array([0.0, 0.01]), np.array([1, 1]), threshold=0.005) == 0.5
    assert responsive_passes(np.array([0.0, 1e-4, -1e-4]), np.array([1, 1, -1])).tolist() == [False] * 3


def test_responsive_threshold_is_fixed_not_adaptive() -> None:
    """Replaces the former test that locked in max(threshold, 0.1 * SD).

    A 0.01 change passes at a 0.005 threshold whatever its sibling deltas are.
    """
    deltas = np.array([0.01, 0.02, 0.20])
    passes = responsive_passes_from_table(deltas, np.array([1, 1, 1]), threshold=0.005)
    assert passes.tolist() == [True, True, True]
    assert responsive_conformity_from_table(deltas, np.array([1, 1, 1]), threshold=0.005) == 1.0
    wide = np.array([0.01, 0.02, 2.0, -3.0])
    assert responsive_passes(wide, np.array([1, 1, 1, -1]), threshold=0.005)[0]


def test_threshold_boundary_and_validation() -> None:
    assert responsive_passes(np.array([0.005, 0.0049]), np.array([1, 1]), threshold=0.005).tolist() == [True, False]
    with pytest.raises(ValueError):
        responsive_passes(np.array([0.1]), np.array([1]), threshold=-0.001)
    with pytest.raises(ValueError):
        responsive_passes(np.array([0.1]), np.array([2]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_predictions_never_count_as_responses(bad):
    model = _LinearResponseModel({"a": bad})
    with pytest.raises(ValueError, match="finite"):
        score_conformity(model, X, {"change": {"a": 1.5}}, {"prior": {"change": 1}})
    assert not model.active
    with pytest.raises(ValueError, match="finite"):
        responsive_passes(np.array([bad]), np.array([1]))


def test_point_and_interval_reject_fractional_directions():
    model = _NoOpBottleneckModel()
    invalid = {"change": 1.5}
    edits = {"change": {"a": 1.5}}
    with pytest.raises(ValueError, match="expected directions"):
        score_conformity(model, X, edits, {"prior": invalid})
    with pytest.raises(ValueError, match="expected directions"):
        bootstrap_conformity(model, X, edits, invalid, invalid, n_bootstrap=0)


def test_unscored_interventions_are_excluded() -> None:
    assert np.isnan(responsive_conformity(np.array([0.1]), np.array([0])))
    assert responsive_conformity(np.array([0.1, -0.1]), np.array([0, -1])) == 1.0


def test_tolerant_rule_is_separate_and_rewards_noop() -> None:
    zeros = np.zeros(3)
    expected = np.array([-1, -1, 1])
    assert tolerant_conformity(zeros, expected) == 1.0
    assert responsive_conformity(zeros, expected) == 0.0


# --------------------------------------------------------------------------
# Bootstrap: the reported point is the interval's own full-sample estimate
# --------------------------------------------------------------------------


def test_bootstrap_conformity_does_not_reward_noop_model() -> None:
    result = bootstrap_conformity(
        _NoOpBottleneckModel(),
        pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}),
        interventions={"raise": {"unit": 1.5}},
        expected_directions_prior={"raise": 1},
        expected_directions_dgp={"raise": 1},
        n_bootstrap=3,
        random_state=0,
        responsive_threshold=0.005,
    )
    assert result == {"prior_conformity": (0.0, 0.0, 0.0), "dgp_conformity": (0.0, 0.0, 0.0)}


def test_bootstrap_point_equals_reported_full_sample_score() -> None:
    model = _LinearResponseModel(SLOPES)
    scores, table = score_conformity(model, X, PANEL, {"prior": PRIOR, "dgp": DGP})
    boot = bootstrap_conformity(model, X, PANEL, PRIOR, DGP, n_bootstrap=200, random_state=1)
    assert boot["prior_conformity"][0] == scores["prior"]
    assert boot["dgp_conformity"][0] == scores["dgp"]
    for point, lo, hi in boot.values():
        assert lo <= point <= hi
    # Known responses: strong_down passes; weak_down (|Δ|≈0.002) and silent fail;
    # wrong_way rises, failing the prior and passing the flipped DGP direction.
    assert scores == {"prior": 1 / 4, "dgp": 2 / 4}
    assert not bool(table.loc[table["intervention"] == "unscored", "scored_prior"].item())


def test_bootstrap_accepts_precomputed_deltas() -> None:
    model = _LinearResponseModel(SLOPES)
    _, deltas = intervention_deltas(model, X, PANEL)
    a = bootstrap_conformity(model, X, PANEL, PRIOR, DGP, n_bootstrap=50, random_state=3)
    b = bootstrap_conformity(_NoOpBottleneckModel(), X, PANEL, PRIOR, DGP, n_bootstrap=50, random_state=3, deltas=deltas)
    assert a == b
    with pytest.raises(ValueError):
        bootstrap_conformity(model, X, PANEL, PRIOR, DGP, deltas=deltas[:, :2])


# --------------------------------------------------------------------------
# Call sites cannot drift apart
# --------------------------------------------------------------------------


def test_all_call_sites_agree() -> None:
    model = _LinearResponseModel(SLOPES)
    canonical, _ = score_conformity(model, X, PANEL, {"prior": PRIOR, "dgp": DGP})

    for key, directions in (("prior", PRIOR), ("dgp", DGP)):
        method_score, method_table = MechanismBottleneckClassifier.score_intervention_conformity(
            model, X, interventions=PANEL, expected_directions=directions
        )
        task = task_intervention_conformity(model, X, PANEL, directions)
        assert method_score == canonical[key]
        assert task["conformity_score"] == canonical[key]
        assert task["response_threshold"] == DEFAULT_RESPONSE_THRESHOLD
        assert not bool(method_table.loc[method_table["intervention"] == "unscored", "passed_directionality"].item())

    boot = bootstrap_conformity(model, X, PANEL, PRIOR, DGP, n_bootstrap=0)
    assert boot["prior_conformity"][0] == canonical["prior"]
    assert boot["dgp_conformity"][0] == canonical["dgp"]


def test_conformity_table_columns() -> None:
    model = _LinearResponseModel(SLOPES)
    base, deltas = intervention_deltas(model, X, PANEL)
    table = conformity_table(list(PANEL), deltas, base, {"prior": PRIOR})
    assert list(table.columns) == [
        "intervention", "mean_risk_before", "mean_risk_after", "mean_risk_change",
        "expected_direction_prior", "scored_prior", "passes_prior",
    ]
    assert np.allclose(table["mean_risk_change"], deltas.mean(axis=0))
