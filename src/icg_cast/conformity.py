"""Canonical intervention-conformity scoring (completion plan B0).

Every reported conformity number in the package, the CLI, the Streamlit app,
the benchmark tasks, the bootstrap intervals, and the sweep script is computed
here. There is one rule.

Definitions
-----------
For an intervention ``k`` applied to a fitted bottleneck model on test
subjects ``i = 1..n``:

``delta_ik``
    predicted risk after the intervention minus predicted risk before it,
    for subject ``i`` (a *model response*; not a ground-truth causal effect).
``mean_risk_change_k``
    the mean of ``delta_ik`` over the test subjects.
``expected_direction_k``
    ``-1``, ``0``, or ``+1`` from a named direction set (structural prior,
    cohort equation signs, ...). ``0`` means no expectation: the intervention
    is *not scored* and is excluded from the denominator.

**Responsive pass** (the only rule used for reported conformity): a scored
intervention passes iff ``sign(mean_risk_change_k) == expected_direction_k``
and ``|mean_risk_change_k| >= threshold``. The threshold is a single fixed,
non-negative number on the model's predicted-probability scale, shared by
every model and every direction set, and by point estimates and intervals.
A zero or near-zero response therefore never passes.

**Conformity** is the fraction of scored interventions that pass; it is NaN
when nothing is scored.

Thresholds are comparable across models only when the models share one
probability scale; that scale is fixed by the analysis protocol, not here.

The **tolerant rule** (a scored intervention also passes when
``|mean_risk_change_k| <= tolerance``) credits a model that does not respond at
all. It exists only to demonstrate that loophole, is never used for reported
conformity, and is available solely through the explicitly named
:func:`tolerant_passes` / :func:`tolerant_conformity`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import pandas as pd

CONFORMITY_RULE_ID: str = "fixed-responsive-v1"
"""Identifier of the reported-conformity rule, recorded with results."""

DEFAULT_RESPONSE_THRESHOLD: float = 0.005
"""Default fixed response threshold (absolute predicted-probability change)."""

TOLERANT_RULE_TOLERANCE: float = 1e-3
"""Tolerance of the loophole-illustration rule; not used for reported scores."""


class InterventionModel(Protocol):
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...
    def clear_interventions(self) -> None: ...
    def intervene(self, unit: str, scale: float) -> None: ...


def _validate_threshold(threshold: float) -> float:
    value = float(threshold)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("threshold must be finite and non-negative")
    return value


def _aligned(mean_risk_change: np.ndarray, expected_direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(mean_risk_change, dtype=float)
    e = np.asarray(expected_direction)
    if d.shape != e.shape:
        raise ValueError("mean_risk_change and expected_direction must have matching shape")
    if not np.isfinite(d).all():
        raise ValueError("mean risk changes must be finite")
    if not np.isin(e, (-1, 0, 1)).all():
        raise ValueError("expected directions must be -1, 0, or +1")
    return d, e


def scored_mask(expected_direction: np.ndarray) -> np.ndarray:
    """True where an intervention has a non-zero expected direction."""
    return np.asarray(expected_direction, dtype=int) != 0


def responsive_passes(
    mean_risk_change: np.ndarray,
    expected_direction: np.ndarray,
    *,
    threshold: float = DEFAULT_RESPONSE_THRESHOLD,
) -> np.ndarray:
    """Per-intervention pass flags under the fixed responsive rule.

    Unscored interventions (expected direction 0) are False; use
    :func:`scored_mask` to tell them apart from failures.
    """
    tau = _validate_threshold(threshold)
    d, e = _aligned(mean_risk_change, expected_direction)
    return (e != 0) & (np.sign(d) == e) & (np.abs(d) >= tau)


def responsive_conformity(
    mean_risk_change: np.ndarray,
    expected_direction: np.ndarray,
    *,
    threshold: float = DEFAULT_RESPONSE_THRESHOLD,
) -> float:
    """Fraction of scored interventions passing the fixed responsive rule."""
    passes = responsive_passes(mean_risk_change, expected_direction, threshold=threshold)
    scored = scored_mask(expected_direction)
    return float(passes[scored].mean()) if scored.any() else float("nan")


def tolerant_passes(
    mean_risk_change: np.ndarray,
    expected_direction: np.ndarray,
    *,
    tolerance: float = TOLERANT_RULE_TOLERANCE,
) -> np.ndarray:
    """Loophole illustration only: a near-zero response also passes."""
    tol = _validate_threshold(tolerance)
    d, e = _aligned(mean_risk_change, expected_direction)
    return (e != 0) & ((np.sign(d) == e) | (np.abs(d) <= tol))


def tolerant_conformity(
    mean_risk_change: np.ndarray,
    expected_direction: np.ndarray,
    *,
    tolerance: float = TOLERANT_RULE_TOLERANCE,
) -> float:
    """Loophole illustration only; never report as a performance metric."""
    passes = tolerant_passes(mean_risk_change, expected_direction, tolerance=tolerance)
    scored = scored_mask(expected_direction)
    return float(passes[scored].mean()) if scored.any() else float("nan")


def intervention_deltas(
    model: InterventionModel,
    X: pd.DataFrame,
    interventions: Mapping[str, Mapping[str, float | int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-subject model responses.

    Returns ``(base, deltas)`` where ``base`` has shape ``(n,)`` (predicted risk
    without intervention) and ``deltas`` has shape ``(n, k)`` in the iteration
    order of ``interventions``. Interventions are cleared before and after.
    """
    if not len(X):
        raise ValueError("Conformity requires at least one test subject")

    def risks() -> np.ndarray:
        proba = np.asarray(model.predict_proba(X), dtype=float)
        if proba.shape != (len(X), 2):
            raise ValueError("predict_proba must return two probabilities per test subject")
        risk = proba[:, 1]
        if not np.isfinite(risk).all() or np.any((risk < 0) | (risk > 1)):
            raise ValueError("Predicted risks must be finite probabilities in [0, 1]")
        return risk

    model.clear_interventions()
    base = risks().copy()
    columns: list[np.ndarray] = []
    try:
        for spec in interventions.values():
            model.clear_interventions()
            for unit, scale in spec.items():
                model.intervene(unit=unit, scale=float(scale))
            columns.append(risks() - base)
    finally:
        model.clear_interventions()
    deltas = np.column_stack(columns) if columns else np.empty((len(base), 0))
    return base, deltas


def conformity_table(
    names: Sequence[str],
    deltas: np.ndarray,
    base: np.ndarray,
    direction_sets: Mapping[str, Mapping[str, int]],
    *,
    threshold: float = DEFAULT_RESPONSE_THRESHOLD,
) -> pd.DataFrame:
    """Per-intervention table for one or more named direction sets.

    Columns: ``intervention``, ``mean_risk_before``, ``mean_risk_after``,
    ``mean_risk_change``, then for each direction set ``s``:
    ``expected_direction_<s>``, ``scored_<s>``, ``passes_<s>``.
    A direction missing from a set counts as 0 (unscored).
    """
    names = list(names)
    deltas = np.asarray(deltas, dtype=float)
    base = np.asarray(base, dtype=float)
    if deltas.ndim != 2 or deltas.shape[1] != len(names):
        raise ValueError("deltas must have one column per intervention name")
    if not len(deltas) or base.shape != (len(deltas),):
        raise ValueError("base and deltas must cover the same non-empty set of subjects")
    if not np.isfinite(base).all() or not np.isfinite(deltas).all():
        raise ValueError("base and deltas must contain only finite values")
    mean_change = deltas.mean(axis=0)
    before = float(np.mean(base))
    table = pd.DataFrame(
        {
            "intervention": names,
            "mean_risk_before": before,
            "mean_risk_after": before + mean_change,
            "mean_risk_change": mean_change,
        }
    )
    for set_name, directions in direction_sets.items():
        expected = np.asarray([directions.get(n, 0) for n in names])
        passes = responsive_passes(mean_change, expected, threshold=threshold)
        table[f"expected_direction_{set_name}"] = expected.astype(int)
        table[f"scored_{set_name}"] = scored_mask(expected)
        table[f"passes_{set_name}"] = passes
    return table


def conformity_scores(
    table: pd.DataFrame, direction_sets: Sequence[str]
) -> dict[str, float]:
    """``{set_name: conformity}`` from a :func:`conformity_table`."""
    out: dict[str, float] = {}
    for s in direction_sets:
        scored = table[f"scored_{s}"].to_numpy(dtype=bool)
        passes = table[f"passes_{s}"].to_numpy(dtype=bool)
        out[s] = float(passes[scored].mean()) if scored.any() else float("nan")
    return out


def score_conformity(
    model: InterventionModel,
    X: pd.DataFrame,
    interventions: Mapping[str, Mapping[str, float | int]],
    direction_sets: Mapping[str, Mapping[str, int]],
    *,
    threshold: float = DEFAULT_RESPONSE_THRESHOLD,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Score a model against several direction sets with the fixed rule."""
    base, deltas = intervention_deltas(model, X, interventions)
    table = conformity_table(list(interventions), deltas, base, direction_sets, threshold=threshold)
    return conformity_scores(table, list(direction_sets)), table
