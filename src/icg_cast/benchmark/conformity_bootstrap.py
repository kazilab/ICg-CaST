"""Bootstrap intervals for intervention-conformity scores.

Resamples *test subjects* with replacement within one fitted run and
recomputes conformity with the canonical fixed rule in
:mod:`icg_cast.conformity`. The interval describes test-subject uncertainty
conditional on that fit; it is not uncertainty across regenerated cohorts or
retrained models.

The reported point is the full-sample estimate returned by
:func:`bootstrap_conformity` itself, computed with the same rule and threshold
as every bootstrap replicate.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..conformity import (
    DEFAULT_RESPONSE_THRESHOLD,
    InterventionModel,
    intervention_deltas,
    responsive_conformity,
    responsive_passes,
)

# Backwards-compatible names. All are the canonical fixed-threshold rule; the
# former adaptive ``max(threshold, 0.1 * SD)`` threshold has been removed.
responsive_passes_from_table = responsive_passes
responsive_conformity_from_table = responsive_conformity
prior_conformity_from_table = responsive_conformity
dgp_conformity_from_table = responsive_conformity


def bootstrap_conformity(
    mb: InterventionModel,
    X_test: pd.DataFrame,
    interventions: Mapping[str, Mapping[str, float | int]],
    expected_directions_prior: Mapping[str, int],
    expected_directions_dgp: Mapping[str, int],
    *,
    n_bootstrap: int = 300,
    random_state: int | None = 7,
    responsive_threshold: float = DEFAULT_RESPONSE_THRESHOLD,
    deltas: np.ndarray | None = None,
) -> dict[str, tuple[float, float, float]]:
    """``{"prior_conformity", "dgp_conformity"} -> (point, pct_2.5, pct_97.5)``.

    ``point`` is the full-test-set estimate; report it together with the
    interval. Pass precomputed per-subject ``deltas`` (shape ``(n, k)``, in the
    order of ``interventions``) to avoid recomputing model responses. A count
    of zero returns the point estimate in all three positions. A direction
    set with no scored interventions returns three NaNs.
    """
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 0:
        raise ValueError("n_bootstrap must be a non-negative integer")
    if not len(X_test):
        raise ValueError("bootstrap conformity requires at least one test subject")
    order = list(interventions)
    if deltas is None:
        _, deltas = intervention_deltas(mb, X_test, interventions)
    deltas = np.asarray(deltas, dtype=float)
    if deltas.shape != (len(X_test), len(order)):
        raise ValueError("deltas must have shape (n_test, n_interventions)")
    if not np.isfinite(deltas).all():
        raise ValueError("deltas must contain only finite values")
    directions = {
        "prior_conformity": np.asarray([expected_directions_prior.get(k, 0) for k in order]),
        "dgp_conformity": np.asarray([expected_directions_dgp.get(k, 0) for k in order]),
    }

    def scores(mean_change: np.ndarray) -> dict[str, float]:
        return {
            key: responsive_conformity(mean_change, e, threshold=responsive_threshold)
            for key, e in directions.items()
        }

    point = scores(deltas.mean(axis=0))
    if n_bootstrap == 0:
        return {key: (value, value, value) for key, value in point.items()}

    rng = np.random.default_rng(random_state)
    n = len(deltas)
    draws: dict[str, list[float]] = {key: [] for key in directions}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        for key, value in scores(deltas[idx].mean(axis=0)).items():
            draws[key].append(value)

    out: dict[str, tuple[float, float, float]] = {}
    for key, values in draws.items():
        # With a fixed set of directions, either every draw is scored or none is.
        lo, hi = np.percentile(values, [2.5, 97.5])
        out[key] = (point[key], float(lo), float(hi))
    return out
