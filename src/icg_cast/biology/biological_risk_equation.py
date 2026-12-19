"""Evaluate final-state risk using the active or sampled coefficient registry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from ..coefficients import registry, sampled_registry
from ..oracle.reference_risk_oracle import _ALIASES

BIOLOGY_VERSION = "v0.2-registry-backed"

# Share the oracle's state names while allowing partial inputs here.
_STATE_KEYS = {name: key for key, names in _ALIASES.items() for name in names}
_States = pd.DataFrame | pd.Series | Mapping[str, Any]


def _state_values(states: _States | None, kwargs: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Resolve aliases and check shapes before NumPy can broadcast across subjects."""
    if states is not None and not isinstance(states, (pd.DataFrame, pd.Series, Mapping)):
        raise TypeError("Pass states as a DataFrame, Series or mapping.")
    if isinstance(states, pd.DataFrame) and kwargs:
        raise ValueError("Put all state values in the DataFrame when scoring a table.")
    source = {} if states is None else states
    n = len(states) if isinstance(states, pd.DataFrame) else None
    zero = np.zeros(n) if n is not None else 0.0
    overrides = {}
    for name, value in kwargs.items():
        key = _STATE_KEYS.get(name)
        if key is None:
            raise TypeError(f"Unknown state keyword {name!r}. Pass a mapping for records with extra fields.")
        if key in overrides:
            raise ValueError(f"Multiple keywords supplied for {key!r}.")
        overrides[key] = value

    values = {}
    for key, names in _ALIASES.items():
        raw = overrides[key] if key in overrides else next((source[k] for k in names if k in source), zero)
        try:
            x = np.atleast_1d(np.asarray(raw, dtype=float))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key!r} must contain numeric values.") from exc
        if x.ndim > 1:
            raise ValueError(f"{key!r} must be one-dimensional. Check for duplicate columns.")
        if x.size != 1:
            if n is not None and x.size != n:
                raise ValueError(f"{key!r} has {x.size} values, expected {n} subjects.")
            n = x.size
        if not np.isfinite(x).all():
            raise ValueError(f"{key!r} must contain only finite values.")
        values[key] = np.maximum(x, 0.0)
    return values


def biological_risk_equation(
    states: _States | None = None,
    *,
    use_priors: bool = False,
    seed: int | None = None,
    **kwargs: Any,
) -> np.ndarray | float:
    """Return final-state risk for one subject or a batch in input order.

    Pass a DataFrame, a row or a mapping of state names to values. Named
    states can also be supplied as keywords, overriding values in a mapping.
    Extra record fields are ignored. Omitted states default to zero and
    finite negative values are clipped to zero. Scalars and one-element
    vectors broadcast across subjects.

    With ``use_priors=True``, draw one registry for the entire call using
    ``seed``. The caller's active registry and its caches remain unchanged.
    A DataFrame always returns a vector. Other single-subject inputs return
    a float.
    """
    state = _state_values(states, kwargs)
    coefficients = sampled_registry(seed=seed) if use_priors else registry()
    risk = expit(
        coefficients.get("dynamics.latent_risk.intercept")
        + coefficients.get("dynamics.latent_risk.dna_coupling") * np.log1p(state["dna_adducts"])
        + coefficients.get("dynamics.latent_risk.ros_coupling") * np.log1p(state["ros"])
        + coefficients.get("dynamics.latent_risk.inflammation_coupling") * np.log1p(state["inflammation"])
        + coefficients.get("dynamics.latent_risk.proliferation_coupling") * state["proliferation"]
        + coefficients.get("dynamics.latent_risk.epigenetic_coupling") * np.log1p(state["epigenetic_age"])
        + coefficients.get("dynamics.latent_risk.driver_coupling") * np.log1p(state["driver_count"])
        + coefficients.get("dynamics.latent_risk.clone_coupling") * state["clone_fraction"]
        + coefficients.get("dynamics.latent_risk.immune_coupling") * state["immune_clearance"]
    )
    if risk.size == 1 and not isinstance(states, pd.DataFrame):
        return float(risk.item())
    return risk


def get_biology_version() -> str:
    """Return the biological equation version."""
    return BIOLOGY_VERSION
