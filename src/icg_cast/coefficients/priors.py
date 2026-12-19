"""Prior samplers for coefficient-card uncertainty.

The registry stores point values as prior centers. Evidence level supplies a
default spread: E1 is tightest, E5 widest. Card-level ``prior_params`` can
override the spread or bounds for a specific coefficient.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
from scipy.special import expit, logit

from .registry import CoefficientCard, CoefficientRegistry, registry

EVIDENCE_LOG_SIGMA: dict[str, float] = {
    "E1": 0.05,
    "E2": 0.10,
    "E3": 0.18,
    "E4": 0.28,
    "E5": 0.45,
}

EVIDENCE_DIRICHLET_CONCENTRATION: dict[str, float] = {
    "E1": 2000.0,
    "E2": 1000.0,
    "E3": 300.0,
    "E4": 120.0,
    "E5": 40.0,
}


def prior_sigma_for_evidence(evidence_level: str) -> float:
    """Return the default log/normal-scale prior spread for an evidence level."""
    try:
        return EVIDENCE_LOG_SIGMA[evidence_level]
    except KeyError as exc:
        raise ValueError(f"unknown evidence level: {evidence_level!r}") from exc


def _scalar_distribution(center: float) -> str:
    if not np.isfinite(center):
        raise ValueError("prior center must be finite")
    if 0.0 < center < 1.0:
        return "logit_normal"
    if center > 0.0:
        return "lognormal"
    if center < 0.0:
        return "signed_lognormal"
    return "normal"


def get_prior_params(evidence_level: str, median: float | int = 1.0) -> dict[str, float | str]:
    """Describe the automatic prior for a non-structural scalar coefficient."""
    return {
        "distribution": _scalar_distribution(float(median)),
        "sigma": prior_sigma_for_evidence(evidence_level),
    }


def _concentration_for_evidence(evidence_level: str) -> float:
    try:
        return EVIDENCE_DIRICHLET_CONCENTRATION[evidence_level]
    except KeyError as exc:
        raise ValueError(f"unknown evidence level: {evidence_level!r}") from exc


def _is_structural_fixed(card: CoefficientCard) -> bool:
    if card.is_string:
        return True
    name = card.name
    fixed_suffixes = (".seed", ".min", ".max", ".min_count")
    return name.endswith(fixed_suffixes)


def _params_float(params: Mapping[str, Any], key: str, default: float) -> float:
    if key not in params:
        return default
    try:
        value = float(params[key])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"prior {key} must be a finite number") from exc
    if not np.isfinite(value):
        raise ValueError(f"prior {key} must be finite")
    if key in {"sigma", "scale"} and value < 0:
        raise ValueError(f"prior {key} must be non-negative")
    return value


def _clip_to_bounds(sampled: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    """Apply bounds on the original coefficient scale, including its sign."""
    if params.get("low") is None and params.get("high") is None:
        return sampled
    low = -np.inf if params.get("low") is None else _params_float(params, "low", -np.inf)
    high = np.inf if params.get("high") is None else _params_float(params, "high", np.inf)
    if low > high:
        raise ValueError("prior low cannot exceed high")
    return np.clip(sampled, low, high)


def _normal_sample(
    values: np.ndarray,
    normal: Callable[..., np.ndarray],
    *,
    sigma: float,
    params: Mapping[str, Any],
) -> np.ndarray:
    sd = params.get("sd")
    if sd is None:
        scale = _params_float(params, "scale", 1.0)
        sd_arr = np.maximum(np.abs(values) * sigma, sigma * scale)
    else:
        try:
            sd_arr = np.broadcast_to(np.asarray(sd, dtype=float), values.shape)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("prior sd must be numeric and match the coefficient shape") from exc
        if not np.isfinite(sd_arr).all() or np.any(sd_arr < 0):
            raise ValueError("prior sd must be finite and non-negative")
    return _clip_to_bounds(normal(values, sd_arr), params)


def _lognormal_sample(
    values: np.ndarray,
    normal: Callable[..., np.ndarray] | np.random.Generator,
    *,
    sigma: float,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Apply log-scale sigma or use an additive normal draw for absolute sd.

    The study sensitivity code passes its Generator directly. Correlated
    draws supply a callable that reuses a precomputed latent normal.
    """
    if isinstance(normal, np.random.Generator):
        normal = normal.normal
    if "sd" in params:
        return _normal_sample(values, normal, sigma=sigma, params=params)
    sigma = _params_float(params, "sigma", sigma)
    with np.errstate(over="ignore", invalid="ignore"):
        sampled = values * np.exp(normal(0.0, sigma, size=values.shape))
    return _clip_to_bounds(sampled, params)


def _signed_lognormal_sample(
    values: np.ndarray,
    normal: Callable[..., np.ndarray],
    *,
    sigma: float,
    params: Mapping[str, Any],
) -> np.ndarray:
    unbounded = {key: value for key, value in params.items() if key not in ("low", "high")}
    sampled = np.sign(values) * _lognormal_sample(np.abs(values), normal, sigma=sigma, params=unbounded)
    zero_mask = values == 0.0
    if np.any(zero_mask):
        if unbounded.get("sd") is not None:
            unbounded["sd"] = np.broadcast_to(unbounded["sd"], values.shape)[zero_mask]
        sampled[zero_mask] = _normal_sample(values[zero_mask], normal, sigma=sigma, params=unbounded)
    return _clip_to_bounds(sampled, params)


def _logit_normal_sample(
    values: np.ndarray,
    normal: Callable[..., np.ndarray],
    *,
    sigma: float,
    params: Mapping[str, Any],
) -> np.ndarray:
    sigma = _params_float(params, "sigma", sigma)
    low = _params_float(params, "low", 0.0)
    high = _params_float(params, "high", 1.0)
    if high <= low:
        raise ValueError(f"logit_normal high must be greater than low; got {low}, {high}")
    eps = _params_float(params, "eps", 1e-6)
    if not 0.0 < eps < 0.5:
        raise ValueError("logit_normal eps must be between 0 and 0.5, exclusive")
    scaled = np.clip((values - low) / (high - low), eps, 1.0 - eps)
    sampled = expit(logit(scaled) + normal(0.0, sigma, size=values.shape))
    return low + sampled * (high - low)


def _dirichlet_sample(
    values: np.ndarray,
    rng: np.random.Generator,
    *,
    params: Mapping[str, Any],
    evidence_level: str,
) -> np.ndarray:
    if np.any(values < 0):
        raise ValueError("dirichlet prior requires non-negative values")
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("dirichlet prior requires a finite positive total")
    probs = values / total
    concentration = _params_float(
        params,
        "concentration",
        _concentration_for_evidence(evidence_level),
    )
    if concentration <= 0.0:
        raise ValueError("dirichlet concentration must be positive")
    # Regularisation floor: ``rng.dirichlet`` requires strictly positive
    # alpha, so components with ``probs[i] ≈ 0`` would otherwise raise. The
    # floor at 1e-3 keeps the sampler well-defined for peaked priors at the
    # cost of injecting a small amount of mass into nominally-zero components.
    alpha = np.maximum(probs * concentration, 1e-3)
    return rng.dirichlet(alpha)


def _auto_distribution(card: CoefficientCard, values: np.ndarray) -> str:
    if _is_structural_fixed(card):
        return "fixed"
    if values.ndim == 1 and values.size > 1:
        if np.all(values >= 0.0) and np.isclose(values.sum(), 1.0, rtol=1e-6, atol=1e-8):
            return "dirichlet"
        if np.all((0.0 <= values) & (values <= 1.0)):
            return "logit_normal"
        if np.all(values > 0.0):
            return "lognormal"
        if np.all(values < 0.0):
            return "signed_lognormal"
        return "normal"
    return _scalar_distribution(float(values.reshape(-1)[0]))


def sample_card_prior(
    card: CoefficientCard,
    rng: np.random.Generator,
) -> float | int | str | tuple[float, ...]:
    """Draw one coefficient value from a card's prior distribution."""
    return _draw_card(card, rng, rng.normal)


def _draw_card(
    card: CoefficientCard,
    rng: np.random.Generator,
    normal: Callable[..., np.ndarray],
) -> float | int | str | tuple[float, ...]:
    """Apply the same card transformations to independent and correlated normal draws."""
    if _is_structural_fixed(card) or card.prior_distribution == "fixed":
        return card.default_value
    sigma = prior_sigma_for_evidence(card.evidence_level)
    params = card.prior_params
    value = card.default_value
    values = np.asarray(value if isinstance(value, tuple) else [value], dtype=float)
    distribution = (
        _auto_distribution(card, values) if card.prior_distribution == "auto" else card.prior_distribution
    )
    if distribution == "normal":
        sampled = _normal_sample(values, normal, sigma=sigma, params=params)
    elif distribution == "lognormal":
        if np.any(values < 0.0):
            raise ValueError(f"{card.name!r} has negative value but lognormal prior")
        sampled = _lognormal_sample(values, normal, sigma=sigma, params=params)
    elif distribution == "signed_lognormal":
        sampled = _signed_lognormal_sample(values, normal, sigma=sigma, params=params)
    elif distribution == "logit_normal":
        sampled = _logit_normal_sample(values, normal, sigma=sigma, params=params)
    elif distribution == "dirichlet":
        sampled = _dirichlet_sample(values, rng, params=params, evidence_level=card.evidence_level)
    else:  # registry validation should make this unreachable
        raise ValueError(f"unsupported prior distribution: {distribution!r}")

    if not np.isfinite(sampled).all():
        raise ValueError(f"prior draw for {card.name!r} must be finite")
    if isinstance(value, tuple):
        return tuple(float(x) for x in sampled)
    return float(sampled.reshape(-1)[0])


def sample_coefficient(
    name: str,
    median: float | int,
    evidence_level: str = "E5",
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> float:
    """Compatibility wrapper for sampling one scalar coefficient."""
    active_rng = np.random.default_rng(seed) if rng is None else rng
    card = CoefficientCard(
        name=name,
        default_value=float(median),
        evidence_level=evidence_level,
    )
    return float(sample_card_prior(card, active_rng))


def sample_coefficient_vector(
    names: Sequence[str],
    medians: Sequence[float],
    evidence_levels: Sequence[str],
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Draw independent scalar priors in input order using a single random stream."""
    return sample_correlated_coefficients(names, medians, evidence_levels, correlation=0, rng=rng, seed=seed)


def _scalar_normal(z: float, loc, scale, size=None) -> np.ndarray:
    """Rescale one standard-normal draw for a scalar card."""
    return np.asarray(loc + scale * z).reshape((1,) if size is None else size)


def sample_correlated_coefficients(
    names: Sequence[str],
    medians: Sequence[float],
    evidence_levels: Sequence[str],
    correlation: float = 0.6,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Draw scalar priors with a common correlation between latent normal draws.

    With n >= 2 the valid range is [-1/(n-1), 1]. Transformations can change
    the correlation of the resulting coefficients. Structural constants stay fixed.
    """
    n = len(names)
    if len(medians) != n or len(evidence_levels) != n:
        raise ValueError("names, medians and evidence_levels must have the same length")
    lower = -1.0 / (n - 1) if n >= 2 else -1.0
    rho = float(correlation)
    if not np.isfinite(rho) or not lower <= rho <= 1.0:
        raise ValueError(f"correlation must be finite and in [{lower}, 1] for {n} coefficients")
    cards = [
        CoefficientCard(name=name, default_value=float(median), evidence_level=level)
        for name, median, level in zip(names, medians, evidence_levels, strict=True)
    ]
    active_rng = np.random.default_rng(seed) if rng is None else rng
    if n < 2 or rho == 0:
        return np.asarray([sample_card_prior(card, active_rng) for card in cards], dtype=float)

    # The equicorrelation matrix has two eigenspaces: the mean and the
    # deviations from it. Scaling them separately also handles singular endpoints.
    draws = active_rng.standard_normal(n)
    mean = draws.mean()
    z = np.sqrt(1 - rho) * (draws - mean) + np.sqrt(max(0.0, 1 + (n - 1) * rho)) * mean
    return np.asarray(
        [
            _draw_card(card, active_rng, partial(_scalar_normal, draw))
            for card, draw in zip(cards, z, strict=True)
        ],
        dtype=float,
    )


def sampled_registry(
    base: CoefficientRegistry | None = None,
    *,
    seed: int | None = None,
) -> CoefficientRegistry:
    """Return a registry whose numeric point values are sampled from priors."""
    source = registry() if base is None else base
    rng = np.random.default_rng(seed)
    cards = [replace(card, default_value=sample_card_prior(card, rng)) for card in source]
    return CoefficientRegistry(cards, schema_version=source.schema_version)
