"""Coefficient registry: the single source of truth for numeric coefficients.

Every numeric coefficient that drives the qAOP dynamics, the
``latent_risk`` equation, the chemical archetype tables, and the host
susceptibility distributions is declared in
``icg_cast/data/coefficient_cards.yaml`` and loaded through this module.

The omics observation model (`omics.py`) and the toy mutational signature
recipe (`signatures.py`) are also covered by the registry, which exposes
seedable prior sampling for coefficient uncertainty.

Public API::

    from icg_cast.coefficients import registry

    cards = registry()
    decay = cards.get("dynamics.dna_adducts.decay")
    kcc   = cards.get_vector("archetypes.pah_tobacco_like.kcc")
    sig   = cards.get_str("archetypes.pah_tobacco_like.signature")

    # Filter for audit purposes:
    unsourced = cards.filter(evidence_level="E5")

    # Draw a seedable uncertainty realization:
    from icg_cast.coefficients import sampled_registry
    sampled = sampled_registry(seed=42)
"""

from __future__ import annotations

from .priors import (
    get_prior_params,
    prior_sigma_for_evidence,
    sample_card_prior,
    sample_coefficient,
    sample_coefficient_vector,
    sample_correlated_coefficients,
    sampled_registry,
)
from .registry import (
    BUNDLED_REGISTRY_RESOURCE,
    EVIDENCE_LEVELS,
    PRIOR_DISTRIBUTIONS,
    CoefficientCard,
    CoefficientRegistry,
    active_registry,
    bundled_registry_path,
    clear_registry_derived_caches,
    default_registry_path,
    load_registry,
    register_registry_derived_cache,
    registry,
    registry_derived_cache,
    reset_cache,
    save_registry,
    use_registry,
)

__all__ = [
    "BUNDLED_REGISTRY_RESOURCE",
    "EVIDENCE_LEVELS",
    "PRIOR_DISTRIBUTIONS",
    "CoefficientCard",
    "CoefficientRegistry",
    "active_registry",
    "bundled_registry_path",
    "clear_registry_derived_caches",
    "default_registry_path",
    "get_prior_params",
    "load_registry",
    "prior_sigma_for_evidence",
    "register_registry_derived_cache",
    "registry",
    "registry_derived_cache",
    "reset_cache",
    "sample_card_prior",
    "sample_coefficient",
    "sample_coefficient_vector",
    "sample_correlated_coefficients",
    "sampled_registry",
    "save_registry",
    "use_registry",
]
