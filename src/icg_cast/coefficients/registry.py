"""Typed cards, YAML storage and context-local coefficient selection.

The bundled registry is ``icg_cast/data/coefficient_cards.yaml``. The schema,
evidence levels and supported overrides are described in ``docs/coefficients.md``.
"""

from __future__ import annotations

import contextvars
import functools
import math
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import yaml

_SCHEMA_VERSION = "0.2"
_CardValue = float | int | str | tuple[float, ...]
EVIDENCE_LEVELS: tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5")
PRIOR_DISTRIBUTIONS: tuple[str, ...] = (
    "auto",
    "fixed",
    "normal",
    "lognormal",
    "signed_lognormal",
    "logit_normal",
    "dirichlet",
)


def _number(value: object, label: str) -> float | int:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return int(value) if isinstance(value, Integral) else float(value)
        except OverflowError:
            pass
    raise ValueError(f"{label} must be a finite number")


def _vector(values: list | tuple, label: str) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{label} must be a non-empty numeric vector")
    return tuple(float(_number(value, label)) for value in values)


class _PriorParams(dict):
    """Keep the dict API while protecting shared, frozen cards from mutation."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("prior_params are read-only. Use replace_card() to change them.")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly

    def __reduce__(self):
        return type(self), (dict(self),)


def _prior_params(name: str, params: Mapping[str, Any]) -> _PriorParams:
    if not isinstance(params, Mapping):
        raise ValueError(f"card {name!r} prior_params must be a mapping")
    result = {}
    for key, value in params.items():
        label = f"card {name!r} prior_params.{key}"
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"card {name!r} prior_params keys must be non-empty strings")
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            result[key] = _vector(value, label)
        elif value is None:
            result[key] = None
        else:
            if isinstance(value, str):
                try:
                    value = float(value)
                except ValueError as exc:
                    raise ValueError(f"{label} must be numeric") from exc
            result[key] = _number(value, label)
    return _PriorParams(result)


@dataclass(frozen=True)
class CoefficientCard:
    """One numeric coefficient (or vector / categorical label) plus provenance."""

    name: str
    default_value: _CardValue
    effect_direction: int | None = None
    units: str = ""
    evidence_level: str = "E5"
    source: str = ""
    notes: str = ""
    last_reviewed: str = ""
    prior_distribution: str = "auto"
    prior_params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or self.name.strip() != self.name:
            raise ValueError("coefficient name must be a non-empty string without surrounding whitespace")
        if self.evidence_level not in EVIDENCE_LEVELS:
            raise ValueError(
                f"card {self.name!r} has invalid evidence_level "
                f"{self.evidence_level!r}; expected one of {EVIDENCE_LEVELS}"
            )
        if self.prior_distribution not in PRIOR_DISTRIBUTIONS:
            raise ValueError(
                f"card {self.name!r} has invalid prior_distribution "
                f"{self.prior_distribution!r}; expected one of {PRIOR_DISTRIBUTIONS}"
            )
        object.__setattr__(self, "prior_params", _prior_params(self.name, self.prior_params))
        if self.effect_direction is not None:
            direction = self.effect_direction
            if isinstance(direction, str) and direction.strip() in ("-1", "0", "1", "+1"):
                direction = int(direction)
            if isinstance(direction, bool) or not isinstance(direction, Real) or direction not in (-1, 0, 1):
                raise ValueError(
                    f"card {self.name!r} has invalid effect_direction "
                    f"{self.effect_direction!r}; expected -1, 0, 1, or null"
                )
            object.__setattr__(self, "effect_direction", int(direction))
        value = self.default_value
        label = f"card {self.name!r} default_value"
        if isinstance(value, (list, tuple)):
            value = _vector(value, label)
        elif isinstance(value, str):
            if not value.strip():
                raise ValueError(f"{label} cannot be a blank label")
        else:
            value = _number(value, label)
        object.__setattr__(self, "default_value", value)

    @property
    def is_vector(self) -> bool:
        return isinstance(self.default_value, tuple)

    @property
    def is_string(self) -> bool:
        return isinstance(self.default_value, str)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "name": self.name,
            "default_value": (list(self.default_value) if self.is_vector else self.default_value),
            "units": self.units,
            "evidence_level": self.evidence_level,
            "source": self.source,
            "notes": self.notes,
            "last_reviewed": self.last_reviewed,
            "prior_distribution": self.prior_distribution,
            "prior_params": {k: list(v) if isinstance(v, tuple) else v for k, v in self.prior_params.items()},
        }
        if self.effect_direction is not None:
            out["effect_direction"] = self.effect_direction
        return out


def _index_cards(cards: Iterable[CoefficientCard]) -> dict[str, CoefficientCard]:
    indexed = {}
    for card in cards:
        if card.name in indexed:
            raise ValueError(f"duplicate coefficient name: {card.name!r}")
        indexed[card.name] = card
    return indexed


class CoefficientRegistry:
    """Indexed collection of :class:`CoefficientCard` records."""

    def __init__(self, cards: Iterable[CoefficientCard], schema_version: str = _SCHEMA_VERSION) -> None:
        self._cards = _index_cards(cards)
        self.schema_version = schema_version

    def __contains__(self, name: str) -> bool:
        return name in self._cards

    def __len__(self) -> int:
        return len(self._cards)

    def __iter__(self) -> Iterator[CoefficientCard]:
        return iter(self._cards.values())

    def names(self) -> list[str]:
        return list(self._cards)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the registry to the on-disk YAML schema."""
        return {
            "schema_version": self.schema_version,
            "cards": [card.to_dict() for card in self],
        }

    def card(self, name: str) -> CoefficientCard:
        try:
            return self._cards[name]
        except KeyError as exc:
            raise KeyError(f"unknown coefficient: {name!r}") from exc

    def get(self, name: str) -> float:
        card = self.card(name)
        if card.is_vector:
            raise TypeError(f"{name!r} is a vector; use get_vector()")
        if card.is_string:
            raise TypeError(f"{name!r} is a string; use get_str()")
        return float(card.default_value)

    def get_vector(self, name: str) -> tuple[float, ...]:
        value = self.card(name).default_value
        if not isinstance(value, tuple):
            raise TypeError(f"{name!r} is not a vector")
        return value

    def get_str(self, name: str) -> str:
        card = self.card(name)
        if not card.is_string:
            raise TypeError(f"{name!r} is not a string")
        return str(card.default_value)

    def filter(
        self,
        *,
        evidence_level: str | None = None,
        prefix: str | None = None,
    ) -> list[CoefficientCard]:
        results = list(self._cards.values())
        if evidence_level is not None:
            if evidence_level not in EVIDENCE_LEVELS:
                raise ValueError(f"evidence_level must be one of {EVIDENCE_LEVELS}; got {evidence_level!r}")
            results = [c for c in results if c.evidence_level == evidence_level]
        if prefix is not None:
            results = [c for c in results if c.name.startswith(prefix)]
        return results

    def replace_card(self, name: str, **changes: Any) -> CoefficientRegistry:
        """Return a new registry with one card replaced."""
        card = self.card(name)
        updated = replace(card, **changes)
        return self.replace_cards([updated])

    def replace_cards(self, cards: Iterable[CoefficientCard]) -> CoefficientRegistry:
        """Return a new registry with the supplied cards added or replaced."""
        updated = self._cards | _index_cards(cards)
        return CoefficientRegistry(updated.values(), schema_version=self.schema_version)


BUNDLED_REGISTRY_RESOURCE = "data/coefficient_cards.yaml"
"""Package-relative location of the canonical coefficient registry."""


def bundled_registry_path() -> Path:
    """Return the path of the registry bundled with the installed package."""
    return Path(__file__).resolve().parents[1] / BUNDLED_REGISTRY_RESOURCE


def default_registry_path() -> Path:
    """Locate the coefficient registry used when no path is given.

    Search order:
        1. ``$ICG_CAST_COEFFICIENTS_PATH`` (an explicit override; it must exist).
        2. The canonical registry bundled with the package,
           ``icg_cast/data/coefficient_cards.yaml``.

    The working directory and its ancestors are never searched, so the result
    does not depend on where a command is run or on a nearby source checkout.
    """
    env = os.environ.get("ICG_CAST_COEFFICIENTS_PATH")
    if env:
        path = Path(env).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"ICG_CAST_COEFFICIENTS_PATH={env!r} but no such file")
        return path

    bundled = bundled_registry_path()
    if bundled.is_file():
        return bundled

    raise FileNotFoundError(
        f"bundled coefficient registry missing at {bundled}; the installation is "
        "incomplete. Reinstall icg-cast or set ICG_CAST_COEFFICIENTS_PATH."
    )


class _RegistryLoader(yaml.SafeLoader):
    """Report repeated YAML fields instead of silently keeping the last value."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue  # Explicit fields can override a YAML merge.
            key = self.construct_object(key_node)
            if not isinstance(key, str):
                raise ValueError(f"expected a string field at line {key_node.start_mark.line + 1}")
            if key in seen:
                raise ValueError(f"duplicate YAML field {key!r} at line {key_node.start_mark.line + 1}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


_CARD_FIELDS = {f.name for f in fields(CoefficientCard)}


def _load_card(entry: object, defaults: dict[str, Any], index: int) -> CoefficientCard:
    if not isinstance(entry, dict):
        raise ValueError(f"card {index} must be a mapping")
    merged = defaults | entry
    missing = {"name", "default_value"} - merged.keys()
    if missing:
        raise ValueError(f"card {index} missing required field(s): {sorted(missing)}")
    unknown = merged.keys() - _CARD_FIELDS
    if unknown:
        raise ValueError(f"card {merged['name']!r} has unknown fields: {sorted(unknown)}")
    # PyYAML can read unquoted dates and numeric units as non-string values.
    for key in ("units", "source", "notes", "last_reviewed"):
        if key in merged:
            merged[key] = str(merged[key])
    return CoefficientCard(**merged)


def load_registry(path: str | Path | None = None) -> CoefficientRegistry:
    """Load card defaults and overrides in declaration order from local YAML."""
    p = Path(path).expanduser() if path is not None else default_registry_path()
    with p.open(encoding="utf-8") as f:
        doc = yaml.load(f, Loader=_RegistryLoader)
    if not isinstance(doc, dict):
        raise ValueError(f"expected a YAML mapping at top level; got {type(doc).__name__}")
    defaults = doc.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("`defaults` must be a mapping")
    raw_cards = doc.get("cards")
    if not isinstance(raw_cards, list):
        raise ValueError("`cards` must be a list of card mappings")
    version = doc.get("schema_version", _SCHEMA_VERSION)
    if not isinstance(version, str):
        version = str(_number(version, "schema_version"))
    if not version.strip():
        raise ValueError("schema_version must be a non-empty version")
    cards = (_load_card(entry, defaults, i) for i, entry in enumerate(raw_cards, start=1))
    return CoefficientRegistry(cards, schema_version=version)


def save_registry(registry_obj: CoefficientRegistry, path: str | Path) -> Path:
    """Write a coefficient registry YAML file and return the path."""
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        yaml.safe_dump(registry_obj.to_dict(), sort_keys=False),
        encoding="utf-8",
    )
    return p


_active_registry: contextvars.ContextVar[CoefficientRegistry | None] = contextvars.ContextVar(
    "icg_cast_active_coefficient_registry",
    default=None,
)


# Caches that derive values from the active registry register themselves here at
# import time. ``clear_registry_derived_caches()`` clears all of them at once so
# the simulator does not have to enumerate them by name.
_REGISTRY_DERIVED_CACHES: list[Callable[[], None]] = []
_T = TypeVar("_T")


def register_registry_derived_cache(clear: Callable[[], None]) -> None:
    """Register a ``cache_clear``-style callable to be invoked on registry swaps."""
    if clear not in _REGISTRY_DERIVED_CACHES:
        _REGISTRY_DERIVED_CACHES.append(clear)


def registry_derived_cache(build: Callable[[], _T]) -> Callable[[], _T]:
    """Cache a zero-argument coefficient builder by the calling context's registry.

    Two sessions may use different registries at the same time. Clearing caches
    on context entry and exit alone cannot isolate overlapping sessions.
    """

    @functools.lru_cache(maxsize=4)
    def cached(_selected: CoefficientRegistry) -> _T:
        return build()

    @functools.wraps(build)
    def current() -> _T:
        return cached(registry())

    register_registry_derived_cache(cached.cache_clear)
    return current


def clear_registry_derived_caches() -> None:
    """Clear every cache that was derived from a coefficient registry."""
    for clear in _REGISTRY_DERIVED_CACHES:
        clear()


@contextmanager
def use_registry(active: CoefficientRegistry) -> Iterator[CoefficientRegistry]:
    """Use ``active`` temporarily, invalidating derived caches at both boundaries."""
    token = _active_registry.set(active)
    try:
        clear_registry_derived_caches()
        yield active
    finally:
        _active_registry.reset(token)
        clear_registry_derived_caches()


def active_registry() -> CoefficientRegistry | None:
    """Return an explicit context override, excluding the default file/env registry."""
    return _active_registry.get()


@functools.lru_cache(maxsize=1)
def _cached_default_registry() -> CoefficientRegistry:
    return load_registry()


def registry() -> CoefficientRegistry:
    """Return the active registry, or the cached default registry."""
    active = active_registry()
    if active is not None:
        return active
    return _cached_default_registry()


def reset_cache() -> None:
    """Reload the default file and all derived values on their next use."""
    _cached_default_registry.cache_clear()
    clear_registry_derived_caches()
