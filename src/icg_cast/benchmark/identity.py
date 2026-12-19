"""Benchmark identity: what a generated ICg-Bench cohort actually depends on.

``DGPVariant.hash()`` covers only a variant's descriptive fields. Cohorts also
depend on the generator code, the coefficient values read from the registry
at run time, the outcome definition, and the reference oracle. A
:class:`BenchmarkIdentity` combines all of these:

``variant_config_hash``
    ``DGPVariant.hash()``: name, description, axes, sizes, extra fields.
``benchmark_version``
    :data:`BENCHMARK_VERSION`, bumped by hand for any change to generator or
    outcome behaviour. The regression fixtures in
    ``tests/fixtures/benchmark_regression_<version>.json`` fail when behaviour
    changes without a bump.
``coefficient_digest``
    :func:`coefficient_digest` of the registry in use: SHA-256 over every
    card's name, value, and effect direction. Comments, ordering, and other
    provenance text do not enter it, so formatting-only edits keep the
    identity; any value change alters it.
``oracle_version``
    The frozen reference oracle version.

Source identity (package version, file digests, VCS revision) is recorded
separately by :func:`source_identity`; a formatting-only source change gets a
new source identifier without implying a new benchmark version.

:func:`frozen_registry` loads the bundled, checksum-verified snapshot for each
benchmark version. Generators use it by default, independently of the live
biology registry and its environment override. An explicit ``use_registry``
context selects a sensitivity/calibration overlay instead; its changed digest
is recorded and ``matches_pinned_coefficients`` is false.
"""

from __future__ import annotations

import functools
import hashlib
import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..coefficients.registry import (
    CoefficientRegistry,
    active_registry,
    load_registry,
    registry,
    use_registry,
)
from ..oracle.reference_risk_oracle import get_oracle_version
from .dgp import DGPVariant, load_variant

IDENTITY_SCHEMA_VERSION = "1"
BENCHMARK_VERSION = "0.1.0"

#: Coefficient digest for each released benchmark version. The 0.1.0 pin is
#: the registry at upstream revision fdb27ec (file SHA-256 707b0eff...).
PINNED_COEFFICIENT_DIGESTS: dict[str, str] = {
    "0.1.0": "8dbfe526aa843df30dd2a81987b40c6316333970940c568f0faf00511d1a5db7",
}

# Exact bytes of the bundled snapshot. Its values and signs are unchanged from
# fdb27ec; only the obsolete planning-note citation has been repaired.
PINNED_SNAPSHOT_SHA256: dict[str, str] = {
    "0.1.0": "0755c90f34c493bf322382141e05f9c790525de68047444eed3dc1f74e346b89",
}


def frozen_registry_path(version: str = BENCHMARK_VERSION) -> Path:
    """Package resource for a supported benchmark version; never search the cwd."""
    if version not in PINNED_SNAPSHOT_SHA256:
        raise ValueError(f"no frozen coefficient snapshot for benchmark {version!r}")
    return Path(__file__).resolve().parents[1] / "data" / "benchmarks" / f"coefficient_cards_{version}.yaml"


@functools.cache
def frozen_registry(version: str = BENCHMARK_VERSION) -> CoefficientRegistry:
    """Load a snapshot after checking its file hash and scientific coefficient digest."""
    path = frozen_registry_path(version)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PINNED_SNAPSHOT_SHA256[version]:
        raise ValueError(f"frozen benchmark {version} coefficient snapshot checksum mismatch: {path}")
    reg = load_registry(path)
    if coefficient_digest(reg) != PINNED_COEFFICIENT_DIGESTS[version]:
        raise ValueError(f"frozen benchmark {version} coefficient values differ from the pinned digest")
    return reg


def benchmark_registry() -> CoefficientRegistry:
    """Explicit sensitivity override, or the frozen current benchmark snapshot."""
    active = active_registry()
    return frozen_registry() if active is None else active


@contextmanager
def benchmark_context() -> Iterator[CoefficientRegistry]:
    """Use one selected registry for generation, model fitting, and identity recording.

    Can also decorate benchmark entry points. Explicit ``use_registry`` contexts
    are preserved, including nested cohort-specific susceptibility overlays.
    """
    with use_registry(benchmark_registry()) as reg:
        yield reg


def _canonical(value: Any) -> Any:
    # ints and floats that compare equal behave identically once read through
    # ``registry().get``, so both hash by exact binary float value.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float.hex(float(value))
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in sorted(value.items())}
    return value


def coefficient_digest(reg: CoefficientRegistry | None = None) -> str:
    """SHA-256 over the behaviour-relevant content of a registry.

    Uses each card's ``name``, ``default_value``, and ``effect_direction``,
    sorted by name. Floats are hashed by exact binary value.
    """
    reg = registry() if reg is None else reg
    payload = [
        [card.name, _canonical(card.default_value), card.effect_direction]
        for card in sorted(reg, key=lambda c: c.name)
    ]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class BenchmarkIdentity:
    """Identity of one benchmark variant under one coefficient registry."""

    variant_name: str
    variant_config_hash: str
    benchmark_version: str
    coefficient_digest: str
    oracle_version: str
    schema_version: str = IDENTITY_SCHEMA_VERSION

    @property
    def identity_hash(self) -> str:
        """Short digest of all identity fields; changes if any of them changes."""
        blob = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    @property
    def matches_pinned_coefficients(self) -> bool:
        return PINNED_COEFFICIENT_DIGESTS.get(self.benchmark_version) == self.coefficient_digest

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["identity_hash"] = self.identity_hash
        out["matches_pinned_coefficients"] = self.matches_pinned_coefficients
        return out


def benchmark_identity(
    variant: str | DGPVariant, reg: CoefficientRegistry | None = None
) -> BenchmarkIdentity:
    """Identity under ``reg`` (default: the same registry as benchmark generation)."""
    v = load_variant(variant) if isinstance(variant, str) else variant
    return BenchmarkIdentity(
        variant_name=v.name,
        variant_config_hash=v.hash(),
        benchmark_version=BENCHMARK_VERSION,
        coefficient_digest=coefficient_digest(benchmark_registry() if reg is None else reg),
        oracle_version=get_oracle_version(),
    )


def _git_revision(path: Path) -> dict[str, Any] | None:
    try:
        rev = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"revision": rev, "modified_tracked_files": bool(dirty)}


def source_identity() -> dict[str, Any]:
    """Report the actual benchmark source, including a file only when known.

    An explicit registry may have been constructed entirely in memory. Its
    effective values are identified by the digest in benchmark_identity().
    """
    from .._branding import VERSION

    package_dir = Path(__file__).resolve().parents[1]
    registry_path = frozen_registry_path() if benchmark_registry() is frozen_registry() else None
    checkout = package_dir.parents[1]
    git = _git_revision(checkout) if (checkout / "pyproject.toml").is_file() else None
    return {
        "package_version": VERSION,
        "registry_source": "frozen_snapshot" if registry_path else "explicit_registry",
        "registry_path": str(registry_path) if registry_path else None,
        "registry_file_sha256": hashlib.sha256(registry_path.read_bytes()).hexdigest() if registry_path else None,
        "git": git,
    }


def regression_summary(variant: str, *, n: int, months: int, seed: int) -> dict[str, float]:
    """Summary statistics of a small generated cohort, for regression fixtures.

    Covers the outcome, its probability, and the mean of every final latent
    state and every numeric observation column, so a change in any generator
    stage moves at least one value.
    """
    import numpy as np

    from .generators import generate

    df, _ = generate(variant, n=n, months=months, seed=seed)
    out: dict[str, float] = {
        "n_rows": float(len(df)),
        "event_rate": float(df["future_cancer_transition_event"].mean()),
        "mean_event_probability": float(df["future_event_probability"].mean()),
    }
    numeric = df.select_dtypes(include=[np.number])
    for col in sorted(numeric.columns):
        out[f"mean:{col}"] = float(numeric[col].mean())
    return out
