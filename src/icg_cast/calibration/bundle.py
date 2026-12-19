"""Opt-in calibration data shared by the simulator, graph and coefficient overlay."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import KCC_NAMES
from ._tables import calibration_table, finite_numbers
from .signatures import _normalized_profiles


def _check_records(rows: object, field_name: str) -> None:
    if rows is not None and (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)):
        raise ValueError(f"{field_name} must be a list of records")


@dataclass
class CalibrationBundle:
    """Optional overrides and their source records.

    Signature profiles share 96 distinct context labels in file order. The
    simulator aligns its own profiles to that order. Each archetype has one
    activation per KCC. LINCS rows target a perturbagen and transcript module.
    Graph edges and node attributes enrich the default theory graph.
    """

    signature_labels: list[str] | None = None
    signature_profiles: dict[str, list[float]] | None = None
    archetype_kcc: dict[str, list[float]] | None = None
    transcript_module_priors: list[dict[str, Any]] | None = None
    graph_edges: list[dict[str, Any]] | None = None
    graph_node_attributes: dict[str, dict[str, Any]] | None = None
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)

    def signature_profile_arrays(self) -> tuple[list[str], dict[str, np.ndarray]] | None:
        """Return the labels and normalized profiles, or None if both are unset."""
        if self.signature_labels is None and self.signature_profiles is None:
            return None
        if self.signature_labels is None or self.signature_profiles is None:
            raise ValueError("signature_labels and signature_profiles must be supplied together")
        return _normalized_profiles(self.signature_labels, self.signature_profiles)

    def archetype_kcc_arrays(self) -> dict[str, tuple[float, ...]] | None:
        """Return a validated activation vector per calibrated archetype."""
        if self.archetype_kcc is None:
            return None
        if not isinstance(self.archetype_kcc, dict):
            raise ValueError("archetype_kcc must be a mapping of names to vectors")
        out = {}
        for name, values in self.archetype_kcc.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("archetype names must be non-empty strings")
            try:
                arr = np.asarray(values, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"archetype {name!r} must contain numeric KCC values") from exc
            if arr.shape != (len(KCC_NAMES),):
                raise ValueError(f"archetype {name!r} must have {len(KCC_NAMES)} KCC values in one vector")
            if not np.isfinite(arr).all() or (arr < 0).any() or (arr > 1).any():
                raise ValueError(f"archetype {name!r} must have finite KCC values in [0, 1]")
            out[name] = tuple(float(v) for v in arr)
        return out or None

    def module_prior_table(self, *, require_counts: bool = False) -> pd.DataFrame | None:
        """Validate LINCS priors. Only coefficient export requires mapped gene counts."""
        rows = self.transcript_module_priors
        _check_records(rows, "transcript_module_priors")
        if not rows:
            return None
        frame = pd.DataFrame(rows)
        keys = ("perturbagen", "module")
        try:
            priors = calibration_table(frame, source="LINCS priors", keys=keys, value="mean_score")
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        for key in keys:
            priors[key] = priors[key].astype(str)
        if priors.duplicated(list(keys)).any():
            raise ValueError("duplicate LINCS prior for the same perturbagen and module")
        if "n_genes" in frame:
            counts = finite_numbers(frame["n_genes"], source="LINCS priors")
            has_bool = any(isinstance(n, (bool, np.bool_)) for n in frame["n_genes"])
            if has_bool or (counts <= 0).any() or (counts % 1 != 0).any():
                raise ValueError("LINCS n_genes must contain positive integers")
            priors["n_genes"] = counts.map(int)
        elif require_counts:
            raise ValueError("LINCS n_genes is required for coefficient updates")
        return priors

    def validate_graph_fields(self) -> None:
        """Check record containers before processing individual nodes and edges."""
        _check_records(self.graph_edges, "graph_edges")
        nodes = self.graph_node_attributes
        if nodes is not None and (
            not isinstance(nodes, dict) or not all(isinstance(attrs, dict) for attrs in nodes.values())
        ):
            raise ValueError("graph_node_attributes must map node IDs to attribute records")
        if not isinstance(self.provenance, dict) or not all(
            isinstance(p, dict) for p in self.provenance.values()
        ):
            raise ValueError("provenance must map source names to records")

    def _validate(self) -> None:
        self.signature_profile_arrays()
        self.archetype_kcc_arrays()
        self.module_prior_table()
        self.validate_graph_fields()

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def save(self, path: str | Path) -> Path:
        """Validate and serialize before writing, preserving an existing file on errors."""
        self._validate()
        content = json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path


def load_calibration_bundle(path: str | Path) -> CalibrationBundle:
    """Load a full or partial calibration bundle, rejecting misspelled fields."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("calibration bundle must be a JSON object")
    unknown = obj.keys() - {f.name for f in fields(CalibrationBundle)}
    if unknown:
        raise ValueError(f"unknown calibration bundle fields: {sorted(unknown)}")
    bundle = CalibrationBundle(**obj)
    bundle._validate()
    return bundle
