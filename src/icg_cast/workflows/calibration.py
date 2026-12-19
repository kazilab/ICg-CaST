"""Shared file exports for the calibration CLI and Python callers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..calibration import CalibrationBundle, build_calibration_bundle, calibrated_registry_from_bundle
from ..coefficients import registry, save_registry
from ..data_sources import calibration_provenance_payload
from ..io import ensure_dir


def run_calibration(
    *,
    output_dir: str | Path = "outputs/calibration",
    apply_coefficients: bool = False,
    **sources: Any,
) -> tuple[CalibrationBundle, dict[str, object] | None, dict[str, Path]]:
    """Build from the same keyword inputs as build_calibration_bundle and export the results.

    Return the bundle, the optional coefficient update summary, and the paths
    written by this invocation. The active coefficient registry stays unchanged.
    """
    bundle = build_calibration_bundle(**sources)
    calibrated = updates = None
    if apply_coefficients:
        calibrated, updates = calibrated_registry_from_bundle(registry(), bundle)
    payload = calibration_provenance_payload(bundle.provenance, coefficient_updates=updates)
    provenance_json = json.dumps(payload, indent=2, allow_nan=False) + "\n"

    outdir = ensure_dir(output_dir)
    paths = {
        "calibration bundle": bundle.save(outdir / "calibration_bundle.json"),
        "calibration provenance": outdir / "calibration_provenance.json",
    }
    paths["calibration provenance"].write_text(provenance_json, encoding="utf-8")
    if calibrated is not None:
        paths["calibrated coefficients"] = save_registry(calibrated, outdir / "calibrated_coefficients.yaml")
    return bundle, updates, paths
