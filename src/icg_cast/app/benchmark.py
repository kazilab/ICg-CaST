"""Fit the workbench benchmark and write its downloadable reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..benchmark.runner import evaluate_benchmark, fit_benchmark
from ..io import ensure_dir
from .workflows import _write_json


def _benchmark(
    *,
    cohort_name: str,
    variant_name: str,
    seed: int,
    n: int,
    months: int,
    test_size: float,
    responsive_threshold: float,
    outdir: Path,
) -> dict[str, Any]:
    """Write all artifacts to the caller's staging folder and return the displayed results."""
    outdir = ensure_dir(outdir)
    fitted = fit_benchmark(
        cohort_name=cohort_name, variant_name=variant_name, seed=seed, n=n, months=months, test_size=test_size
    )
    summary, recovery, intervention = evaluate_benchmark(
        fitted, responsive_threshold=responsive_threshold, include_metadata=False
    )
    _write_json(outdir / "benchmark_summary.json", summary)
    fitted.cohort.to_csv(outdir / f"{cohort_name}_{variant_name}_cohort.csv", index=False)
    recovery.to_csv(outdir / "bottleneck_recovery.csv", index=False)
    intervention.to_csv(outdir / "intervention_conformity.csv", index=False)
    return {"outdir": outdir, "summary": summary, "recovery": recovery, "intervention": intervention}
