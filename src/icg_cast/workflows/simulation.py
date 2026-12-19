"""Generate and export a cohort, optionally using a calibration bundle."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..calibration import CalibrationBundle
from ..config import SimConfig
from ..io import write_cohort, write_simulation_metadata
from ..plotting import plot_trajectories
from ..simulator import simulate_cohort


def run_simulation(
    cfg: SimConfig,
    outdir: str | Path,
    *,
    plots: bool,
    calibration: CalibrationBundle | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Path]]:
    """Write to outdir, which can be a private staging area distinct from cfg.outdir."""
    cohort, trajectories = simulate_cohort(cfg, calibration=calibration)
    paths = {
        "cohort": write_cohort(cohort, outdir),
        "metadata": write_simulation_metadata(
            cfg,
            outdir,
            extra={
                "n_trajectories_retained": len(trajectories),
                "synthetic_only": True,
                "calibration_sources": sorted(calibration.provenance) if calibration is not None else [],
            },
        ),
    }
    if plots:
        plot = plot_trajectories(trajectories, outdir)
        if plot is not None:
            paths["trajectory plot"] = plot
    return cohort, trajectories, paths
