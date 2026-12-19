"""Run the browser app's simulation, training and demo steps without Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .._branding import PROJECT_NAME, VERSION
from ..config import SimConfig
from ..graph import write_theory_graph
from ..workflows.baselines import run_training
from ..workflows.simulation import run_simulation


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def _simulate(
    *,
    n: int,
    months: int,
    seed: int,
    event_hazard_scale: float,
    coefficient_mode: str,
    coefficient_seed: int | None,
    outdir: Path,
    plots: bool,
    final_outdir: Path | None = None,
) -> dict[str, Any]:
    """Write all files in outdir and record the eventual run directory in metadata."""
    outdir = Path(outdir)
    cfg = SimConfig(
        n=n,
        months=months,
        seed=seed,
        outdir=final_outdir or outdir,
        event_hazard_scale=event_hazard_scale,
        coefficient_mode=coefficient_mode,  # type: ignore[arg-type]
        coefficient_seed=coefficient_seed,
    )
    cohort, trajectories, paths = run_simulation(cfg, outdir, plots=plots)
    chart_data = {}
    if plots:
        chart_data = {name: frame[["month", "latent_risk"]].copy() for name, frame in trajectories.items()}
    events = cohort["future_cancer_transition_event"]
    return {
        "outdir": outdir,
        "outputs": [path.name for path in paths.values()],
        "config": {"n": n, "months": months, "seed": seed},
        "cohort": cohort,
        "trajectories": chart_data,
        "summary": {
            "n_rows": len(cohort),
            "n_columns": len(cohort.columns),
            "events": int(events.sum()),
            "event_rate": float(events.mean()),
            "mean_future_event_probability": float(cohort["future_event_probability"].mean()),
            "mean_final_latent_risk": float(cohort["state_final_latent_risk"].mean()),
        },
    }


def train_and_evaluate(
    *,
    cohort: pd.DataFrame,
    outdir: Path,
    seed: int,
    target: str,
    test_size: float,
    plots: bool,
    evaluate: bool,
    full_cohort: bool,
    source: str,
) -> dict[str, Any]:
    """Keep the saved estimator and split indices out of browser session state."""
    trained = run_training(
        cohort,
        outdir,
        seed=seed,
        target=target,
        test_size=test_size,
        plots=plots,
        evaluate=evaluate,
        full_cohort=full_cohort,
    )
    bundle = trained.bundle
    display = {
        "metrics": trained.metrics,
        "importance": trained.importance,
        "coherence": trained.coherence,
        "bundle": {
            "model_name": bundle["model_name"],
            "feature_set": bundle["feature_set"],
            "target": bundle["target"],
            "n_train": len(bundle["train_index"]),
            "n_test": len(bundle["test_index"]),
        },
        "plots": plots,
    }
    evaluated = trained.evaluation
    outputs = [path.name for path in trained.paths.values()]
    evaluation = None
    if evaluated is not None:
        outputs.extend(path.name for path in evaluated.paths.values())
        evaluation = {
            "full_cohort": evaluated.full_cohort,
            "metrics": evaluated.metrics,
            "calibration": evaluated.calibration,
        }
    return {
        "outdir": Path(outdir),
        "train": display,
        "evaluate": evaluation,
        "source": source,
        "outputs": outputs,
    }


def _demo(
    *,
    n: int,
    months: int,
    seed: int,
    event_hazard_scale: float,
    coefficient_mode: str,
    coefficient_seed: int | None,
    target: str,
    test_size: float,
    outdir: Path,
    plots: bool,
    final_outdir: Path | None = None,
) -> dict[str, Any]:
    sim = _simulate(
        n=n,
        months=months,
        seed=seed,
        event_hazard_scale=event_hazard_scale,
        coefficient_mode=coefficient_mode,
        coefficient_seed=coefficient_seed,
        outdir=outdir,
        plots=plots,
        final_outdir=final_outdir,
    )
    outdir = sim.pop("outdir")
    result = train_and_evaluate(
        cohort=sim.pop("cohort"),
        outdir=outdir,
        seed=seed,
        target=target,
        test_size=test_size,
        plots=plots,
        evaluate=True,
        full_cohort=False,
        source=outdir.name,
    )
    graph_paths = write_theory_graph(outdir)
    outputs = sim.pop("outputs") + result["outputs"] + [path.name for path in graph_paths.values()]
    manifest = {
        "app": "streamlit",
        "package": PROJECT_NAME,
        "package_version": VERSION,
        "synthetic_only": True,
        "steps": ["simulate", "train", "evaluate", "graph"],
        "parameters": {
            "n": n,
            "months": months,
            "seed": seed,
            "event_hazard_scale": event_hazard_scale,
            "coefficient_mode": coefficient_mode,
            "coefficient_seed": coefficient_seed,
            "target": target,
            "test_size": test_size,
            "plots": plots,
        },
        "outputs": sorted(outputs),
    }
    _write_json(outdir / "streamlit_run_manifest.json", manifest)
    return {"outdir": outdir, "simulate": sim, "train": result["train"], "evaluate": result["evaluate"]}
