"""Command-line interface for ICg-CaST.

This entry point exposes the core simulator, graph exporter, and ICg-Bench DGP
variants. It is intentionally argparse-only (no click / typer) to keep the
dependency footprint minimal.

Subcommands::

    icg-cast simulate --n 1200 --months 72 --seed 7 --outdir outputs/demo
    icg-cast train --cohort outputs/demo/synthetic_icg_cohort.csv --outdir outputs/demo
    icg-cast evaluate --cohort outputs/demo/synthetic_icg_cohort.csv --model outputs/demo/model_bundle.joblib
    icg-cast graph --outdir outputs/demo
    icg-cast make-demo --outdir outputs/demo
    icg-cast bench list                    # list registered DGP variants
    icg-cast bench info <variant>          # describe a single variant
    icg-cast bench run                     # run one (cohort, variant, seed) experiment
        --cohort linear_lowhet
        --variant sign_constrained_augmented
        --seed 7
        --n 1200 --months 72
    icg-cast bench audit                   # relax one stage-2 sign at a time; CSV optional
        --cohort linear_lowhet --variant sign_constrained --seed 7
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd

from ._branding import BENCH_NAME, CLI_NAME, COHORT_FILENAME, PROJECT_NAME
from .benchmark import dgp as _dgp
from .benchmark import list_generator_names
from .benchmark.identity import benchmark_context, benchmark_identity
from .benchmark.runner import FittedBenchmark, evaluate_benchmark, fit_benchmark
from .benchmark.runner import _omics_feature_columns as _omics_feature_columns
from .bottleneck import make_bottleneck_variant as _make_variant  # noqa: F401 - compatibility with older scripts
from .calibration import load_calibration_bundle
from .coefficients import EVIDENCE_LEVELS
from .coefficients import registry as _coeff_registry
from .config import SimConfig
from .graph import write_theory_graph
from .interventions import (
    EXPECTED_DIRECTIONS_DGP_OVERRIDES,
    EXPECTED_DIRECTIONS_PRIOR,
    INTERVENTIONS,
    dgp_directions,
    risk_function_directions,
)
from .io import ensure_dir
from .simulator import simulate_cohort
from .workflows.baselines import run_evaluation, run_training
from .workflows.calibration import run_calibration
from .workflows.simulation import run_simulation

# Backwards-compatible private aliases. Prefer importing the public names from
# ``icg_cast.interventions`` directly in new code.
_INTERVENTIONS = INTERVENTIONS
_EXPECTED_DIRECTIONS_PRIOR = EXPECTED_DIRECTIONS_PRIOR
_EXPECTED_DIRECTIONS_DGP_OVERRIDES = EXPECTED_DIRECTIONS_DGP_OVERRIDES
_dgp_directions = dgp_directions
_risk_function_directions = risk_function_directions


def _parse_csv_list(arg: str | None) -> list[str] | None:
    if arg is None:
        return None
    return [s.strip() for s in arg.split(",") if s.strip()]


def _report_files(paths: dict[str, Path]) -> None:
    for label, path in paths.items():
        print(f"wrote {label} -> {path}")


def _simulation_config(args: argparse.Namespace, outdir: Path) -> SimConfig:
    return SimConfig(
        n=args.n,
        months=args.months,
        seed=args.seed,
        outdir=outdir,
        event_hazard_scale=args.event_hazard_scale,
        coefficient_mode=args.coefficient_mode,
        coefficient_seed=args.coefficient_seed,
        simulator_backend=args.simulator_backend,
    )


def _cmd_simulate(args: argparse.Namespace) -> int:
    outdir = args.outdir
    calibration = load_calibration_bundle(args.calibration) if args.calibration is not None else None
    _, _, paths = run_simulation(
        _simulation_config(args, outdir), outdir, plots=not args.no_plots, calibration=calibration
    )
    _report_files(paths)
    return 0


def _cmd_graph(args: argparse.Namespace) -> int:
    calibration = (
        load_calibration_bundle(args.calibration)
        if getattr(args, "calibration", None) is not None
        else None
    )
    written = write_theory_graph(args.outdir, calibration=calibration)
    for fmt, path in written.items():
        print(f"wrote {fmt} -> {path}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    bundle, coefficient_summary, paths = run_calibration(
        output_dir=args.outdir,
        apply_coefficients=args.apply_coefficients,
        cosmic_path=args.cosmic,
        cosmic_signature_columns=_parse_csv_list(args.cosmic_signatures),
        cosmic_name_map=_parse_kv_pairs(args.cosmic_name_map),
        lincs_path=args.lincs,
        lincs_metadata_path=args.lincs_metadata,
        lincs_module_map=args.lincs_module_map,
        lincs_perturbagen_column=args.lincs_perturbagen_column,
        lincs_gene_column=args.lincs_gene_column,
        lincs_score_column=args.lincs_score_column,
        toxcast_path=args.toxcast,
        toxcast_mapping=args.toxcast_mapping,
        toxcast_chemical_column=args.toxcast_chemical_column,
        toxcast_assay_column=args.toxcast_assay_column,
        toxcast_hitcall_column=args.toxcast_hitcall_column,
        aopwiki_path=args.aopwiki,
        aopdb_path=args.aopdb,
        aopdb_table=args.aopdb_table,
    )
    summary = {
        "calibration_sources": sorted(bundle.provenance),
        "signature_profiles": list((bundle.signature_profiles or {}).keys()),
        "archetype_kcc": list((bundle.archetype_kcc or {}).keys()),
        "transcript_module_priors_rows": len(bundle.transcript_module_priors or []),
        "graph_edges": len(bundle.graph_edges or []),
        "graph_nodes_with_attributes": len(bundle.graph_node_attributes or {}),
        "coefficient_updates": None if coefficient_summary is None else {
            "n_updates": coefficient_summary["n_updates"],
            "e1_e3_before": coefficient_summary["e1_e3_before"],
            "e1_e3_after": coefficient_summary["e1_e3_after"],
            "evidence_upgrade_count": coefficient_summary["evidence_upgrade_count"],
        },
    }
    print(json.dumps(summary, indent=2))
    _report_files(paths)
    return 0


def _parse_kv_pairs(arg: str | None) -> dict[str, str] | None:
    if arg is None:
        return None
    out: dict[str, str] = {}
    for item in arg.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"expected key=value pairs, got {item!r}")
        key, value = (part.strip() for part in item.split("=", 1))
        if not key or not value:
            raise ValueError("COSMIC name map requires a non-empty column and signature name")
        if key in out:
            raise ValueError(f"duplicate COSMIC name map entry for {key!r}")
        out[key] = value
    return out


def _cmd_coeffs_list(args: argparse.Namespace) -> int:
    """List coefficient cards (optionally filtered by evidence level / prefix)."""
    r = _coeff_registry()
    cards = r.filter(evidence_level=args.evidence, prefix=args.prefix)
    rows: list[dict[str, object]] = []
    for c in cards:
        rows.append(
            {
                "name": c.name,
                "evidence": c.evidence_level,
                "default_value": (
                    list(c.default_value) if isinstance(c.default_value, tuple) else c.default_value
                ),
                "units": c.units,
                "prior_distribution": c.prior_distribution,
                "prior_params": dict(c.prior_params),
                "source": c.source,
            }
        )
    if args.json:
        print(json.dumps(rows, indent=2, allow_nan=False))
    elif not rows:
        print("(no coefficient cards match the filter)")
        return 0
    else:
        df = pd.DataFrame(rows)
        with pd.option_context("display.max_rows", None, "display.max_colwidth", 80):
            print(df.to_string(index=False))
    print(
        f"\nshowing {len(rows)}/{len(r)} cards"
        + (f"  filter: evidence={args.evidence!r}" if args.evidence else "")
        + (f"  prefix={args.prefix!r}" if args.prefix else ""),
        file=sys.stderr,
    )
    return 0


def _cmd_coeffs_audit(args: argparse.Namespace) -> int:
    """Print a per-evidence-level summary of the coefficient registry."""
    r = _coeff_registry()
    rows = []
    for level in EVIDENCE_LEVELS:
        cards = r.filter(evidence_level=level)
        rows.append({"evidence": level, "n_cards": len(cards)})
    total = len(r)
    rows.append({"evidence": "total", "n_cards": total})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nregistry schema_version: {r.schema_version}", file=sys.stderr)
    return 0


def _cmd_coeffs_sensitivity(args: argparse.Namespace) -> int:
    """Run the coefficient sensitivity audit."""
    from icg_cast.audit.coefficient_sensitivity import run_coefficient_sensitivity_audit

    cfg = SimConfig(
        n=args.n,
        months=args.months,
        seed=args.seed,
        outdir=args.outdir,
    )
    try:
        table = run_coefficient_sensitivity_audit(
            simulate_cohort,
            cfg,
            coefficients_to_test=_parse_csv_list(args.coefficients),
            output_dir=args.outdir,
            n_samples=args.n,
        )
    except ValueError as exc:
        print(f"coeffs sensitivity: {exc}", file=sys.stderr)
        return 2
    _report_files({
        "sensitivity rows": args.outdir / "coefficient_sensitivity.csv",
        "sensitivity heatmap": args.outdir / "coefficient_sensitivity_heatmap.png",
        "coefficient flags": args.outdir / "coefficient_flags.csv",
    })
    print(f"audited {table['coefficient'].nunique()} coefficients")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    trained = run_training(
        pd.read_csv(args.cohort), args.outdir,
        seed=args.seed, target=args.target, test_size=args.test_size, plots=not args.no_plots,
    )
    _report_files(trained.paths)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    result = run_evaluation(
        pd.read_csv(args.cohort), joblib.load(args.model), args.outdir,
        full_cohort=args.full_cohort,
    )
    _report_files(result.paths)
    return 0


def _cmd_make_demo(args: argparse.Namespace) -> int:
    """Run the same steps as the separate CLI commands, with a single model fit."""
    outdir = ensure_dir(args.outdir, fallback_prefix="icg-cast-demo-")
    print("[make-demo] simulate")
    _, _, simulation_paths = run_simulation(
        _simulation_config(args, outdir), outdir, plots=not args.no_plots
    )
    _report_files(simulation_paths)
    print("[make-demo] train")
    # Read the exported CSV just as a separate 'train' invocation would.
    trained = run_training(
        pd.read_csv(simulation_paths["cohort"]), outdir, seed=args.seed, target=args.target,
        test_size=args.test_size, plots=not args.no_plots, evaluate=True,
    )
    _report_files(trained.paths)
    print("[make-demo] evaluate")
    assert trained.evaluation is not None
    _report_files(trained.evaluation.paths)
    print("[make-demo] graph")
    graph_paths = write_theory_graph(outdir)
    _report_files(graph_paths)
    outputs = [simulation_paths, trained.paths, trained.evaluation.paths, graph_paths]
    steps = ["simulate", "train", "evaluate", "graph"]
    if not args.no_plots:
        steps.append("plots")
    manifest = {
        "command": f"{CLI_NAME} make-demo",
        "synthetic_only": True,
        "steps": steps,
        "parameters": {
            "n": args.n,
            "months": args.months,
            "seed": args.seed,
            "event_hazard_scale": args.event_hazard_scale,
            "coefficient_mode": args.coefficient_mode,
            "coefficient_seed": args.coefficient_seed,
            "simulator_backend": args.simulator_backend,
            "target": args.target,
            "test_size": args.test_size,
            "plots": not args.no_plots,
        },
        "outputs": {path.name: str(path) for files in outputs for path in files.values()},
    }
    manifest_path = outdir / "demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[make-demo] wrote manifest -> {manifest_path}")
    return 0


# ----------------------------------------------------------------------
# bench list / info
# ----------------------------------------------------------------------


def _cmd_bench_list(_args: argparse.Namespace) -> int:
    rows: list[dict[str, object]] = []
    for name in _dgp.list_variants():
        v = _dgp.load_variant(name)
        rows.append({
            "name": v.name,
            "coupling": v.coupling,
            "archetype_mode": v.archetype_mode,
            "host_heterogeneity": v.host_heterogeneity,
            "observability": v.observability,
            "hash": v.hash(),
        })
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


@benchmark_context()
def _cmd_bench_info(args: argparse.Namespace) -> int:
    v = _dgp.load_variant(args.name)
    print(json.dumps(asdict(v), indent=2))
    print()
    print(f"variant config hash (sha256, first 12): {v.hash()}")
    identity = benchmark_identity(v)
    print("benchmark identity:")
    for key, value in identity.to_dict().items():
        print(f"  {key:<28} {value}")
    print("DGP-expected intervention directions (vs prior):")
    directions = dgp_directions(v.name)
    for k, prior in EXPECTED_DIRECTIONS_PRIOR.items():
        dgp_v = directions[k]
        flag = "  (flipped vs prior)" if dgp_v != prior else ""
        print(f"  {k:<36} prior={prior:+d}  dgp={dgp_v:+d}{flag}")
    return 0


# ----------------------------------------------------------------------
# bench run (single experiment)
# ----------------------------------------------------------------------


def _fit_benchmark(args: argparse.Namespace) -> FittedBenchmark:
    return fit_benchmark(
        cohort_name=args.cohort,
        variant_name=args.variant,
        seed=args.seed,
        n=args.n,
        months=args.months,
        test_size=args.test_size,
    )


def _cmd_bench_run(args: argparse.Namespace) -> int:
    summary, _, intervention = evaluate_benchmark(
        _fit_benchmark(args), responsive_threshold=args.responsive_threshold
    )
    print(json.dumps(summary, indent=2))
    if args.write_intervention_csv is not None:
        intervention.to_csv(args.write_intervention_csv, index=False)
        print(f"wrote intervention CSV -> {args.write_intervention_csv}", file=sys.stderr)
    return 0


@benchmark_context()
def _cmd_bench_audit(args: argparse.Namespace) -> int:
    from .audit import prior_sensitivity

    if args.variant not in ("sign_constrained", "sign_constrained_augmented"):
        print("audit requires --variant sign_constrained or sign_constrained_augmented", file=sys.stderr)
        return 2

    fitted = _fit_benchmark(args)
    table = prior_sensitivity(
        fitted.model,
        fitted.x_train,
        fitted.y_train,
        fitted.x_test,
        fitted.y_test,
        INTERVENTIONS,
        dgp_directions(args.cohort),
        responsive_threshold=args.responsive_threshold,
    )
    if args.out is not None:
        table.to_csv(args.out, index=False)
        print(f"wrote {args.out}", file=sys.stderr)
    print(table.to_string(index=False))
    return 0


def _cmd_legacy_study(args: argparse.Namespace) -> int:
    print(
        f"This legacy source-checkout command moved to the local study workspace. "
        f"Run `python scripts/{args.study_script}` from the study workspace.",
        file=sys.stderr,
    )
    return 2


# ----------------------------------------------------------------------
# parser
# ----------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=CLI_NAME, description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sim = sub.add_parser("simulate", help=f"generate a synthetic {PROJECT_NAME} cohort")
    p_sim.add_argument("--n", type=int, default=1200, help="number of synthetic subjects")
    p_sim.add_argument("--months", type=int, default=72, help="number of simulated months")
    p_sim.add_argument("--seed", type=int, default=7, help="random seed")
    p_sim.add_argument("--event-hazard-scale", type=float, default=0.020)
    p_sim.add_argument(
        "--coefficient-mode",
        choices=["point", "prior_sample"],
        default="point",
        help="use registry point values or one seedable prior sample per cohort",
    )
    p_sim.add_argument(
        "--coefficient-seed",
        type=int,
        default=None,
        help="seed for --coefficient-mode prior_sample (defaults to --seed)",
    )
    p_sim.add_argument(
        "--simulator-backend",
        choices=["python", "vectorized"],
        default="python",
        help="state-recurrence backend; vectorized is faster for large cohorts",
    )
    p_sim.add_argument("--outdir", type=Path, default=Path("outputs/demo"))
    p_sim.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help=f"path to a calibration bundle JSON from `{CLI_NAME} calibrate`",
    )
    p_sim.add_argument("--no-plots", action="store_true", help="skip example_state_trajectories.png")
    p_sim.set_defaults(func=_cmd_simulate)

    p_train = sub.add_parser("train", help="train baseline models on a synthetic cohort")
    p_train.add_argument("--cohort", type=Path, required=True, help=f"path to {COHORT_FILENAME}")
    p_train.add_argument("--outdir", type=Path, default=Path("outputs/demo"))
    p_train.add_argument("--seed", type=int, default=7)
    p_train.add_argument("--target", default="future_cancer_transition_event")
    p_train.add_argument("--test-size", type=float, default=0.30)
    p_train.add_argument("--no-plots", action="store_true", help="skip modality_auc.png")
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("evaluate", help="evaluate a saved model bundle on a cohort")
    p_eval.add_argument("--cohort", type=Path, required=True, help=f"path to {COHORT_FILENAME}")
    p_eval.add_argument("--model", type=Path, required=True, help="path to model_bundle.joblib")
    p_eval.add_argument("--outdir", type=Path, default=Path("outputs/demo"))
    p_eval.add_argument("--full-cohort", action="store_true", help="evaluate on all rows instead of held-out rows")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_graph = sub.add_parser("graph", help="export the default theory graph")
    p_graph.add_argument("--outdir", type=Path, default=Path("outputs/demo"))
    p_graph.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="path to a calibration bundle JSON that enriches the theory graph",
    )
    p_graph.set_defaults(func=_cmd_graph)

    p_cal = sub.add_parser(
        "calibrate",
        help="build a calibration bundle from local COSMIC / LINCS / ToxCast / AOP files",
    )
    p_cal.add_argument("--outdir", type=Path, default=Path("outputs/calibration"))
    p_cal.add_argument("--cosmic", type=Path, default=None, help="local 96-channel COSMIC SBS matrix")
    p_cal.add_argument(
        "--cosmic-signatures",
        type=str,
        default=None,
        help="comma-separated subset of COSMIC signature columns to load",
    )
    p_cal.add_argument(
        "--cosmic-name-map",
        type=str,
        default=None,
        help="rename pairs in the form 'SBS4=SBS4_like,SBS24=SBS24_like'",
    )
    p_cal.add_argument("--lincs", type=Path, default=None, help="local LINCS gene-level table")
    p_cal.add_argument("--lincs-metadata", type=Path, default=None)
    p_cal.add_argument(
        "--lincs-module-map",
        type=Path,
        default=None,
        help="CSV/TSV mapping gene -> transcriptomic module (required if --lincs given)",
    )
    p_cal.add_argument("--lincs-perturbagen-column", default="perturbagen")
    p_cal.add_argument("--lincs-gene-column", default="gene")
    p_cal.add_argument("--lincs-score-column", default="score")
    p_cal.add_argument("--toxcast", type=Path, default=None, help="local ToxCast summary table")
    p_cal.add_argument(
        "--toxcast-mapping",
        type=Path,
        default=None,
        help="CSV/TSV assay -> KCC mapping (required if --toxcast given)",
    )
    p_cal.add_argument("--toxcast-chemical-column", default="chemical_id")
    p_cal.add_argument("--toxcast-assay-column", default="assay")
    p_cal.add_argument("--toxcast-hitcall-column", default="hit_call")
    p_cal.add_argument("--aopwiki", type=Path, default=None, help="local AOP-Wiki edge-list export")
    p_cal.add_argument("--aopdb", type=Path, default=None, help="local AOP-DB node-attribute export")
    p_cal.add_argument("--aopdb-table", type=str, default=None)
    p_cal.add_argument(
        "--apply-coefficients",
        action="store_true",
        help="write calibrated_coefficients.yaml with evidence-level upgrades",
    )
    p_cal.set_defaults(func=_cmd_calibrate)

    coeffs = sub.add_parser(
        "coeffs",
        help="inspect the coefficient registry",
    )
    csub = coeffs.add_subparsers(dest="coeffs_cmd", required=True)
    p_coeffs_list = csub.add_parser("list", help="list coefficient cards")
    p_coeffs_list.add_argument(
        "--evidence",
        choices=list(EVIDENCE_LEVELS),
        default=None,
        help="filter to one evidence level (e.g. E5 for unsourced)",
    )
    p_coeffs_list.add_argument(
        "--prefix",
        default=None,
        help="filter to coefficient names with this dotted prefix",
    )
    p_coeffs_list.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    p_coeffs_list.set_defaults(func=_cmd_coeffs_list)
    p_coeffs_audit = csub.add_parser(
        "audit",
        help="summarise the registry by evidence level",
    )
    p_coeffs_audit.set_defaults(func=_cmd_coeffs_audit)
    p_coeffs_sensitivity = csub.add_parser(
        "sensitivity",
        help="run the 0.5x/1x/2x coefficient sensitivity audit",
    )
    p_coeffs_sensitivity.add_argument("--outdir", type=Path, default=Path("outputs/audit"))
    p_coeffs_sensitivity.add_argument("--n", type=int, default=120)
    p_coeffs_sensitivity.add_argument("--months", type=int, default=24)
    p_coeffs_sensitivity.add_argument("--seed", type=int, default=7)
    p_coeffs_sensitivity.add_argument(
        "--coefficients",
        type=str,
        default=None,
        help="comma-separated numeric coefficient names (default: all numeric cards)",
    )
    p_coeffs_sensitivity.set_defaults(func=_cmd_coeffs_sensitivity)

    p_demo = sub.add_parser("make-demo", help="run simulate, train, evaluate, graph, and demo plots")
    p_demo.add_argument("--n", type=int, default=120, help="number of synthetic subjects")
    p_demo.add_argument("--months", type=int, default=72, help="number of simulated months")
    p_demo.add_argument("--seed", type=int, default=7, help="random seed")
    p_demo.add_argument("--event-hazard-scale", type=float, default=0.020)
    p_demo.add_argument(
        "--coefficient-mode",
        choices=["point", "prior_sample"],
        default="point",
        help="use registry point values or one seedable prior sample per cohort",
    )
    p_demo.add_argument(
        "--coefficient-seed",
        type=int,
        default=None,
        help="seed for --coefficient-mode prior_sample (defaults to --seed)",
    )
    p_demo.add_argument(
        "--simulator-backend",
        choices=["python", "vectorized"],
        default="python",
        help="state-recurrence backend; vectorized is faster for large cohorts",
    )
    p_demo.add_argument("--outdir", type=Path, default=Path("outputs/demo"))
    p_demo.add_argument("--target", default="future_cancer_transition_event")
    p_demo.add_argument("--test-size", type=float, default=0.30)
    p_demo.add_argument("--no-plots", action="store_true", help="skip PNG plots")
    p_demo.set_defaults(func=_cmd_make_demo)

    bench = sub.add_parser("bench", help=f"{BENCH_NAME} benchmark commands")
    bsub = bench.add_subparsers(dest="bench_cmd", required=True)

    p_list = bsub.add_parser("list", help="list registered DGP variants")
    p_list.set_defaults(func=_cmd_bench_list)

    p_info = bsub.add_parser("info", help="describe a single DGP variant")
    p_info.add_argument("name", choices=_dgp.list_variants())
    p_info.set_defaults(func=_cmd_bench_info)

    p_run = bsub.add_parser("run", help="run one (cohort, variant, seed) experiment")
    p_run.add_argument("--cohort", required=True, choices=list_generator_names())
    p_run.add_argument("--variant", required=True,
                       choices=["v0_1", "sign_constrained", "sign_constrained_augmented"])
    p_run.add_argument("--seed", type=int, default=7)
    p_run.add_argument("--n", type=int, default=1200)
    p_run.add_argument("--months", type=int, default=72)
    p_run.add_argument("--test-size", type=float, default=0.30)
    p_run.add_argument("--responsive-threshold", type=float, default=0.005)
    p_run.add_argument("--write-intervention-csv", type=Path, default=None)
    p_run.set_defaults(func=_cmd_bench_run)

    p_sweep = bsub.add_parser(
        "sweep", help="legacy study sweep (see the local study workspace)"
    )
    p_sweep.add_argument("--outdir", type=Path, default=None)
    p_sweep.set_defaults(func=_cmd_legacy_study, study_script="bottleneck_proof_of_concept.py")

    p_plots = bsub.add_parser(
        "plots", help="legacy figure builder (see the local study workspace)"
    )
    p_plots.add_argument("--inputdir", type=Path, default=None)
    p_plots.add_argument("--outdir", type=Path, default=None)
    p_plots.set_defaults(func=_cmd_legacy_study, study_script="render_manuscript_plots.py")

    p_audit = bsub.add_parser(
        "audit",
        help="per-bottleneck prior-sensitivity audit (relax one sign at a time on stage 2)",
    )
    p_audit.add_argument("--cohort", required=True, choices=list_generator_names())
    p_audit.add_argument(
        "--variant", required=True,
        choices=["sign_constrained", "sign_constrained_augmented"],
    )
    p_audit.add_argument("--seed", type=int, default=7)
    p_audit.add_argument("--n", type=int, default=1200)
    p_audit.add_argument("--months", type=int, default=72)
    p_audit.add_argument("--test-size", type=float, default=0.30)
    p_audit.add_argument("--responsive-threshold", type=float, default=0.005)
    p_audit.add_argument("--out", type=Path, default=None)
    p_audit.set_defaults(func=_cmd_bench_audit)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
