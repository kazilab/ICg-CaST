"""Compare logistic regression and MB-CNet on three small synthetic cohorts.

Run ``python examples/run_icg_bench.py`` from the package root. The script
appends leaderboard entries and writes results.json in outputs/bench_example.
For the manuscript analysis use the separate Path B study scripts.
"""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from icg_cast import __version__
from icg_cast.benchmark import (
    BenchmarkResult,
    LeaderboardEntry,
    append_entry,
    load_variant,
    run_benchmark,
    score_summary,
    task_intervention_conformity,
    task_latent_recovery,
    task_risk_prediction,
)
from icg_cast.benchmark.identity import benchmark_context
from icg_cast.benchmark.runner import fit_benchmark
from icg_cast.interventions import EXPECTED_DIRECTIONS_PRIOR, INTERVENTIONS


@benchmark_context()
def _run_one(cohort_name: str, seed: int) -> list[BenchmarkResult]:
    variant = load_variant(cohort_name)
    fitted = fit_benchmark(
        cohort_name=cohort_name, variant_name="sign_constrained_augmented",
        n=200, months=24, seed=seed, test_size=0.30,
    )
    X, y = fitted.x_test, fitted.y_test
    # Training rows include state targets for MB-CNet. Give the baseline
    # only the observed columns that will also be available at prediction.
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    baseline.fit(fitted.x_train[X.columns], fitted.y_train)
    notes = f"examples/run_icg_bench.py, n={len(fitted.cohort)}, months={fitted.months}, seed={seed}, test_size={fitted.test_size}"
    mb = fitted.model
    return [
        run_benchmark(
            variant=variant,
            model_name="logistic_l2_baseline",
            package_version=__version__,
            task_outputs={"risk_prediction": task_risk_prediction(baseline, X, y)},
            notes=notes,
        ),
        run_benchmark(
            variant=variant,
            model_name="mb_cnet_sign_constrained_augmented",
            package_version=__version__,
            task_outputs={
                "risk_prediction": task_risk_prediction(mb, X, y),
                "latent_recovery": task_latent_recovery(mb, X, fitted.states_test),
                "intervention_conformity": task_intervention_conformity(
                    mb, X, INTERVENTIONS, EXPECTED_DIRECTIONS_PRIOR,
                ),
            },
            notes=notes,
        ),
    ]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    outdir = repo_root / "outputs" / "bench_example"
    outdir.mkdir(parents=True, exist_ok=True)

    cohorts = ["linear_lowhet", "nonlinear_mixhost", "misspecified_signs"]
    all_results = []
    for cohort in cohorts:
        for seed in (7, 13):
            for result in _run_one(cohort, seed):
                entry = LeaderboardEntry.from_result(result)
                append_entry(entry, str(outdir))
                all_results.append({
                    "cohort": cohort,
                    "seed": seed,
                    "model": result.model_name,
                    "summary": {key: value if isfinite(value) else None for key, value in score_summary(result).items()},
                    "result": result.to_dict(),
                })

    (outdir / "results.json").write_text(
        json.dumps(all_results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"wrote leaderboard -> {outdir / 'leaderboard.csv'}")
    print(f"wrote results -> {outdir / 'results.json'}")
    summary_rows = [
        {
            "cohort": r["cohort"],
            "seed": r["seed"],
            "model": r["model"],
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in r["summary"].items()},
        }
        for r in all_results
    ]
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
