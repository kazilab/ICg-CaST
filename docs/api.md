# Python API

Import the main simulation and modeling functions from `icg_cast`. They
return Python objects in memory. Use the [file workflows](#file-workflows)
to write the same outputs as the CLI.

## Simulation

```python
from icg_cast import SimConfig, simulate_cohort

cfg = SimConfig(n=120, months=72, seed=7)
cohort, trajectories = simulate_cohort(cfg)

uncertainty_cfg = SimConfig(
    n=120,
    months=72,
    seed=7,
    coefficient_mode="prior_sample",
    coefficient_seed=42,
)
uncertain_cohort, _ = simulate_cohort(uncertainty_cfg)
```

`simulate_cohort(cfg)` returns a pandas DataFrame and a dictionary of
representative trajectories keyed by archetype. Set `retain_trajectories=True`
in `SimConfig` to retain every trajectory keyed by `sample_id`.
`simulate_state_trajectory` simulates one trajectory and `summarize_trajectory`
returns its final states, time averages and cumulative hazard.

Point mode uses the active registry and records `-1` in the
`coefficient_seed` column. Prior sampling draws one realization for the
whole cohort. The column holds the seed used to reproduce that draw with
the same registry. See [Simulation](simulation.md) for the outcome definitions.

## Signatures

```python
from icg_cast import make_signature_profiles, mutation_context_labels

labels, profiles = make_signature_profiles()
assert labels == mutation_context_labels()
```

The default profiles are synthetic. To supply compatible local COSMIC
profiles, use `make_signature_profiles(calibration=bundle)` with a
[calibration bundle](calibration.md).

## Graph

```python
from icg_cast import build_theory_graph, export_graph

graph = build_theory_graph()
export_graph(graph, "outputs/demo")
```

## Modeling

```python
from icg_cast import train_baselines, evaluate_bundle

metrics, importance, counterfactual, bundle = train_baselines(cohort, seed=7)
eval_metrics, calibration, cf, coherence = evaluate_bundle(cohort, bundle)
```

Use the `cohort` from the simulation example. The feature-set builder
excludes future endpoints and latent-risk summaries. The bundle contains
the model with the highest test AUROC within `multiomics_plus_qAOP`. A
different model may lead the global metrics table.

`evaluate_bundle` uses that same selection split when the saved positions
are present. Keep the original row order. For bundles without a test split,
this lower-level function uses all supplied rows. The CLI and
`run_evaluation` require explicit full-cohort evaluation in that case.

## File workflows

| Module under `icg_cast.workflows` | Function | Result |
| --- | --- | --- |
| `simulation` | `run_simulation(cfg, outdir, plots=False)` | Cohort, trajectories and a dictionary of written paths |
| `baselines` | `run_training` | Metrics, importance, coherence, model bundle, file paths and optional evaluation |
| `baselines` | `run_evaluation(cohort, bundle, outdir, full_cohort=False)` | Evaluation metrics, calibration table, scope and file paths |
| `calibration` | `run_calibration` | Calibration bundle, optional coefficient update summary and file paths |

For example, to save both training and evaluation results in one fit, use
the simulated `cohort` from above.

```python
from icg_cast.workflows.baselines import run_training

trained = run_training(
    cohort, "outputs/baselines", seed=7, target="future_cancer_transition_event",
    test_size=0.30, plots=False, evaluate=True,
)
print(trained.paths["model card"])
print(trained.evaluation.paths["evaluation model card"])
```

For an [ICg-Bench](benchmark.md) experiment, use `fit_benchmark` and
`evaluate_benchmark` from `icg_cast.benchmark.runner`.
`icg_cast.benchmark.run_benchmark` assembles precomputed task results.

## Optional Data Sources

The [local file adapters](data_sources.md) in `icg_cast.data_sources` return a
`DataSourceBundle` containing `data`, `provenance`, and adapter metadata.
For this example, replace the filename with your own 96-channel matrix.

```python
from icg_cast.data_sources import load_cosmic_sbs_matrix

source = load_cosmic_sbs_matrix("local_cosmic_sbs.csv")
print(source.metadata["n_signatures"])
```

Adapters do not download data and do not authorize use of restricted datasets.
