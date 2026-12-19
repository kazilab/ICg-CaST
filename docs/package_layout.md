# Finding your way around the package

All paths below start in `src/icg_cast/`. To follow a browser run, start at
`streamlit_app.main` and follow the selected tab. To follow the equivalent
command, start at `cli.main`. Both interfaces call the same scientific code.

## Follow one result

| Question | Start here | What to check |
| --- | --- | --- |
| Which files belong to a visitor? | `app/session.py`, `app/downloads.py` | Run names, staging, retention and downloads |
| How do settings become a cohort? | `workflows/simulation.py`, `config.py`, `simulator.py` | Configuration, calibration, seed and monthly state updates |
| How do states become measurements? | `omics.py`, `signatures.py` | Observed features and mutation contexts |
| How is the saved model chosen? | `models.py`, `workflows/baselines.py` | Train/test positions, feature sets, model choice, evaluation and model card |
| Where do validation scores come from? | `validation/calibration.py`, `validation/biological_coherence.py`, `validation/cross_species.py` | Shared metric tables in `models.py`, pathway totals and cross-species counts |
| Which risk equation defines the reference? | `oracle/reference_risk_oracle.py` | The fixed v1.0 equation. Changes to active coefficients belong in the registry. |
| How are changes in predicted risk measured? | `interventions.py`, `counterfactuals.py`, `conformity.py` | Perturbations, signed changes, magnitudes and expected directions |
| Where does the benchmark run? | `benchmark/runner.py`, `bottleneck.py` | Generator, split, time horizon, fitted states and shared intervention predictions |
| Where are time-to-event outcomes calculated? | `survival.py` | Earliest threshold crossing, censoring and restricted mean survival time |
| Where are results displayed and exported? | `app/results.py`, `plotting.py`, `io.py`, `graph.py` | Interactive views, static figures, cohort files, metadata and graph exports |

The browser adapters in `app/workflows.py` and `app/benchmark.py` keep the
data needed to draw results. The fitted estimator and full split indices are
in `model_bundle.joblib`. For a model-card check, match **both** the saved
model name and the feature set to a row of `model_metrics.csv`. The table
ranks all candidates, while selection is within `multiomics_plus_qAOP`.

## What belongs in each folder

| Folder | Responsibility |
| --- | --- |
| `app/` | Browser sessions, downloads, charts and adapters for the shared workflows |
| `workflows/` | Simulation and baseline exports shared by the app and CLI, plus calibration exports for the CLI and Python callers |
| `benchmark/` | Registered cohorts, experiment runner, benchmark identity, scoring and uncertainty |
| `coefficients/` | Registry and prior sampling in `registry.py` and `priors.py` |
| `calibration/` | Bundle construction in `pipeline.py`, source-specific transformations and coefficient updates |
| `data_sources/` | [Local file readers](data_sources.md) for five calibration inputs and three standalone Python imports |
| `data/` | Packaged coefficient cards, fixed benchmark snapshot, review records, handbook and browser styles |
| `oracle/` | [Frozen benchmark reference](benchmark.md#frozen-coefficients-and-identity) independent of active coefficients |
| `biology/` | [Final-state risk](coefficients.md#final-state-risk) using active or sampled coefficients |
| `audit/` | Coefficient reviews and sensitivity analyses |
| `validation/` | [Predictive calibration, biological coherence and cross-species reporting](validation.md) |

## Packaged resources

The eight files in `data/` ship with the application. External input tables
belong outside this folder.

| Resource under `data/` | Used by |
| --- | --- |
| `coefficient_cards.yaml` | The default [coefficient registry](coefficients.md) |
| `benchmarks/coefficient_cards_0.1.0.yaml` | [Benchmark identity](benchmark.md#frozen-coefficients-and-identity) checks and reproducible benchmark runs |
| `coefficient_review.csv` | The review audit, which checks decisions against the recorded registry hash |
| `workbench.css` | The Streamlit interface |
| `handbook/handbook.md` and `handbook/figures/study_design.png` | The Handbook tab, documentation and handbook build |
| `handbook/ICg-CaST_handbook.html` and `handbook/ICg-CaST_handbook.pdf` | Downloads from the Handbook tab |

Keep the benchmark snapshot separate even when its bytes match the default
registry. The default may change independently. A change to the registry
also requires checking which version the review record covers.

## Compatibility and older experiments

The public names exported by `__init__.py`, the `python -m icg_cast` launcher
in `__main__.py`, and the CLI entry point have distinct roles. Preserve import
paths for saved Python models. Older study runs may also record a digest of
all installed Python sources. Resume those runs with their original package
and environment, or use a fresh output directory for a changed installation.

For notebooks that used experimental modules, use these supported paths.

| Task | Current interface |
| --- | --- |
| Simulate a cohort with sampled priors | `icg_cast.simulate_cohort` with `SimConfig(coefficient_mode="prior_sample")` |
| Draw a vector of scalar coefficients | `sample_coefficient_vector` or `sample_correlated_coefficients` from `icg_cast.coefficients` |
| Build and save a calibration bundle | [Calibration workflow](calibration.md) in `icg_cast.workflows.calibration` |
| Compare intervention directions | `icg-cast bench run` or the Benchmark tab |
| Compare the two risk functions directly | `compute_oracle_biology_disagreement` in `icg_cast.benchmark.oracle_audit` |

The binary simulated event and the continuous reference risk serve different
purposes. A model's AUROC against simulated events measures prediction.
Agreement with the oracle on intervention directions measures conformity.
