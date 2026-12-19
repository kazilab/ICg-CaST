# CLI

From a source checkout, install the package in the active environment.

```bash
python -m pip install -e .
icg-cast --help
```

You can also use `python -m icg_cast` in place of `icg-cast`. Run
`icg-cast <command> --help` to see options. Examples with a trailing
backslash use Bash line continuations. In PowerShell, put the command on
one line and omit the backslashes.

## Simulate

```bash
icg-cast simulate --n 1200 --months 72 --seed 7 --outdir outputs/demo
```

This writes `synthetic_icg_cohort.csv`, `simulation_metadata.json` and an
example trajectory plot. Use `--no-plots` to skip the PNG. The
[simulation guide](simulation.md) explains the outcome columns and seeds.

For one draw from the coefficient priors shared by all subjects, use
`prior_sample`.

```bash
icg-cast simulate \
  --n 1200 \
  --months 72 \
  --seed 7 \
  --coefficient-mode prior_sample \
  --coefficient-seed 42 \
  --outdir outputs/demo_uncertainty
```

## Calibrate from local inputs

The [calibration guide](calibration.md) lists the optional sources,
required mapping files and bundle contents. To inspect the available
flags and run a complete example using synthetic files, use a checkout.

```bash
icg-cast calibrate --help
python examples/run_calibration.py
```

`calibrate` writes `calibration_bundle.json` and
`calibration_provenance.json` in the selected output directory. Pass the
bundle path to `simulate --calibration` or `graph --calibration` to use it.
`--apply-coefficients` exports a separate YAML file and leaves the active
registry unchanged.

## Audit coefficients

```bash
icg-cast coeffs audit
icg-cast coeffs list --prefix dynamics.latent_risk
icg-cast coeffs sensitivity --outdir outputs/audit
python -m icg_cast.audit.validate_reviews --flags-file outputs/audit/coefficient_flags.csv
```

By default the audit varies each numeric coefficient at 0.5x, 1x and 2x.
Use `--coefficients dynamics.latent_risk.clone_coupling` for a focused run,
or pass several numeric names separated by commas. An empty selection, an
unknown name or a categorical card stops the command before any files change.

`coefficient_sensitivity.csv` contains all measurements. The heatmap shows
the ten largest changes. The review check uses every `LOAD_BEARING` entry in
`coefficient_flags.csv`, including those outside the heatmap. A focused run
can only check the selected coefficients. A nonzero review exit code means
approval could not be established. For a checksum mismatch, locate the
reviewed registry or arrange expert review of the current version.

## Make Demo

```bash
icg-cast make-demo --n 120 --months 72 --seed 7 --outdir outputs/demo
```

The demo simulates a cohort, reads the saved CSV, trains the baselines,
evaluates the selected model on the same test split, and exports the graph.

It writes `demo_manifest.json` alongside the cohort, metrics, model bundle,
training and evaluation model cards, graph exports, and PNG plots.
With `--no-plots`, the demo skips the PNG files and omits the plotting step
from the manifest. The manifest lists only outputs from this invocation.

`make-demo` accepts the same `--coefficient-mode`, `--coefficient-seed`
and `--simulator-backend` flags as `simulate`. Use a separate output
directory for each run you want to keep. Existing files with the same
names can be replaced, and skipping plots leaves older PNG files in place.

## Train

```bash
icg-cast train \
  --cohort outputs/demo/synthetic_icg_cohort.csv \
  --outdir outputs/demo \
  --seed 7
```

The default target is `future_cancer_transition_event`. Training reserves
30% of rows for the test split and requires both classes in each split.
Use `--target` and `--test-size` to change those settings. The files are
listed below.

- `model_metrics.csv`
- `permutation_importance.csv`
- `counterfactual_tests.csv`
- `biological_coherence.csv`
- `model_bundle.joblib`
- `model_card.md`
- `modality_auc.png` unless plots are disabled

The bundle saves the model with the highest test AUROC within
`multiomics_plus_qAOP` and the train and test positions. The model card
reports this model's scores. The first row in `model_metrics.csv` ranks
highest across all feature sets and may describe a different model.

In the counterfactual tables, `mean_signed_risk_change` and
`median_signed_risk_change` summarize the change in predicted probability.
`mean_risk_change_magnitude` and `median_risk_change_magnitude` summarize the
absolute changes for individual subjects. The older `mean_absolute_risk_change`
and `median_absolute_risk_change` columns retain their original signed values
for compatibility. New analyses should use the explicit names. A
`direction_status` of `no_change` differs from `reversed`. Only a reversal
sets `failed_directionality_test`, while neither counts as a match for a
nonzero expected direction.

## Evaluate

```bash
icg-cast evaluate \
  --cohort outputs/demo/synthetic_icg_cohort.csv \
  --model outputs/demo/model_bundle.joblib \
  --outdir outputs/demo
```

Load only trusted model bundles. By default the command evaluates the
stored test split used for model selection.
**Supply the original cohort in its original row order.** The
command checks for unique, in-range positions. When both splits are present,
they must cover the cohort without overlap. Positions alone cannot detect
reordered rows or a different cohort of the same size. Use `--full-cohort`
to evaluate all supplied rows, including training subjects if present.

The command writes `evaluation_metrics.csv`, `calibration_metrics.csv`,
`evaluation_counterfactual_tests.csv`, `evaluation_biological_coherence.csv`
and `evaluation_model_card.md`. These files can share a folder with the
training artifacts. A later evaluation in the same folder replaces the previous
evaluation, so use separate output folders to keep both evaluation scopes.

## Graph

```bash
icg-cast graph --outdir outputs/demo
```

- `icg_theory_graph.graphml` includes the graph structure and attributes.
  The exporter omits missing attributes and encodes nested metadata as JSON.
- `icg_theory_graph_edges.json` lists source and target pairs.

## Bench

```bash
icg-cast bench list
icg-cast bench info linear_lowhet
icg-cast bench run --cohort linear_lowhet --variant sign_constrained --seed 7 \
  --write-intervention-csv interventions.csv > benchmark_summary.json
icg-cast bench audit --cohort linear_lowhet --variant sign_constrained --seed 7 \
  --out prior_sensitivity.csv
```

`bench run` prints a JSON summary to standard output. The example saves
it alongside the optional per-intervention CSV. Create any parent folders
first. The CLI reports prediction, state recovery and conformity against
four sets of expected directions. The default `--responsive-threshold` is
0.005. See [ICg-Bench](benchmark.md) for the scoring rule.

`bench audit` relaxes one stage-two sign at a time for
`sign_constrained` or `sign_constrained_augmented`. It prints a table and
optionally writes the CSV specified by `--out`. Both commands use the
requested `--months` for generation and the augmented model's horizon.

The legacy `bench sweep` and `bench plots` entries direct users to scripts
in the separate study workspace and exit with status 2.
