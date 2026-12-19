# ICg-Bench

ICg-Bench evaluates predictions, state recovery, intervention responses and
transfer across synthetic cohorts. The simulator records the states and
outcomes used to score each model. Real-data calibration is covered in
[data sources](data_sources.md) and [calibration](calibration.md).

## Reading the code

Start at [runner.py](../src/icg_cast/benchmark/runner.py) for the Streamlit
and CLI experiment. `fit_benchmark` generates a cohort, splits subjects and
fits MB-CNet. `evaluate_benchmark` scores the held-out subjects using the
registry saved at fit time. It returns a summary, per-state recovery scores
and an intervention table. The CLI and app each evaluate one cohort.
Cross-host transfer requires a separate target cohort.

For custom models, [tasks.py](../src/icg_cast/benchmark/tasks.py) provides
individual scores. Pass the resulting dictionaries to `run_benchmark` to
assemble a `BenchmarkResult`. The caller fits and evaluates the model.

## Frozen coefficients and identity

Benchmark 0.1.0 ships with its own coefficient snapshot in
`icg_cast/data/benchmarks/coefficient_cards_0.1.0.yaml`. The loader checks its
file SHA-256 and scientific coefficient digest before use. Its values and
signs are those of upstream `fdb27ec`; only the obsolete planning-note citation
was replaced with pointers to the coefficient documentation and theory.
This editorial repair changes the file hash, while the scientific digest
remains `8dbfe526aa843df30dd2a81987b40c6316333970940c568f0faf00511d1a5db7`.
The six existing regression fixtures still define the generator and outcome
behavior, and the reference oracle remains version 1.0. Changing those
scientific definitions requires a new benchmark version and fixture.

`generate` and the six named generators use the frozen snapshot
by default. Editing the live biology registry or setting
`ICG_CAST_COEFFICIENTS_PATH` does not change the default benchmark. An explicit
`use_registry(...)` context remains available for sensitivity and calibration
experiments; it changes the effective coefficient digest in the run identity
and sets `matches_pinned_coefficients` to false when values or signs differ.
Derived caches are cleared when entering and leaving a registry context.

```python
from icg_cast.benchmark import generate
from icg_cast.benchmark.identity import benchmark_identity, frozen_registry
from icg_cast.coefficients import use_registry

# The frozen benchmark, independent of live biology defaults.
cohort, _ = generate("linear_lowhet", n=80, months=12, seed=7)

# An explicitly perturbed experiment, not the unchanged benchmark snapshot.
edited = frozen_registry().replace_card("dynamics.latent_risk.intercept", default_value=-6.5)
with use_registry(edited):
    changed, _ = generate("linear_lowhet", n=80, months=12, seed=7)
    identity = benchmark_identity("linear_lowhet").to_dict()
    assert not identity["matches_pinned_coefficients"]
```

For custom experiments keep generation, fitting and `run_benchmark` inside
the same override context. Source metadata gives the actual file path and
hash for the frozen snapshot. In-memory registries have no guaranteed source
file, so both file fields are null. Save the registry alongside the results
to reproduce a sensitivity run. The scientific digest identifies its values
and signs.

## DGP variants

Use `icg-cast bench list` to see the variants in [dgp.py](../src/icg_cast/benchmark/dgp.py).
The 12-character hash identifies the registered configuration. The metadata
shown by `bench info` lists 400 subjects and 36 months. Both `generate` and
`bench run` default to 1,200 subjects and 72 months. Size, horizon and seed
overrides leave the configuration hash unchanged. Replay a run using its
actual settings.

| Variant | Description |
| --- | --- |
| `linear_lowhet` | Linear KCC→state coupling, low host heterogeneity, discrete archetypes, full multi-omics observability. The easy baseline. |
| `nonlinear_mixhost` | Non-linear coupling, continuous KCC mixtures, high host heterogeneity. Stresses latent recovery. |
| `partial_observability` | Same as `nonlinear_mixhost`, with each transcriptomic and epigenomic value independently masked with probability 0.30. |
| `nonlinear_obs` | Linear KCC→state coupling with a non-linear, multiplicatively-interacting observation operator. Stresses stage-1 latent recovery while keeping stage-2 simple. |
| `misspecified_signs` | Starts with `linear_lowhet` and reverses the epigenetic-age term in the risk equation. |
| `misspecified_signs_v2` | Reverses both the epigenetic-age and immune-clearance terms. |

In benchmark 0.1.0, both sign-flip variants adjust the intercept to match
the baseline mean event probability. They recompute final risk, cumulative
hazard and outcomes. The sampled event counts can differ. The representative
trajectories and `state_auc_latent_risk` retain the original baseline values. Use the
relabeled cohort columns when evaluating these variants.

`register_variant` in `dgp.py` registers metadata. The CLI and Streamlit
offer only cohorts with an implementation in `generators.py` for execution.

## Four scored tasks

Prediction and transfer require `predict_proba`. State recovery requires
`predict_bottleneck`. For conformity, the model must implement
`predict_proba`, `intervene` and `clear_interventions`.

### `task_risk_prediction`

Returns `auroc`, `auprc` (average precision), `brier`, `mean_proba` and
`event_rate` on held-out subjects. The Brier score uses the original
probabilities, including exact zeros and ones.

### `task_latent_recovery`

Compares the model's predicted states with the states saved by the simulator.
Returns one `r2__<state>` score per shared state plus `r2_mean` and
`n_states`. A model can achieve high AUROC while recovering the underlying
states poorly.

### `task_intervention_conformity`

The CLI and workbench apply the seven edits in
[interventions.py](../src/icg_cast/interventions.py) to predicted states.
Each edit multiplies one or more states by a fixed factor. The
[shared scoring rule](../src/icg_cast/conformity.py) checks the mean
change in predicted probability over all test subjects. A scored edit
passes when the change has the expected sign and an absolute magnitude
at least as large as the threshold. The default threshold of 0.005
corresponds to half a percentage point over the chosen prediction horizon.

Conformity is the fraction of scored edits that pass. A zero response
always fails a directional test. Expected direction zero excludes the
edit from that score's denominator. A score with no eligible edits is
undefined.

The CLI and workbench report four sets of expected directions.

- `prior_conformity` uses the structural prior.
- `dgp_conformity` uses the cohort's equation signs, including the reversals
  for the two sign-flip variants.
- `oracle_conformity` uses the frozen reference equation on the true states.
- `biology_conformity` uses the selected registry's equation on those states.

In the intervention CSV, `scored` refers to the structural prior. For each
other score, include rows whose corresponding `expected_direction_*` is
nonzero and take the mean of the matching `passes_*` column. A false pass
flag alone cannot distinguish an unscored edit from a failed test.

These measures describe model responses. The optional Python
[bootstrap](../src/icg_cast/benchmark/conformity_bootstrap.py) resamples
test subjects within one fitted run and reports the full-sample point and
95% percentile interval for prior and DGP conformity. It keeps the fitted
model and threshold fixed. The CLI and app report point estimates. For a direct
comparison of the two equations' risk values, use
`compute_oracle_biology_disagreement` in
[oracle_audit.py](../src/icg_cast/benchmark/oracle_audit.py). It requires
complete state columns. A prior draw is shared by the cohort. Constant
risks and single-subject inputs have undefined correlation (JSON `null`).

For direct calls to the frozen [v1.0 oracle](../src/icg_cast/oracle/reference_risk_oracle.py),
pass a table with one finite column per required state, or a mapping of
state names to scalars or equal-length vectors. Keep metadata out of the
mapping because a vector can determine the batch size. Put all values in
the table when using a DataFrame. The oracle ignores keyword overrides
for DataFrames and is independent of the active coefficient registry.

A fixed threshold depends on the probability scale. The standard
[MB-CNet variants](bottleneck.md#architecture) use different calibration
procedures, which can affect the number of qualifying responses. The
historical `tolerant_conformity` helper illustrates why crediting small
responses regardless of direction can reward a model for staying silent.

### `task_cross_host_generalization`

Source vs. target AUROC under a host-susceptibility distribution shift.
Returns `auroc_source`, `auroc_target`, `transfer_gap = auroc_source -
auroc_target`. Re-fitting is forbidden by the task contract.

## Scoring and the leaderboard

Aggregation is implemented in
[src/icg_cast/benchmark/scoring.py](../src/icg_cast/benchmark/scoring.py)
and [src/icg_cast/benchmark/leaderboard.py](../src/icg_cast/benchmark/leaderboard.py).

Each `BenchmarkResult` is a single `(variant, model, package_version)` row.
`score_summary` reports five headline numbers. The optional `composite`
averages the finite values among AUROC, mean recovery R² and conformity.
Compare the individual task scores when models cover different tasks.

Leaderboard schema **0.2** stores a timestamp, variant name and 12-character
configuration hash, model name, package version, scores and notes. Five fields
record provenance — `benchmark_version`, `coefficient_digest`,
`oracle_version`, `benchmark_identity_hash` and `conformity_rule`.
Schema 0.1 files migrate with unavailable identity fields marked unrecorded.
Missing scores are `null` in JSON. Flat task exports include the recorded
identity in columns prefixed with `identity__`.

Use one writer at a time. `LeaderboardEntry.from_result` requires the recorded
benchmark identity for the same variant. `append_entry` checks that the CSV and JSON histories
agree before updating them. `write_leaderboard` replaces the history.
For replay, also retain the seed, cohort size, time horizon, data split,
response threshold, model settings, source version and any custom registry.

## CLI

```bash
icg-cast bench list                                                # registered variants and hashes
icg-cast bench info misspecified_signs                             # inspect one variant, prints flipped signs
icg-cast bench run --cohort linear_lowhet --variant v0_1 --seed 7  # one (cohort, variant, seed) experiment
icg-cast bench audit --cohort linear_lowhet --variant sign_constrained --seed 7
```

To save the summary and the seven intervention rows from one run, use
a new pair of output filenames in an existing directory.

```bash
icg-cast bench run --cohort misspecified_signs --variant sign_constrained \
  --n 300 --months 24 --seed 7 --test-size 0.30 --responsive-threshold 0.005 \
  --write-intervention-csv interventions.csv > summary.json
```

The CLI JSON includes the run configuration, benchmark identity, source
metadata and timings. The browser's `benchmark_summary.json` omits those
blocks but retains the horizon and threshold. Save the browser settings
with the download, including the test fraction. The browser also exports
the cohort, `bottleneck_recovery.csv` and `intervention_conformity.csv`.

The legacy sweep and plot commands point to the study-specific scripts.

## Example script

[examples/run_icg_bench.py](../examples/run_icg_bench.py) runs a tiny
end-to-end benchmark on three variants and writes a small leaderboard.

```bash
python examples/run_icg_bench.py
```

It uses 200 subjects, 24 months and seeds 7 and 13. Each run replaces
`outputs/bench_example/results.json` with twelve results for two models and
three cohorts. It appends those entries to `leaderboard.csv` and
`leaderboard.json` in the same folder. The MB-CNet intervention score in
this example uses the **prior** directions, including on the sign-flip
cohort. Manuscript analyses use separate Path B scripts in the study workspace.

## Submission

To add a result to the leaderboard, run the benchmark on one or more variants
and write the resulting `LeaderboardEntry` objects via
`benchmark.leaderboard.append_entry(entry, outdir)`. Entries are intended to
be reviewed via PR so the model name, package version, variant hash, and
notes can all be inspected before merge.

The benchmark is **synthetic by construction**; entries should not be
interpreted as carcinogenicity classifications or as predictions about real
human cohorts. See
[docs/ethics_and_limitations.md](ethics_and_limitations.md).
