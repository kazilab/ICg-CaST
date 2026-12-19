# ICg-CaST user handbook

**ICg-CaST 0.1.0rc2 · ICg-Bench 0.1.0 · 18 December 2026**

For a first run in the browser, start with section 5. For a reproducible
command-line example, follow sections 2 and 3. Section 4 explains how to
interpret the scores. All examples use synthetic data.

## 1. Choose a workflow

ICg-CaST stands for Integrated Carcinogenomics Causal State Theory. The
simulator gives each synthetic subject an exposure and host characteristics.
It follows changes in nine states over time. These states generate both
molecular measurements and a probability of a simulated transition event.

![How ICg-CaST works. The baseline and benchmark workflows share a cohort format. Benchmark generates its own subjects.](figures/study_design.png)

**To compare predictors**, run **Demo**. To choose the cohort first, use
**Simulate** and then **Train/Evaluate**. Compare models across feature sets,
inspect the saved model and check how its predictions change after feature edits.

**To test a mechanistic assumption**, open **Benchmark**. ICg-Bench generates
a fresh cohort, fits a mechanism-bottleneck model (MB-CNet) and scores
prediction, recovery of the simulated states and responses to state edits.

**Scope.** These experiments test software and modelling assumptions.
They cannot establish a person's risk, a chemical's safety or a treatment effect.

## 2. Installation

If you have access to a hosted app, skip installation and go to section 5.
For local work, use Python 3.10 or later in a dedicated environment. Open a
terminal in the package folder containing `pyproject.toml` and `streamlit_app.py`.

For the command line and Python API, run the following.

```bash
python -m pip install -e .
icg-cast --help
```

For the browser app, install the app extra and start Streamlit. This also
installs the command line. Open the local URL printed by Streamlit.

```bash
python -m pip install -e ".[app]"
python -m streamlit run streamlit_app.py
```

If the shell cannot find `icg-cast`, try `python -m icg_cast --help` with
the same Python interpreter. The Python import name uses an underscore.

## 3. Run a baseline demo

```bash
icg-cast make-demo --n 120 --months 72 --seed 7 --outdir outputs/demo
```

Open `outputs/demo/demo_manifest.json`. It lists the settings and files
from this run. The demo simulates 120 subjects, trains baseline classifiers,
evaluates the selected model and exports the theory graph. Add `--no-plots`
to omit the PNG files. Use a fresh output directory to keep runs separate.

**Generate a cohort without training.** This example writes a CSV and
simulation metadata. It skips the trajectory plot.

```bash
icg-cast simulate --n 120 --months 72 --no-plots --outdir outputs/sim
```

**Work in Python.** This produces data in memory. Change the seed to
draw another cohort. Keep it fixed to compare settings on repeat runs.

```python
from icg_cast import SimConfig, simulate_cohort

cfg = SimConfig(n=120, months=72, seed=7)
cohort, trajectories = simulate_cohort(cfg)
print(cohort["future_cancer_transition_event"].value_counts())
```

### 3.1 Read the demo results

Start with `synthetic_icg_cohort.csv`. Each row represents one subject.
`future_event_probability` is the simulator's probability over the chosen
horizon. `future_cancer_transition_event` is the sampled binary label.
The model learns to predict that label. Both columns are excluded from
the predictor inputs.

**Which model was saved?** The demo compares logistic regression,
random forest and extra trees across eight feature sets. It chooses the
highest test AUROC within `multiomics_plus_qAOP`, which includes
simulated states as well as molecular and other features. The first row
of the overall ranking can belong to a different feature set.

| File | What to check |
| ----------------- | ----------------------- |
| `model_card.md` | Read the selected model name and feature set. Match both in `model_metrics.csv`. |
| `evaluation_model_card.md` | Check which rows were evaluated before quoting a score from `evaluation_metrics.csv`. |
| `calibration_metrics.csv` | Compare observed and predicted rates in each bin. The last row gives expected calibration error. |
| `permutation_importance.csv` | Inspect how much AUROC falls when a feature is shuffled. Correlated features can share information. |
| `counterfactual_tests.csv` | Inspect each signed change. `biological_coherence.csv` summarizes agreement with expected directions. |

**Which subjects were evaluated?** With the default 30% test fraction,
84 of the 120 subjects are used for fitting and 36 for model selection.
The default evaluation reuses those 36. It does not provide an independent
estimate after model selection. A full-cohort evaluation also includes the
84 fitting subjects.

**Keep the original row order.** The saved `model_bundle.joblib` contains
row positions. A reordered CSV can pass the position checks while referring
to different subjects. Keep the original CSV and bundle together. Only load
bundles from trusted sources.

### 3.2 Interpret prediction and calibration

**AUROC** measures how often the model ranks a subject with an event
above one without an event, with half credit for ties. **Average precision**
summarizes precision across recall levels. Read it alongside the event rate,
especially when events are rare. Higher values are better for both metrics.

**Brier score** averages the squared difference between each predicted
probability and its binary outcome. Lower is better. A model can rank
subjects well and still systematically overestimate their probabilities.

**Calibration example.** Suppose a bin contains 20 of 100 subjects.
Their average prediction is 0.30 and four have an event. The observed
rate is 4/20 = 0.20. The gap is 0.10, so this bin contributes
(20/100) × 0.10 = 0.02 to expected calibration error (ECE). Sum these
weighted absolute gaps over nonempty bins. Empty bins have zero subjects
and undefined rates. Small bins give noisy estimates.

**Check the response as well as the score.** Baseline counterfactual
tests edit specified input columns. A predicted change in the expected
direction counts as a match. A zero change on a directional test is a
miss. A test with no expected direction is excluded. The summary reports
the match fraction and weighted versions. If no rows are scored, the
fraction is undefined.

Use `mean_signed_risk_change` for the direction of the average response.
Use `mean_risk_change_magnitude` for the average size of individual
changes. Equal increases and decreases can cancel in the first measure
while the second stays positive. The older `mean_absolute_risk_change`
column holds a signed value for compatibility.

The baseline check and the ICg-Bench test in section 4.5 use different
edits and scoring rules. Keep their results separate.

### 3.3 Optional validation in Python

The `icg_cast.validation` module also summarizes pathway importance and
cross-species inputs. These analyses need additional information from you.

**Pathway attribution.** Supply a mapping from feature names to pathways.
The function sums signed importance within each pathway, clips negative
totals to zero and computes shares. Unmapped features form a separate
group. If every total is zero or negative, the shares are undefined.

**Human Relevance Transfer Index (HRTI).** Supply a table of key events,
conservation labels and activations. For example, three conserved events
active in humans and two rodent-specific events active in rodents give
3/5 = 0.60. One additional conserved event active only in rodents leaves
that score unchanged but lowers the coverage-adjusted score to 3/6 = 0.50.
Missing measurements cannot establish inactivity. This ratio describes
your input table and cannot predict human risk.

## 4. How ICg-Bench works

### 4.1 From exposure to a simulated outcome

1. An exposure archetype supplies ten key characteristics of carcinogens
   (KCCs). The simulator varies their values, dose and five host factors.
2. Monthly updates track DNA adducts, reactive oxygen species (ROS),
   inflammation, epigenetic age, proliferation, mutation rate, a driver-count
   proxy, clone fraction and immune clearance. Immune clearance stays
   constant within a subject.
3. The state history supplies molecular readouts including transcript and
   epigenetic modules, mutational signatures and mutation burden.
   A separate calculation uses the monthly states to generate the outcome.

For ordinary simulation, each month's latent value `p` contributes
`-log(1 - p)` to cumulative hazard `H`. The event probability over the
chosen horizon is `1 - exp(-scale × H)`. The defaults are 72 months and
a scale of 0.020. A random draw then determines the binary event. A
subject's final latent value alone does not determine that event.

### 4.2 Choose a benchmark cohort

| Cohort | What it tests |
| --------------- | ------------------------- |
| `linear_lowhet` | Linear coupling, discrete archetypes and low host variation. Start here. |
| `nonlinear_mixhost` | Nonlinear coupling, mixed exposures and higher host variation. |
| `partial_observability` | The mixture setting with 30% masking probability per transcript and epigenetic value. |
| `nonlinear_obs` | Nonlinear molecular readouts on top of linear coupling. |
| `misspecified_signs` | Reversal of the epigenetic term in the outcome equation. |
| `misspecified_signs_v2` | Reversal of both epigenetic and immune terms. |

The reversal cohorts reuse the baseline predictors at matched settings
and adjust the intercept to preserve mean event probability. Their saved
example trajectories and `state_auc_latent_risk` still describe the
baseline. Use the regenerated outcomes for the reversal comparison.

### 4.3 Compare the three models

MB-CNet predicts a synthetic event in two stages. The first stage fits a
random forest for each of the nine final states. It learns from dose,
KCCs, host factors, molecular readouts and mutation counts. During training
it can see the simulator's true states as targets. For a test subject it
estimates those states from the observed features.

The second stage predicts the event from the nine estimated states.
Compare variants on the same cohort, seed, split, horizon and response
threshold.

- **Unconstrained** (`v0_1`) learns the signs of the logistic coefficients
  from the data. It uses three-fold isotonic probability calibration.
- **Sign-constrained** (`sign_constrained`) fits logistic regression with
  bounds on the signs of selected coefficients.
- **Sign-constrained augmented** (`sign_constrained_augmented`) also
  trains on weighted rows whose labels use the frozen reference equation.
  This gives the model additional information about the assumed mechanism.

The constrained variants have no separate probability calibration step.
The augmented model approximates cumulative hazard by extending the final
monthly value across the entire horizon. When monthly values rise, this
can overestimate hazard. Treat its probability calibration and Brier
scores with caution.

### 4.4 What an intervention changes

Each benchmark edit multiplies one or more **predicted states** after
stage one. For example, the epigenetic memory reset multiplies predicted
epigenetic age by 0.45. The fitted second stage then predicts risk again
for the same subjects. Other states are held fixed. No monthly trajectory
is replayed.

| Benchmark edit | Change to predicted state |
| ----------------- | ----------------------- |
| DNA repair rescue | DNA adducts × 0.55 |
| ROS and inflammation blockade | ROS and inflammation each × 0.50 |
| Epigenetic memory reset | Epigenetic age × 0.45 |
| Proliferation suppression | Proliferation × 0.50 |
| Immune surveillance restore | Immune clearance × 1.50 |
| Repair inhibition | DNA adducts × 1.80 |
| Artificial proliferation | Proliferation × 1.80 |

Direct scaling can take a state outside the simulator's usual range.

The separate study protocol uses additional edits, bounded transformations
and shared Platt calibration. Those choices can change the responses.
Use the package settings above when interpreting app and CLI results.

### 4.5 Score an intervention

For each edit, subtract the mean predicted risk before the edit from the
mean after it. A pass requires the expected direction and a magnitude
at least as large as the threshold. The default is **0.005**, or half a
percentage point over the chosen horizon. A zero response never passes.
An edit with no expected direction is excluded for that reference.

The summary reports the fraction of scored edits that pass under each
of four references.

| Reference | Where the expected direction comes from |
| -------- | -------------------------------- |
| Prior | The assumed signs of the model's structural coefficients. |
| DGP | The cohort's data-generating process, including any reversed signs. |
| Oracle | The frozen v1.0 risk equation evaluated on the true states before and after the edit. |
| Biology | The risk equation using the selected coefficients and the same true states. |

**Worked example.** In a local run of the command in section 7, DNA
repair rescue changed mean risk from 0.2104 to 0.2034. The decrease of
about 0.007 exceeded the threshold and matched the expected direction.

The epigenetic reset left mean risk at 0.2104. The prior expected a decrease
and the DGP expected an increase. The response failed both checks. Six
other edits passed both, so each fraction was 6/7, or 0.857. Equal scores
can hide disagreement between the references. Inspect the individual rows.

### 4.6 What the sign constraints guarantee

A constrained coefficient can have the specified sign or be zero. If all
edited terms imply the same direction, the model can move that way or
stay unchanged. Reversing the cohort's sign cannot reverse the bound in
the fitted model. Silence alone does not establish why a model failed.

Use `icg-cast bench audit` on a constrained variant to relax one sign at
a time and refit the second stage. Compare prediction and response changes
separately. Agreement with an imposed sign is a property of the model
and cannot validate the underlying biological assumption.

## 5. The browser app

**Start with Demo.** The **Example cohort** is a preview. Select
**Run demo** to create files, then inspect **Selected model** and expand
**Selected model evaluation**. Use **Download run (.zip)** to keep a copy.

| Tab | What to do |
| ---------- | ------------------------------ |
| **Demo** | Run the complete baseline example, including graph export. |
| **Simulate** | Set the cohort size, months and seed. Choose **Generate cohort**, then **Train on this cohort** to carry it into training. |
| **Train/Evaluate** | Use the simulated cohort or upload a synthetic CSV. Select the target and test fraction, then **Train model**. |
| **Benchmark** | Choose a cohort and MB-CNet variant, check the settings and select **Run benchmark**. This creates a separate cohort. |
| **Outputs** | Select a saved run to preview tables or download the run or individual files. |
| **Handbook** | Search for words within a section. Clear the search to select **Full handbook**. PDF and HTML downloads are available here. |

**Reusing a demo cohort.** Download `synthetic_icg_cohort.csv` and
upload it in **Train/Evaluate**. The direct training shortcut uses the
**Simulate** tab. Leave **Evaluate after training** checked for the
stored split. **Evaluate on full cohort** includes training subjects.

**Keep distinct run names.** The app treats `trial 1` and `trial_1` as
the same name across tabs. A successful run replaces the previous one
under that name. A failed run leaves the previous
completed run intact. Files belong to the current session. Save them
before leaving. Above 128 MiB of uncompressed files, use individual
downloads.

### 5.1 Shared server limits

Defaults allow 5,000 subjects for baseline workflows, 2,000 for Benchmark,
25 MB uploads and two concurrent runs per server process. The app keeps
up to ten runs per session. Later runs may trigger cleanup 24 hours after
the session folder last changed, or earlier under storage pressure.
Viewing a file does not reset this timer. Operators can change the limits.
Upload synthetic data only.

## 6. Command-line reference

Use `icg-cast` followed by the command in the first column. Add `--help`
to see its arguments. The command line uses paths on your computer.

| Command | Purpose |
| --------- | ------------------------------- |
| `simulate` | Write a cohort and settings. Add `--simulator-backend vectorized` for large runs. |
| `train` | Fit baselines from `--cohort` and write the chosen bundle, comparison and diagnostics. |
| `evaluate` | Supply `--cohort` and `--model`. Use a separate `--outdir` for each evaluation scope. |
| `graph` | Export the theory graph as GraphML and a JSON edge list. |
| `make-demo` | Run the baseline workflow with one model fit per candidate. |
| `coeffs` | Use `list`, `audit` or `sensitivity` to inspect assumptions. |
| `calibrate` | Build a simulator or graph input bundle from local files. |
| `bench` | Use `list`, `info`, `run` or `audit` for ICg-Bench. |

## 7. Record a benchmark run

This example fits a constrained model on 300 subjects followed for 24
months. The default test fraction gives 210 training and 90 test subjects.
The backslashes continue one command in Bash. In PowerShell, omit the
backslashes and put the command on one line.

```bash
icg-cast bench run --cohort misspecified_signs \
  --variant sign_constrained --n 300 --months 24 --seed 7 \
  --write-intervention-csv edits.csv > bench.json
```

Keep the command, `bench.json`, `edits.csv` and the software environment
together. The JSON records settings, source and benchmark identities,
metrics and timing. For each edit, compare `mean_risk_change` with its
expected directions and pass flags. The `scored` column refers to the prior.

The browser provides `benchmark_summary.json`, `bottleneck_recovery.csv`,
`intervention_conformity.csv` and a cohort CSV. Record the test fraction
separately. Use the CLI for source identity, benchmark identity and timings.
The browser benchmark defaults to 400 subjects and 36 months. The CLI defaults to
1,200 and 72. Specify both settings when comparing runs.

## 8. Coefficients and calibration

**Which values did the run use?** Ordinary simulation uses the active
coefficient registry. The packaged registry contains 334 cards. Of these,
325 are E5 modelling choices without an empirical source and nine are E4
expert estimates. The bundled risk-equation review still awaits expert
sign-off. An evidence count does not constitute approval.

```bash
icg-cast coeffs audit
icg-cast coeffs list --help
icg-cast bench info misspecified_signs
```

**Test sensitivity.** Add `--coefficient-mode prior_sample` and
`--coefficient-seed 42` to `simulate` to draw one set of coefficients
for the cohort. Hold the subject seed fixed while changing the coefficient
seed. The separate `coeffs sensitivity` command varies coefficients one
at a time using default multipliers of 0.5, 1 and 2.

**Preserve the benchmark reference.** ICg-Bench uses its own frozen
coefficient snapshot by default. The v1.0 reference oracle is also fixed.
Changing ordinary simulator defaults does not change those references.
For a custom registry experiment, save the registry and check the recorded
coefficient digest and `matches_pinned_coefficients`.

**Two meanings of calibration.** Predictive calibration compares predicted
probabilities with observed synthetic event rates (section 3.2). The
`calibrate` command instead builds a bundle from local files. COSMIC,
LINCS and ToxCast inputs can adjust simulator settings. AOP-Wiki and
AOP-DB inputs enrich the theory graph. No external files are needed for
the default demo or benchmark.

Keep `calibration_bundle.json` and `calibration_provenance.json` together.
Supply the bundle with `--calibration` to `simulate` or `graph` as appropriate.
The optional `--apply-coefficients` flag exports a separate coefficient
file. It leaves the installed registry unchanged. Applying both exports
can adjust the same quantity twice.

**Follow the data through the code.** The `data/` directory holds bundled
resources, including the registry and the benchmark snapshot. Local file
readers live in `data_sources/`. Five sources feed the calibration bundle.
CTD, GDC and SigProfiler have separate Python readers. Loading one of
these three files does not change the simulation.

For a local example using mock inputs, run the following from the package
repository.

```bash
python examples/run_calibration.py
```

## 9. Responsible use and limitations

Use ICg-CaST for synthetic methods research, software tests and teaching.
Do not use it to classify chemicals, estimate individual risk, guide
treatment or make regulatory decisions. Supplying local calibration data
does not establish real-world validity.

When reporting results, identify the simulated cohort, assumptions and
selection procedure. The model may have access to information unavailable
in a real setting. Baselines can use simulated states directly. MB-CNet
learns from true state targets, and augmentation supplies reference labels.
Model edits describe fitted predictions and cannot establish causal effects.

## 10. Troubleshooting

**Training reports one class.** Check the target column. Both fitting and
test rows need events and non-events. With few events, try more subjects
or a longer follow-up. Record the change.

**The saved model differs from the top row.** Match both the model name
and feature set in the training card. Model selection is restricted to the
combined feature set, even when another feature set ranks first.

**The browser is busy or a download is unavailable.** Wait for an active
run to finish. For a large run, use the CLI. Download individual files if
the archive exceeds the size limit. An expired session cannot be recovered
through the app.

**The browser port is in use.** Pick another local port.

```bash
python -m streamlit run streamlit_app.py --server.port 8504
```

**Where is the code?** Start with `streamlit_app.py` or `cli.py` under
`src/icg_cast/`. Follow `workflows/baselines.py` for the demo or
`benchmark/runner.py` for ICg-Bench. The package layout guide maps outputs
to the modules that create them.

## 11. Citation, licence and help

Use the repository's `CITATION.cff` and report your package and benchmark
versions. ICg-CaST is distributed under Apache License 2.0.

[Documentation](https://icg-cast.readthedocs.io) · [Source code](https://github.com/kazilab/ICg-CaST) · [Report an issue](https://github.com/kazilab/ICg-CaST/issues)
