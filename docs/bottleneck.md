# Mechanism-Bottleneck Causal Networks (MB-CNet)

MB-CNet predicts a synthetic event in two stages. First it estimates
nine final mechanistic states from observed features. Then it predicts the
event probability from those estimated states. This separation lets you edit
a state after the first stage and measure the change in predicted risk.
The response describes the fitted model. It cannot establish how an exposure
or treatment would affect a subject.

See the [model implementation](../src/icg_cast/bottleneck.py) and the
[user handbook](handbook.md).

## Architecture

```text
stage 1     observed features → predicted qAOP states
stage 2     predicted states  → event probability
```

The default bottleneck units are the nine `state_final_*` qAOP states
(`DEFAULT_BOTTLENECK_UNITS` in `bottleneck.py`):

```text
state_final_DNA_adducts
state_final_ROS
state_final_inflammation
state_final_epigenetic_age
state_final_proliferation
state_final_mutation_rate
state_final_clone_fraction
state_final_driver_count_proxy
state_final_immune_clearance
```

The [benchmark runner](../src/icg_cast/benchmark/runner.py) uses dose, KCCs,
host factors, transcriptomic and epigenomic features, signature activities
and total mutation count as predictors. It supplies simulated states as
training targets. The risk equation uses eight of the nine states directly.
Mutation rate acts through driver accumulation in the simulator.

When fitting your own model, pass the target states as `S` or include them
in `X`. Keep rows in the same order across `X`, `S` and `y`. Stage 1 excludes
the named bottleneck units even when `feature_columns` lists them. Select
the observed predictors explicitly to keep outcome-derived columns out.

The default stage-1 pipeline wraps a `RandomForestRegressor` in
`MultiOutputRegressor`. A custom `stage1_estimator` must predict all the
requested units. For example, each unit can have its own gradient booster.

```python
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from icg_cast.bottleneck import MechanismBottleneckClassifier

model = MechanismBottleneckClassifier(
    stage1_estimator=MultiOutputRegressor(HistGradientBoostingRegressor()),
)
```

The default stage-1 pipeline imputes missing feature values with
`SimpleImputer(strategy="mean", keep_empty_features=True, add_indicator=True)`.
Columns with missing values during fitting get indicators so the regressor
can identify masked entries. After fitting, call `model.missingness_report()`
to inspect per-feature missing fractions by modality.

### Stage 2 and calibration

Stage 2 trains on the first stage's predictions for the training subjects.
The CLI and browser use the following variants.

| Variant | Stage 2 | Probability calibration |
| --- | --- | --- |
| `v0_1` | `calibrated_logistic`, an unconstrained logistic regression | Three-fold isotonic calibration |
| `sign_constrained` | Standardised logistic regression with bounds on coefficient signs | No separate calibration step |
| `sign_constrained_augmented` | Same constraints plus weighted synthetic training rows | No separate calibration step |

The separate study protocol uses shared cross-fitted Platt calibration.
The standard package commands use the settings above. A fixed response
threshold can therefore give different results under the two protocols.

For augmentation, the package edits predicted states using the seven
benchmark interventions. It draws synthetic labels using the frozen v1.0
reference oracle and the chosen horizon. This gives the model additional
information about the assumed equation, including signs that conflict
with the two misspecified cohorts.

The default augmenter approximates cumulative hazard as
`-augment_months * log(1 - p)` using the final monthly probability `p`.
If probabilities rise over time, this overestimates cumulative hazard.
The package warns about this approximation. Use these augmented runs for
directional checks and treat Brier scores and calibration errors with
caution. For an explicit trajectory-based calculation, the Python class
accepts `augment_cumulative_risk_fn` in place of `augment_latent_risk_fn`.

### What the sign constraints guarantee

The sign-constrained models use SciPy's bounded optimiser. They derive
the default signs from coefficient-card `effect_direction` values, falling
back to the coefficient sign when the metadata is absent. Sign zero leaves
a coefficient unconstrained.

For a constrained state, the fitted coefficient can have the specified sign
or be zero. If all edited states move in directions with the same implied
effect, the prediction must move in that direction or stay unchanged.
A contrary sign in the synthetic cohort cannot reverse that model
constraint. Examine the response magnitude and use `icg-cast bench audit`
to see what changes when one constraint is relaxed. A small or zero
response alone does not establish that the constraint binds.

## Do-operations on bottleneck units

Use the shared runner for a complete example with the same split as the CLI.
For your own data, `make_bottleneck_variant` in `icg_cast.bottleneck` accepts
feature and bottleneck column lists and the prediction horizon in months.

```python
from icg_cast.benchmark.runner import fit_benchmark

fitted = fit_benchmark(
    cohort_name="misspecified_signs",
    variant_name="sign_constrained",
    n=300,
    months=24,
    seed=7,
    test_size=0.30,
)
model = fitted.model
base = model.predict_proba(fitted.x_test)[:, 1]
model.intervene(unit="state_final_DNA_adducts", scale=0.5)
try:
    after = model.predict_proba(fitted.x_test)[:, 1]
    print("Mean probability change", (after - base).mean())
finally:
    model.clear_interventions()
```

This custom edit halves the predicted final DNA-adduct value after stage 1.
The standard DNA-repair rescue uses a multiplier of 0.55. The benchmark
applies fixed multipliers without clipping. The Python interface can also
add a shift after scaling. Edits persist until cleared. They do not update
a subject's trajectory.

[`task_intervention_conformity`](../src/icg_cast/benchmark/tasks.py)
compares responses with the expected directions supplied by the caller.
The benchmark runner reports [four sets of directions](benchmark.md#four-scored-tasks).

## Survival outcomes

[src/icg_cast/survival.py](../src/icg_cast/survival.py) supplies the
time-to-threshold variant of the outcome:

- `time_to_event(trajectory, column="latent_risk", threshold=0.5, horizon=None)`
  returns `(month, event_observed, reason)`. The first crossing uses the
  earliest recorded `month`, or one-based row positions if that column is absent.
- `add_survival_columns(cohort, trajectories, horizon, threshold=0.5)` appends
  `time_to_high_risk_threshold`, `event_observed`, and `time_to_event_reason`.
  Use `SimConfig(retain_trajectories=True)` so the simulator returns a
  trajectory for every `sample_id`. The default examples cover only a
  subset of subjects.
- `survival_table(cohort, group_col, horizon)` counts crossings through the
  reporting horizon, including the final month. An event-free trajectory
  that ends earlier is truncated. Follow-up through the horizon without a
  crossing is administratively censored.
- `restricted_mean_survival(times, events, horizon)` — RMST via the
  step-function Kaplan-Meier integral. No `lifelines` dependency.
- `counterfactual_rmst_difference(model, cohort, intervention, horizon)`
  estimates `RMST(after) - RMST(before)` with a subject-level bootstrap
  confidence interval. It requires a monthly panel with `sample_id` and `month`.

The simulator samples `future_cancer_transition_event` from cumulative
hazard. A threshold crossing measures a different outcome. Adding survival
columns leaves the simulated binary event unchanged.

## Evaluation criteria

Compare predictive performance, state recovery and intervention responses
separately. The benchmark intervention table records `passes_prior`,
`passes_dgp`, `passes_oracle` and `passes_biology` using the
[fixed response rule](benchmark.md#four-scored-tasks). The
`failed_directionality_test` column belongs to the separate
[baseline counterfactual checks](cli.md#train).

## CLI usage

```bash
# train one cohort/variant/seed
icg-cast bench run --cohort linear_lowhet --variant sign_constrained_augmented --seed 7

# Measure the change in AUROC and conformity after relaxing each sign
icg-cast bench audit --cohort linear_lowhet --variant sign_constrained --seed 7
```

The sign audit reuses the fitted first stage. It prepares the second-stage
training rows, labels and any augmentation weights once, then refits the
same estimator with one sign relaxed at a time. This keeps the original
model and any active interventions intact. For a Python call, supply the
original training rows in their original order.

See also [docs/benchmark.md](benchmark.md) for the ICg-Bench scoring tasks
that MB-CNet is the reference participant for.
