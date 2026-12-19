# Validation

ICg-CaST separates predictive performance from mechanistic coherence.
AUROC on a synthetic cohort measures prediction under the simulator's
assumptions. Biological validation requires independent evidence.

The [validation package](../src/icg_cast/validation/__init__.py) groups
three families of checks.

```python
from icg_cast.validation import (
    biological_coherence_score,
    calibration_curve,
    expected_calibration_error,
    human_relevance_transfer_index,
    pathway_attribution_consistency,
)
```

## Predictive Metrics

Training reports model comparisons. Evaluation adds calibration diagnostics
for the saved model. The exported metrics include the following.

- ROC AUC.
- Average precision.
- Brier score.
- Event rate.
- Mean predicted risk.
- Calibration bins and expected calibration error.

These diagnostics compare predicted probabilities with observed synthetic
events. [Calibration from local inputs](calibration.md) is a separate
workflow that changes simulator inputs or graph attributes.

In Python, `icg_cast.validation.calibration_metrics(y, proba, n_bins=10)`
returns the full table. Two helpers use the same bins.

- `expected_calibration_error(y, proba, n_bins=10)` returns the ECE scalar.
- `calibration_curve(y, proba, n_bins=10)` returns
  `(mean_predicted, observed_fraction, counts)` arrays for reliability plots.

Use a positive integer bin count and supply one finite probability between
zero and one per binary label. Calibration accepts single-class labels.
ROC AUC requires both classes. Empty bins have zero observations and
undefined rates. A probability of exactly one falls in the final bin.
The last row of `calibration_metrics.csv` is a summary. For each bin, ECE
weights the absolute difference between its mean prediction and observed
event rate by the fraction of all subjects in that bin. For example, if
two equally sized bins have absolute differences of 0.02 and 0.10, the
ECE is 0.06.

## Mechanistic Checks

Counterfactual tests measure whether a model responds in the expected
direction when a feature changes. A model can predict well and still fail
a directionality test. The biological-coherence score measures the fraction
of directional tests that match.

```text
correct_direction_count / tested_intervention_count
```

Use `-1`, `0` or `1` for the expected and observed directions. An expected
direction of zero leaves the row unscored. An observed zero on a directional
test counts as a mismatch. When no rows are scored, coherence is undefined.
Weighted scores require finite, nonnegative weights and are undefined when
the total weight is zero.

In baseline reports, the observed direction is the sign of the mean
change in prediction. Effect weighting uses the absolute value of this
signed mean. For two subjects with changes of +0.10 and −0.10, the
mean change is zero and so is the effect weight. The mean individual
magnitude is still 0.10. The [benchmark](benchmark.md) applies a separate
minimum response threshold to edits of predicted states.

The [intervention dictionary](../materials/intervention_dictionary.csv)
lists seven baseline checks and seven benchmark edits. Five names occur in
both panels. For shared names, `modified_features` lists the baseline
columns and `implementation_note` identifies the predicted states edited
by ICg-Bench. Directions describe the default prior. The benchmark also
reports directions under each cohort's generating equation.

The following functions in `validation.biological_coherence` support reporting.

- `biological_coherence_score(counterfactual_table)` returns the scalar
  directly.
- `biological_coherence_summary(counterfactual_table)` returns counts and
  unweighted, effect-weighted, severity-weighted and combined scores.
- `pathway_attribution_consistency(importance, pathway_map)` aggregates
  finite per-feature values by pathway. It sums signed importance first,
  clips negative pathway totals to zero, then divides by the sum of clipped
  totals. Shares are undefined when that sum is zero.

For intervention behaviour inside the bottleneck model (imposed signs, and
whether the model actually responds), see
[docs/bottleneck.md](bottleneck.md) and the
`task_intervention_conformity` task in
[docs/benchmark.md](benchmark.md).

## Cross-Species Human Relevance

[`human_relevance_transfer_index`](../src/icg_cast/validation/cross_species.py)
computes the Human Relevance Transfer Index (HRTI) from key-event counts.

```text
HRTI = conserved_human_KE_activation
      / (conserved_human_KE_activation + rodent_specific_KE_activation)
```

It takes an explicit table with `key_event`, `conservation`,
`human_activation`, and `rodent_activation` columns and returns an
`HRTIResult` with the score, contributing counts, and a reason for each row.
Each row counts separately. The caller supplies the conservation labels.
An activation at or above the threshold (default 0.5) counts as active.

| Conservation label | Activation needed | Contribution |
| --- | --- | --- |
| `conserved` | Human | An active human event adds one to the numerator and denominator of each score. |
| `conserved` with inactive human event | Rodent | An active rodent event adds one only to the denominator of `coverage_adjusted_score`. |
| `rodent_specific` | Rodent | An active rodent event adds one to both denominators. |
| Any other label | None | The reason is recorded and the row is skipped. |

The threshold and each activation needed for the decision must be finite.
A missing measurement cannot establish inactivity. Each score is undefined
when its own denominator is zero. Neither score estimates human risk.

## Simulator Sanity Checks

Internal consistency checks should focus on synthetic-world expectations:

- Inert controls should usually have lower risk than active archetypes.
- Genotoxic archetypes should elevate DNA-damage and mutational features.
- ROS archetypes should elevate oxidative and inflammatory features.
- Receptor-mediated archetypes should elevate proliferative modules.
- Immunosuppressive archetypes should reduce clearance-related features.

These are checks on the simulator assumptions, not real-world claims.

## External Validation

Real-data validation is future work and requires local files, provenance,
appropriate permissions, and domain review. Human genomic data can be
identifying. Controlled-access datasets require the proper approvals before any
analysis.
