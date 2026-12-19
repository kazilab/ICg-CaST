# Simulation

The synthetic cohort generator lives in `src/icg_cast/simulator.py` and is
configured through `SimConfig`.

## Data-Generating Process

With `coefficient_mode="prior_sample"`, ICg-CaST draws one set of
coefficients for the entire cohort. The simulator then performs the
following steps for each synthetic subject.

1. Samples a chemical archetype from the default or user-provided archetype
   prior.
2. Draws a noisy ten-dimensional KCC vector around the archetype profile.
3. Samples a bounded log-normal dose.
4. Samples host susceptibility factors.
5. Simulates monthly qAOP-like state dynamics for `months` time steps.
6. Summarizes each state by final value and time-normalized area under the
   curve.
7. Generates transcriptomic, epigenomic, and mutational-signature features from
   the states, KCCs, and archetype.
8. Samples the synthetic event label from a probability calculated over
   the full simulated period.

## Reading the outcomes

The simulator converts each monthly `latent_risk` value `p_t` into a
hazard contribution. The default `event_hazard_scale` is 0.020.

```text
state_cumulative_latent_risk = sum over months of -log(1 - p_t)
future_event_probability = 1 - exp(-event_hazard_scale * state_cumulative_latent_risk)
```

`future_cancer_transition_event` is a binary draw from this probability.
Two subjects with the same last-month value can have different event
probabilities because their earlier trajectories differ.

`high_risk_transition_state` answers a different question. It flags subjects
whose **final** latent risk reaches or exceeds the cohort quantile set by
`cohort.high_risk_quantile` (0.72 in the default registry). Baseline feature
sets exclude both labels, the event probability and latent-risk summaries.

`state_auc_*` columns are time averages. For two or more months the
simulator divides the trapezoidal area by the number of intervals
(`months - 1`). For a one-month run it uses that month's value.

## Reproducibility

Every cohort is controlled by `SimConfig.seed`. Coefficient-prior draws are
controlled by `SimConfig.coefficient_seed`, which defaults to `seed` when
omitted. Record the package and dependency versions, simulator backend,
configuration, active coefficient registry and any calibration inputs.
Changing backends can change the order of random draws even with the same seed.

`SimConfig.validate()` checks the subject and month counts, dose parameters,
hazard scale, coefficient mode, simulator backend and archetype weights.
The lower-level `simulate_state_trajectory()` checks KCC vectors, dose, month
count and the active registry's bounds on host susceptibility.

The default dictionary of trajectories contains representative examples
keyed by chemical archetype. Request every subject's trajectory when
computing time to a threshold.

```python
from icg_cast import SimConfig, simulate_cohort, time_to_event

cfg = SimConfig(n=120, months=72, seed=7, retain_trajectories=True)
cohort, trajectories = simulate_cohort(cfg)
first_id = cohort["sample_id"].iloc[0]
month, observed, reason = time_to_event(
    trajectories[first_id], threshold=0.5, horizon=cfg.months
)

uncertain, _ = simulate_cohort(
    SimConfig(
        n=120,
        months=72,
        seed=7,
        coefficient_mode="prior_sample",
        coefficient_seed=42,
    )
)
```

`time_to_event` reports the first month at or above the threshold, or
the censoring month. Its `reason` is `event`, `administrative` or
`truncated`. This threshold crossing is separate from the sampled event.

For large sensitivity sweeps, `SimConfig.simulator_backend="vectorized"` runs
the monthly qAOP recurrence across the cohort with NumPy arrays. The default
`"python"` backend is retained for backward-compatible random streams and
step-by-step inspection.

```python
fast_cohort, _ = simulate_cohort(
    SimConfig(n=10_000, months=72, seed=7, simulator_backend="vectorized")
)
```

## Main Outputs

The default `icg-cast simulate` outputs are listed below.

- `synthetic_icg_cohort.csv`
- `simulation_metadata.json`
- `example_state_trajectories.png` unless plots are disabled

The [data dictionary](../materials/data_dictionary.csv) describes every
default cohort column. A trailing `*` groups fields with the same prefix.

The [CLI](cli.md) writes configuration, trajectory count and the names of
any calibration sources to `simulation_metadata.json`. The trajectory
plot uses retained examples. For the monthly values, use the Python
dictionary returned by `simulate_cohort`.

If the output directory is unwritable, `simulate` reports an error.
`make-demo` warns and uses a temporary directory instead.

## Assumptions

The recurrence equations, weights, archetype KCC vectors, and intervention
expectations are configurable simulation assumptions. Their use in the
simulator provides no evidence of real-world biological validity.
