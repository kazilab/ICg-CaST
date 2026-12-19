# Theory

ICg-CaST explores an assumption about synthetic exposures. An exposure
profile, dose and host characteristics shape a sequence of mechanistic
states. Those states help generate both the molecular readouts and the
simulated event. A model can learn to predict the event from the readouts
because they share this history.

## How a subject is generated

1. **Exposure and host.** An archetype supplies ten key characteristics
   of carcinogens (KCCs). The simulator varies their values, dose and
   host factors for repair, antioxidant capacity, immune surveillance,
   detoxification and baseline proliferation.
2. **State history.** The quantitative adverse outcome pathway (qAOP)
   model tracks DNA adducts, reactive oxygen species, inflammation,
   epigenetic age, proliferation, mutation rate, clone fraction, a
   driver-count proxy and immune clearance.
3. **Molecular readouts.** Simulated states and exposure information
   contribute to transcript and epigenetic modules, mutational signatures,
   mutation contexts and burden.
4. **Outcome.** The monthly states determine a latent risk trajectory.
   The simulator accumulates hazard over the chosen months, then draws a
   binary event from the resulting probability. See the [outcome equations](simulation.md#reading-the-outcomes).

The molecular readouts and the event are separate outputs. For example,
changing one transcript value in an exported cohort can alter a model's
prediction. It will leave the simulator's recorded event unchanged.

## What the models can see

The [baseline workflow](cli.md#train) compares eight feature sets. Some
include simulated states directly. Endpoint-derived columns and latent risk
summaries are excluded to avoid revealing the outcome through the predictors.

[MB-CNet](bottleneck.md) uses the simulated states as training targets.
At prediction time the model estimates nine states from the observed
features. Its second stage predicts the event from those estimates. A good
event ranking can coexist with poor recovery of a particular state. Check
the individual state scores as well as mean recovery.

## What an edit can establish

The [intervention dictionary](../materials/intervention_dictionary.csv)
distinguishes two experiments. Baselines edit named feature columns and
[score directional agreement](validation.md#mechanistic-checks). ICg-Bench
edits the states predicted by the first stage and checks both direction
and response size. Neither experiment reruns the subject's monthly history.

The [benchmark](benchmark.md) includes two cohorts whose outcome equation
contradicts selected prior signs. They let you ask whether a fitted model
can depart from an incorrect assumption. Agreement with a sign imposed
during fitting cannot independently verify the assumption. See
[ethics and limitations](ethics_and_limitations.md) for reporting guidance.
