# Coefficient registry

The [coefficient registry](../src/icg_cast/coefficients/__init__.py) loads
the default simulator's qAOP dynamics, latent-risk equation, archetype
tables and host distributions from the packaged
[coefficient cards](../src/icg_cast/data/coefficient_cards.yaml).
The [registry tests](../tests/test_coefficient_registry.py) check these
lookups. The [benchmark](benchmark.md#frozen-coefficients-and-identity)
has its own snapshot and the reference oracle has a fixed equation.

## Card schema

This example shows a single bundled card with its inherited defaults filled in.

```yaml
schema_version: "0.2"
cards:
  - name: dynamics.dna_adducts.decay
    default_value: 0.68
    units: "month^-1"
    evidence_level: E5
    prior_distribution: auto
    prior_params: {}
    source: "synthetic starter-kit defaults (docs/coefficients.md; docs/theory.md)"
    notes: "first-order monthly persistence of the DNA-adduct burden between exposures"
    last_reviewed: "2026-05-13"
```

| Field            | Required | Meaning |
|------------------|:--------:|---------|
| `name`           | yes | Unique, non-empty name with no surrounding whitespace. |
| `default_value`  | yes | Finite scalar, non-empty vector of finite numbers, or non-blank string label. |
| `effect_direction` | no | Net direction of effect on downstream risk: `1` harmful/increases risk, `-1` protective/decreases risk, `0` neutral/unknown. Used by MB-CNet sign constraints. |
| `units`          | no  | Free-text units description. |
| `evidence_level` | no  | One of `E1`..`E5`. Default `E5` (no source). |
| `prior_distribution` | no | One of `auto`, `fixed`, `normal`, `lognormal`, `signed_lognormal`, `logit_normal`, or `dirichlet`. Default `auto`. |
| `prior_params` | no | Optional sampler overrides such as `sigma`, `low`, `high`, or `concentration`. |
| `source`         | no  | DOI, dataset name, or `"starter kit"`. |
| `notes`          | no  | Free-text explanation. |
| `last_reviewed`  | no  | ISO date string. |

The YAML file needs a `cards` list. Top-level `defaults` apply to every card
unless the card overrides them. Repeated YAML fields, unknown card fields and
duplicate card names raise errors. Card order determines the order of seeded
prior draws. The starter-kit source label identifies a synthetic assumption.

## Evidence levels

| Level | Meaning |
|-------|---------|
| `E1` | Published quantitative literature value. |
| `E2` | Published qualitative direction or magnitude. |
| `E3` | AOP-Wiki / AOP-DB / KER weight-of-evidence. |
| `E4` | Expert estimate, plausible biological order of magnitude. |
| `E5` | No source ("hand-tuned to produce interesting cohorts"). |

The sensitivity audit flags **every** coefficient with an absolute relative
change greater than 20% on any audited metric. Exactly 20% does not qualify.
Only the heatmap is limited to the ten largest changes. Older flags files
may include only ten qualifying coefficients. For a new review, regenerate
the flags in a fresh directory and keep the original study files intact.

All `LOAD_BEARING` coefficients require expert review. The `requires_action`
column marks those below the E1/E2 evidence standard. A coefficient with
less than 1% movement on every audited metric is a candidate for further
investigation. A single simulation seed cannot establish that it is safe to
remove.

## Coefficient uncertainty

The point value in `default_value` is the center of the card's prior.
Strings and names ending in `.seed`, `.min`, `.max` or `.min_count` stay fixed.
The default spread increases from `E1` to `E5`. For other cards, `auto`
selects a distribution from the point value.

| Point value | Automatic prior |
| --- | --- |
| Scalar strictly between zero and one | Logit-normal |
| Scalar of one or more | Lognormal |
| Negative scalar | Signed lognormal |
| Zero | Normal |
| Non-negative vector summing to one | Dirichlet |
| Other vector within [0, 1] | Logit-normal |
| Other all-positive or all-negative vector | Lognormal or signed lognormal, respectively |
| Remaining mixed vectors | Normal |

A one-element vector uses the scalar rule. Use `sd` for an absolute normal
standard deviation and `sigma` for spread on the log or logit scale. A vector
of standard deviations must match the coefficient shape. The `low` and
`high` bounds apply to signed values on the original scale.

Use point mode to run with the selected registry's default values.

```python
from icg_cast import SimConfig, simulate_cohort

cohort, _ = simulate_cohort(SimConfig(coefficient_mode="point"))
```

Use prior-sample mode to draw one set of coefficients for the whole cohort.

```python
cohort, _ = simulate_cohort(
    SimConfig(coefficient_mode="prior_sample", coefficient_seed=42)
)
```

The resulting cohort includes `coefficient_seed`. Point mode writes `-1`.

## Final-state risk

[`biological_risk_equation`](../src/icg_cast/biology/biological_risk_equation.py)
evaluates the supplied states using the active registry. A prior draw applies
to every row in the call and leaves the active registry unchanged.

```python
from icg_cast import biological_risk_equation

point = biological_risk_equation(cohort)
sampled = biological_risk_equation(cohort, use_priors=True, seed=42)
```

These are final-state risks. The simulator derives `future_event_probability`
from the full trajectory. The benchmark's `reference_risk_oracle` uses fixed
coefficients and requires all eight states.

Pass a DataFrame for one result per row. Pass a mapping or Series for a
record with extra fields. Only recognized state names contribute to the
calculation. Omitted states default to zero. Supplied values must be finite.
For a batch, use one-dimensional vectors of equal length. Scalars and
single-element vectors apply to all subjects.

Named state arguments can override a mapping. When using a DataFrame,
supply all states as columns. Unknown or repeated state keywords raise an
error. Pass a complete record as `biological_risk_equation(record)` so that
metadata stays separate from named state arguments.

## Python API

```python
from icg_cast.coefficients import registry

r = registry()
decay = r.get("dynamics.dna_adducts.decay")          # 0.68
kcc   = r.get_vector("archetypes.pah_tobacco_like.kcc")
sig   = r.get_str("archetypes.pah_tobacco_like.signature")

# Audit: find coefficients with no source
unsourced = r.filter(evidence_level="E5")

# Loading a custom YAML (useful for tests or alternate priors)
from icg_cast.coefficients import load_registry
r2 = load_registry("path/to/custom.yaml")

# Seedable prior draw
from icg_cast.coefficients import sampled_registry
r3 = sampled_registry(seed=42)
```

For a sensitivity analysis, draw several scalar priors from the supplied
names, centers and evidence levels. These three inputs must have equal lengths.

```python
from icg_cast.coefficients import sample_coefficient_vector, sample_correlated_coefficients

names = ["decay", "scale"]
centers = [0.68, 1.2]
levels = ["E4", "E3"]
independent = sample_coefficient_vector(names, centers, levels, seed=42)
paired = sample_correlated_coefficients(names, centers, levels, correlation=0.6, seed=42)
```

Both helpers apply the same automatic priors as `sample_coefficient`.
The common correlation applies to the standard normal draws before the prior
transformations. The resulting coefficients can have a different correlation.
For `n` coefficients with `n >= 2`, the allowable range is `[-1/(n-1), 1]`.
Use `rng=` with a NumPy generator for successive draws from the same stream.

The default registry is cached. Use `replace_card` to change a value or its
read-only prior parameters in a new registry. The original stays unchanged.
The override below is local to the current execution context. Other sessions
continue using their own selected registries.

```python
from icg_cast.coefficients import registry, use_registry

base = registry()
edited = base.replace_card("dynamics.dna_adducts.decay", prior_params={"sigma": 0.1})
with use_registry(edited):
    assert registry() is edited
assert registry() is base
```

Released benchmark generators use their [frozen coefficient snapshot](benchmark.md#frozen-coefficients-and-identity)
by default. Use an explicit `use_registry(...)` context for benchmark sensitivity
experiments. An ordinary calibration bundle without KCC overrides retains the
selected registry's KCC vectors.

The loader checks the following locations in order.

1. An explicit path passed to `load_registry(path)`.
2. The file specified by `ICG_CAST_COEFFICIENTS_PATH`, if set. An invalid path
   raises an error.
3. The bundled registry at `icg_cast/data/coefficient_cards.yaml`.

The loader never searches for a registry in the working directory. After
changing the environment variable or replacing the file in a running process,
call `icg_cast.coefficients.reset_cache()` to refresh both the default registry
and cached coefficient values on the next access.

## CLI

```bash
# How many cards at each evidence level?
icg-cast coeffs audit

# List every unsourced (E5) coefficient
icg-cast coeffs list --evidence E5

# Inspect a namespace
icg-cast coeffs list --prefix dynamics.latent_risk

# Check one numeric card at 0.5x, 1x and 2x with a shared seed
icg-cast coeffs sensitivity --coefficients dynamics.dna_adducts.decay --outdir outputs/decay_audit

# Machine-readable
icg-cast coeffs list --prefix archetypes --json

# Draw one coefficient-prior realization for a simulated cohort
icg-cast simulate --coefficient-mode prior_sample --coefficient-seed 42

# Run the full demo under coefficient uncertainty
icg-cast make-demo --coefficient-mode prior_sample --coefficient-seed 42
```

## Coverage status

| Site | Status |
|------|--------|
| `simulator.py` (qAOP dynamics, susceptibility, cohort sampling) | covered |
| `constants.py` (`ARCHETYPE_KCC`, `ARCHETYPE_SIGNATURE`) | covered |
| `omics.py` (transcriptomic / epigenomic module weights, signature mixing, total-mutation Poisson rate) | covered |
| `signatures.py` (toy SBS recipe parameters: background gamma, per-context boosts, lower clip) | covered |
| coefficient priors (`prior_distribution`, `prior_params`, seedable draws) | covered |
| `benchmark/generators.py` | Partial. For example, `nonlinear_obs` defines observation weights and noise scales in the generator. |

Use `icg-cast coeffs audit` to count cards in the selected registry and
`icg-cast coeffs list --prefix benchmark.` to inspect its benchmark cards.
The sensitivity command runs the ordinary simulator. A benchmark-only
parameter can show zero change because that simulator never reads it.
The [calibration workflow](calibration.md#optional-coefficient-updates) can
export a separate registry with ToxCast, AOP-Wiki and LINCS updates. COSMIC
profiles are stored in the calibration bundle.

## How to edit a coefficient

1. Edit
   [src/icg_cast/data/coefficient_cards.yaml](../src/icg_cast/data/coefficient_cards.yaml).
   Update `default_value`, `evidence_level`, `prior_distribution`,
   `prior_params`, `source`, `notes`, and `last_reviewed` together.
2. Run `pytest tests/test_coefficient_registry.py -q` to verify the
   schema still parses.
3. Run the full suite (`pytest -q`) to confirm determinism-sensitive
   tests still pass — a coefficient change is expected to change cohort
   numerics, so deterministic tests may need their reference values
   updated in the same PR.
4. Run `icg-cast coeffs audit` and paste the table into the PR
   description.

