# ICg-CaST documentation

ICg-CaST {{ version }} simulates synthetic cohorts, compares baseline models
and tests whether predictions respond to edits of simulated states.

| What would you like to do? | Start here |
| --- | --- |
| Run a first example | [Quickstart](quickstart.md) or the [browser app](streamlit_app.md) |
| Read a model card or interpret a score | [User handbook](handbook.md) and [validation](validation.md) |
| Compare MB-CNet models under different assumptions | [ICg-Bench](benchmark.md) and [model architecture](bottleneck.md) |
| Repeat a run or inspect its code | [Command line](cli.md), [Python API](api.md) and [package layout](package_layout.md) |
| Work with local reference files | [Data sources](data_sources.md), [calibration](calibration.md) and [coefficient evidence](coefficients.md) |

![From a simulated cohort to baseline comparison or a separate benchmark run](../src/icg_cast/data/handbook/figures/study_design.png)

Use synthetic inputs only in the browser. Review the [interpretation limits](ethics_and_limitations.md)
before presenting any result.

```{toctree}
:maxdepth: 2
:caption: User Guide

handbook
theory
quickstart
simulation
cli
streamlit_app
package_layout
api
data_sources
calibration
validation
```

```{toctree}
:maxdepth: 2
:caption: Mechanistic Modeling

bottleneck
benchmark
coefficients
```

```{toctree}
:maxdepth: 2
:caption: Governance

ethics_and_limitations
```

## Reference files

The [cohort dictionary](../materials/data_dictionary.csv) describes the
exported columns. The [intervention dictionary](../materials/intervention_dictionary.csv)
distinguishes baseline feature edits from benchmark state edits. See also
[chemical archetypes](../materials/chemical_archetypes.csv),
[KCC mappings](../materials/kcc_to_aop_mapping.csv), the
[dataset manifest](../materials/dataset_manifest.csv) and the
[provenance template](../materials/provenance_template.json).
