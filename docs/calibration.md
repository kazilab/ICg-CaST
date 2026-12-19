# Calibration from local files

ICg-CaST uses synthetic defaults. You can supply local files from COSMIC,
LINCS, ToxCast, AOP-Wiki and AOP-DB to override selected simulator inputs
or enrich the theory graph. The adapters read local files only. Tests and
examples use small synthetic fixtures.

> Synthetic outputs from calibrated runs are still synthetic. Calibration
> changes simulator inputs. These outputs are unsuitable for clinical,
> regulatory or epidemiological decisions.

## What gets calibrated

| Source | Adapter | Calibrator | What it overrides |
| --- | --- | --- | --- |
| COSMIC SBS matrix | `load_cosmic_sbs_matrix` | `calibrate_signatures_from_cosmic` | Mutational-signature profiles in [signatures.py](../src/icg_cast/signatures.py). Maps file columns onto the toy keys `aging`, `SBS4_like`, `SBS24_like`, `SBS22_like`, `oxidative_like` via an optional `name_map`. |
| LINCS L1000 | `load_lincs_signatures` | `calibrate_transcript_modules_from_lincs` | Produces one score per perturbagen and module. [generate_omics](../src/icg_cast/omics.py) adjusts transcript module weights for matching archetypes. |
| EPA ToxCast / CompTox | `load_toxcast_summary` | `calibrate_kcc_priors_from_toxcast` | For the calibrated simulation, chemical IDs become the archetype names. Each ten-element vector contains mean mapped hit calls, with zero for unmapped KCCs. |
| AOP-Wiki edge export | `load_aopwiki_export` | `enrich_theory_graph` / `build_calibration_bundle` | Merges new edges (and nodes) into [graph.py](../src/icg_cast/graph.py)'s default theory graph. |
| EPA AOP-DB | `load_aopdb_export` | `enrich_theory_graph` / `build_calibration_bundle` | Updates existing nodes by ID and adds nodes for previously unseen IDs. |

## Quickstart (Python API)

```python
from icg_cast import (
    SimConfig,
    build_calibration_bundle,
    build_theory_graph,
    simulate_cohort,
)

bundle = build_calibration_bundle(
    cosmic_path="local/cosmic_sbs.csv",
    cosmic_name_map={"SBS4": "SBS4_like", "SBS24": "SBS24_like"},
    toxcast_path="local/toxcast_summary.csv",
    toxcast_mapping="local/assay_to_kcc.csv",
    aopwiki_path="local/aopwiki_edges.csv",
)
bundle.save("outputs/calibration/calibration_bundle.json")

cohort, _ = simulate_cohort(SimConfig(n=200, months=24, seed=7), calibration=bundle)
graph = build_theory_graph(calibration=bundle)
```

Omit `calibration` to use the active registry and the default theory graph.

## Quickstart (CLI)

```bash
icg-cast calibrate \
  --cosmic local/cosmic_sbs.csv \
  --cosmic-name-map "SBS4=SBS4_like,SBS24=SBS24_like" \
  --toxcast local/toxcast_summary.csv \
  --toxcast-mapping local/assay_to_kcc.csv \
  --aopwiki local/aopwiki_edges.csv \
  --outdir outputs/calibration

icg-cast simulate \
  --calibration outputs/calibration/calibration_bundle.json \
  --n 1200 --months 72 --seed 7 \
  --outdir outputs/calibrated_demo

icg-cast graph \
  --calibration outputs/calibration/calibration_bundle.json \
  --outdir outputs/calibrated_demo
```

By default, `icg-cast calibrate` writes two files in the chosen output directory.

* `calibration_bundle.json` — the opt-in overrides, reloadable with
  `icg_cast.load_calibration_bundle(path)`.
* `calibration_provenance.json` — the per-source provenance records (source
  name, version, retrieval date, local file path, SHA-256 digest, license/
  citation placeholders) returned by every adapter. This file is versioned
  with `schema_version: "0.1"` and validated at runtime against the same field
  contract documented in `materials/calibration_provenance.schema.json`.

## Optional coefficient updates

With `--apply-coefficients`, the command also writes
`calibrated_coefficients.yaml` and records the updates in the provenance file.
The installed registry stays unchanged. To use the exported coefficients,
set `ICG_CAST_COEFFICIENTS_PATH` to the YAML file before starting a new process
or use `use_registry(load_registry(path))` as a Python context manager.

The [coefficient updates](../src/icg_cast/calibration/coupling.py) use
LINCS, AOP-Wiki and ToxCast inputs. COSMIC profiles and AOP-DB node
attributes stay in the bundle. A ToxCast bundle supplies the simulation's
entire archetype table. An exported registry normalises chemical IDs to
lowercase names with underscores, adds or updates the matching archetypes
and retains the others. The bundle applies LINCS scores to
matching archetypes, while the registry scales module coefficients using
averages across perturbagens. Using both together can apply both
adjustments to the same module.

The report counts each recorded change in `n_updates`. Only existing cards
moving from E4 or E5 to E1, E2 or E3 count toward `evidence_upgrade_count`.
New archetypes without a signature get the synthetic `aging` fallback at E5.
Existing signatures are preserved.

The same export workflow is available in Python. Pass the local inputs accepted
by `build_calibration_bundle`. The update summary is `None` unless coefficient
updates are requested.

```python
from icg_cast.workflows.calibration import run_calibration

bundle, updates, files = run_calibration(
    output_dir="outputs/calibration",
    toxcast_path="local/toxcast_summary.csv",
    toxcast_mapping="local/assay_to_kcc.csv",
    apply_coefficients=True,
)
print(files["calibration bundle"])
```

## Input checks

- COSMIC profiles need 96 distinct context labels, finite non-negative
  values and positive total mass. Simulation accepts the contexts from
  `mutation_context_labels()` in any order. Selected output names must be unique.
- LINCS requires a gene-to-module map and finite scores. ToxCast requires
  an assay-to-KCC map and hit calls in the range [0, 1]. Repeated mapping
  pairs count once. Distinct mappings for a gene or assay are retained.
- AOP-Wiki edges use `source` and `target` (legacy `from` and `to` are accepted).
  The bundle builder looks for `node_id`, `node`, `id` or `name` in AOP-DB.
  Rows with missing endpoints or node IDs are skipped with a warning.
  Missing attributes leave existing values intact.
- Bundle JSON can omit unused fields. Unknown top-level fields, incomplete
  signature pairs and invalid vectors raise an error when reloaded.

## Synthetic example

[examples/run_calibration.py](../examples/run_calibration.py) writes synthetic
mock COSMIC / LINCS / ToxCast / AOP-Wiki files into a temp directory, builds a
calibration bundle, and runs the simulator and theory graph with the bundle
applied. Run the example from the package root.

```bash
python examples/run_calibration.py
```

## Data governance reminder

Public availability does not mean unrestricted reuse. COSMIC, CTD, LINCS, EPA,
GDC, and other resources have distinct citation, license, and access terms.
Controlled-access human genomic data (e.g. dbGaP-protected GDC files) must not
be committed to this repository. See
[docs/ethics_and_limitations.md](ethics_and_limitations.md) for the data
governance policy.
