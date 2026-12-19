# Data Sources

The default simulation and benchmark use synthetic data. ICg-CaST reads
[packaged resources](package_layout.md#packaged-resources) from `icg_cast/data/`.
The Python modules in `icg_cast/data_sources/` read local files only when
a caller supplies a path. They do not download datasets.

## Inputs used by calibration

The [calibration workflow](calibration.md) accepts any subset of these five
sources through `icg-cast calibrate` or `build_calibration_bundle()`. It loads
each selected file through the corresponding adapter. The
[example](../examples/run_calibration.py) runs on synthetic fixtures.

| Source | Python loader | CLI flag | Use in calibration |
| --- | --- | --- | --- |
| COSMIC | `load_cosmic_sbs_matrix` | `--cosmic` | Reads 96 distinct contexts and finite non-negative profiles with positive mass. |
| LINCS | `load_lincs_signatures` | `--lincs` and `--lincs-module-map` | Maps gene scores to transcript module priors. |
| ToxCast | `load_toxcast_summary` | `--toxcast` and `--toxcast-mapping` | Maps assay hit calls to per-chemical KCC vectors. |
| AOP-Wiki | `load_aopwiki_export` | `--aopwiki` | Supplies edges for the theory graph. |
| AOP-DB | `load_aopdb_export` | `--aopdb` | Supplies node attributes for the theory graph. |

The default LINCS columns are `perturbagen`, `gene` and `score`. Its map
requires `gene` and `module`. ToxCast uses `chemical_id`, `assay` and
`hit_call`, with `assay` and `kcc_id` in the map. The calibration
functions perform the mapping. For an AOP-Wiki
graph containing only the supplied edges, use `map_aop_to_theory_graph`.
To add edges to the default graph, use `build_theory_graph(calibration=bundle)`.

## Standalone Python loaders

These public functions read tables for inspection in Python. They have no
calibration CLI flags and do not feed the Streamlit app, simulator or benchmark.

| Source | Python loader | Input |
| --- | --- | --- |
| CTD | `load_ctd_chemical_gene_disease` | Exported chemical, gene and disease relationships |
| NCI GDC | `load_gdc_manifest` | Manifest or open metadata table |
| SigProfilerExtractor | `load_sigprofiler_activities` | Exported activity table |

## Reading a local table

Each loader returns a `DataSourceBundle`. Its `data` field holds a pandas
DataFrame, `metadata` describes the table, and `provenance` records its origin.

```python
from icg_cast.data_sources import load_gdc_manifest

manifest = load_gdc_manifest("local/manifest.tsv")
print(manifest.metadata["row_count"])
print(manifest.provenance["sha256"])
```

The shared reader supports CSV, TSV, tab-delimited TXT, JSON, JSONL, NDJSON
and SQLite. SQLite files open read-only. By default the reader selects the
first user table alphabetically and skips internal tables. Use `table=` or
`--aopdb-table` to select a specific SQLite table or view. The AOP-DB bundle
records the selected name in `metadata["table"]`.

## Provenance

`icg-cast calibrate` writes `calibration_provenance.json` with schema version
`0.1`, one record per primary input file, and `coefficient_updates` when
`--apply-coefficients` is used. Each record includes the local path and
SHA-256 digest. The digest covers the primary file only. Keep the matching
mapping tables and optional metadata files alongside the input for reproducibility.

The [template](../materials/provenance_template.json) and
[schema](../materials/calibration_provenance.schema.json) specify the required
fields. Replace the source version, retrieval date, license and citation
placeholders before using external data in an analysis.

## Access and license notes

Check each source's access, license and citation terms. Keep controlled-access
human genomic data out of this repository.
