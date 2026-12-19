# Changelog

## 0.1.0rc2

### Coefficient review is pending

Use this release candidate for software testing and benchmarking with
synthetic data. **All 24 coefficients flagged as `LOAD_BEARING` still need
expert approval for the bundled registry.** The review record lists 10 as
drafts and has no entry for the other 14. It refers to registry `9ce4382f`,
while this release ships `0755c90f` (SHA-256 prefixes). The coefficient
review check exits with code 1 for these flags.

On 18 December 2026, we reapplied the corrected rule to an archived
sensitivity screen of 326 coefficients (300 simulated subjects, 72 months,
seed 7). For each flagged coefficient, at least one metric rose or fell by
more than 20% relative to baseline. This single-seed screen helps prioritize
expert review. It does not establish biological validity.

### Workflows and browser app

- The CLI and Streamlit app now share simulation and baseline workflows in
  `icg_cast.workflows` and run ICg-Bench through `icg_cast.benchmark.runner`.
  Browser sessions, results and downloads are handled in `icg_cast.app`.
- Model bundles retain the selected model, feature set and train/test row
  positions. The handbook explains how to check the model against the
  metrics table and which rows are used for evaluation.
- The updated handbook and workflow diagram distinguish baseline feature
  changes from ICg-Bench state edits. New examples cover calibration error,
  intervention conformity and cross-species summaries. The cohort and
  intervention dictionaries identify endpoint-derived fields and the edits
  used in each workflow.
- The handbook documents run retention in the browser. The HTML and PDF
  build checks the package and benchmark versions before writing either file.

### Fixes

- The coefficient sensitivity audit flags every coefficient with an absolute
  relative change above 20% on any audited metric. Only the heatmap is
  limited to the ten largest changes.
- The sensitivity heatmap now formats percentages correctly on Matplotlib
  3.7 and 3.8. The minimum supported version remains 3.7.
- Restored the complete Apache License 2.0 text in the source and wheel.

## 0.1.0rc1 (local candidate)

- Bundled the coefficient registry, review record and checksum-verified
  ICg-Bench 0.1.0 snapshot. Installed packages can load these resources
  independently of the working directory.
- Standardized intervention conformity across scoring and bootstrap
  intervals. A response must have the expected sign and an absolute mean
  risk change of at least 0.005 by default. Interventions with no expected
  direction are excluded from the score.
- Added benchmark identity and conformity rule fields to leaderboard schema
  0.2. Older entries mark missing provenance as unrecorded.
- Added coefficient review checks that distinguish a draft from approval by
  a named reviewer with a recorded date.
- Added a handbook with HTML and PDF downloads, per-session browser output
  folders and configurable limits on uploads, run sizes and concurrency.
- Fixed cohort generation for `partial_observability` under pandas
  copy-on-write and added installation checks for wheels and source archives.

## 0.1.0.dev0

- Established the public project name as **ICg-CaST**.
- Kept the distribution/import/CLI names as `icg-cast`, `icg_cast`, and
  `icg-cast`.
- Added initial package hygiene files and cleanup rules.
- Implemented coefficient-card priors and `SimConfig.coefficient_mode`
  with seedable `prior_sample` simulation.
