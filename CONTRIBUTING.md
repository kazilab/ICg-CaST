# Contributing

ICg-CaST is a synthetic research package. Contributions should keep the core
package reproducible, auditable, and clear about its limits.

## Development Setup

```bash
python -m pip install -e ".[dev]"
```

## Checks

Run before opening a pull request:

```bash
ruff check .
pytest -q
python -m build
```

## Documentation and handbook

Edit `src/icg_cast/data/handbook/handbook.md` for the app, site and downloads.
Keep the edition line in step with the package and benchmark versions, and
update the revision date for a new edition. The browser opens section 5 by
its heading. Keep figure paths relative to the handbook directory.

Install Pandoc and Tectonic on the build machine. From the repository root,
build both downloads before building the documentation or the distribution.

```bash
python -m pip install -e ".[app,dev,docs]"
python scripts/build_handbook.py
python -m sphinx -W --keep-going -b html docs docs/_build/html
python -m pytest -q tests/test_handbook.py tests/test_streamlit_app.py
```

Open the PDF to check page breaks and the HTML file offline to check the
diagram and links. Include the Markdown, figures and both rebuilt downloads
in the same change. The regular Sphinx build uses the existing downloads.

## Coefficient Changes

Coefficient changes are scientific changes, not formatting changes. A pull
request that changes `src/icg_cast/data/coefficient_cards.yaml`, calibration logic, or
any simulator equation must include:

- An updated coefficient card with `default_value`, `evidence_level`, `source`,
  `notes`, `last_reviewed`, `prior_distribution`, and `prior_params`.
- A sensitivity diff from `icg-cast coeffs sensitivity`. Include the changed
  rows from `outputs/audit/coefficient_sensitivity.csv` and any new
  `LOAD_BEARING` or `CANDIDATE_FOR_REMOVAL` rows from
  `outputs/audit/coefficient_flags.csv`.
- An expert-review entry in `src/icg_cast/data/coefficient_review.csv` for every
  load-bearing coefficient. `reviewed_by` must name the reviewer or review
  group, `decision` must be one of `approved`, `rejected`,
  `draft_pending_expert_signoff`, or `needs_revision`, and dissent or
  uncertainty must be recorded in `dissent_notes`.
- If calibration changed a coefficient, attach the generated
  `calibration_provenance.json` and the `calibrated_coefficients.yaml` diff.

Run the review gate before requesting merge:

```bash
icg-cast coeffs sensitivity --outdir outputs/audit
python -m icg_cast.audit.validate_reviews --flags-file outputs/audit/coefficient_flags.csv
```

The gate passes only when the review file's `# coefficient_cards_sha256:`
header matches the registry and every load-bearing coefficient has the decision
`approved`, a named reviewer, and a `YYYY-MM-DD` review date. A well-formed
record with `draft_pending_expert_signoff`, `needs_revision`, or `rejected`
decisions is valid as a draft but fails the gate. Load-bearing coefficients
without expert sign-off remain in draft status even when tests pass. Update
the hash header only for the registry content that was actually reviewed.

## Data Rules

- Do not commit controlled-access, patient-level, or identifying data.
- Do not add network downloads to tests or default examples.
- Real-data adapters must accept local files and record provenance.
- Add tiny synthetic or mock fixtures for tests.

## Scientific Claims

Do not describe synthetic benchmark performance as clinical, regulatory, or
environmental safety validation. New docs and examples should repeat this
boundary when they could be misread.
