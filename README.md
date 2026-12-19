# ICg-CaST
<!-- PyPI version badge -->
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://icg-cast.streamlit.app)
<!-- PyPI version badge -->

ICg-CaST is a Python package for synthetic carcinogenomics research. It provides
causal-state simulation, mechanism-bottleneck models, and ICg-Bench, a
versioned benchmark with known data-generating processes.

**Coefficient review is pending.** Use this release candidate for software
testing and benchmarking with synthetic data. None of the 24 coefficients
flagged in the 18 December 2026 reanalysis has expert approval for the
bundled registry. Treat the values as modeling assumptions.

## Run this checkout

Use Python 3.10 or later. Run these commands in the directory containing
`pyproject.toml` to install the code and handbook in this checkout.

```bash
python -m pip install -e .
icg-cast simulate --n 30 --months 12 --seed 7 --outdir outputs/demo --no-plots
icg-cast bench info linear_lowhet
```

The distribution and CLI are named `icg-cast`. The Python import is `icg_cast`.
The simulated cohort and its metadata are written to `outputs/demo`.
To install the published prerelease instead, use `python -m pip install --pre icg-cast`.

```python
from icg_cast import SimConfig, simulate_cohort

cohort, trajectories = simulate_cohort(SimConfig(n=30, months=12, seed=7))
```

For the browser app, run the following from the same directory.

```bash
python -m pip install -e ".[app]"
python -m streamlit run streamlit_app.py
```

In **Demo**, click **Run demo** for a baseline comparison. In **Simulate**,
generate a cohort and choose **Train on this cohort** to customize training.
**Benchmark** generates a separate cohort and tests recovery of simulated
states and responses to model edits. Download runs before leaving the session.

![How the simulator supplies the baseline and benchmark workflows](src/icg_cast/data/handbook/figures/study_design.png)

## Learn and contribute

- [Quickstart](docs/quickstart.md) for the CLI and Python API.
- [User handbook](src/icg_cast/data/handbook/handbook.md) for a guided tour and worked examples.
  Download the [PDF](src/icg_cast/data/handbook/ICg-CaST_handbook.pdf) or
  [standalone HTML](src/icg_cast/data/handbook/ICg-CaST_handbook.html) for offline reading.
- [Package layout](docs/package_layout.md) to trace a result from the app or CLI to the code.
- [ICg-Bench](docs/benchmark.md) for the benchmark and frozen coefficient snapshot.
- [Data and intervention dictionaries](materials/) for schemas and provenance templates.
- [Contributing](CONTRIBUTING.md) for development and tests.

The supported workflows use synthetic data for theory development and
benchmarking. For interpretation and scope, see [Ethics and limitations](docs/ethics_and_limitations.md).

Citation metadata is in [CITATION.cff](CITATION.cff). The package is licensed
under [Apache 2.0](LICENSE).
