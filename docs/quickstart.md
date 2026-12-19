# Quickstart for domain scientists

Start with one synthetic cohort of 120 subjects followed for 72 months.
The demo compares baseline models that predict a simulated transition event.
Use the separate [ICg-Bench benchmark](benchmark.md) to test whether a
mechanism-bottleneck model also recovers the simulated states and responds
to edits in the expected direction.

Choose one of the three routes below. Use Python 3.10 or later and run the
installation commands from the package repository, where `pyproject.toml`
and `streamlit_app.py` live.

## Browser

```bash
python -m pip install -e ".[app]"
python -m streamlit run streamlit_app.py
```

Open the URL printed by Streamlit. On **Demo**, leave the default settings
and click **Run demo**. The initial **Example cohort** is a preview. After
the run, inspect **Selected model** and expand **Selected model evaluation**.
Choose **Download run (.zip)** before leaving the session.

For a cohort you can pass directly to training, open **Simulate**, click
**Generate cohort**, then **Train on this cohort**. The [browser guide](streamlit_app.md)
explains run names, temporary storage and downloads. Upload synthetic data only.

## Command line

```bash
python -m pip install -e .
icg-cast make-demo --n 120 --months 72 --seed 7 --outdir outputs/demo
```

This single command simulates, trains, evaluates and exports the graph and
plots. Open `outputs/demo/demo_manifest.json` for the settings and file list.

| Question | File to open in `outputs/demo/` |
| --- | --- |
| What did the simulator generate? | `synthetic_icg_cohort.csv` has one row per subject. The target is `future_cancer_transition_event`. |
| Which model was saved? | `model_card.md` names the model and feature set. Match both in `model_metrics.csv`. |
| How well did it predict events? | `evaluation_model_card.md` identifies the evaluation split. `evaluation_metrics.csv` reports its scores and sample size. |
| Do predicted probabilities agree with observed event rates? | Compare the bin means in `calibration_metrics.csv`. The last row summarizes the cohort used for evaluation. |

Use the [CLI reference](cli.md) to run individual steps or evaluate a
saved bundle. Choose a new output directory to keep results from earlier runs.

## Python

Install with `python -m pip install -e .` as above. This example keeps the
cohort and results in memory.

```python
from icg_cast import SimConfig, evaluate_bundle, simulate_cohort, train_baselines

cfg = SimConfig(n=120, months=72, seed=7)
cohort, trajectories = simulate_cohort(cfg)
metrics, importance, tests, bundle = train_baselines(cohort, seed=7)
scores, calibration, _, _ = evaluate_bundle(cohort, bundle)
print(bundle["model_name"], bundle["feature_set"])
print(scores[["n", "roc_auc", "average_precision", "brier_score"]])
```

## Interpret the first run

The default 30% test split reserves 36 subjects and leaves 84 for fitting.
The saved model has the highest test AUROC among candidates using
`multiomics_plus_qAOP`. The first row of the comparison table may use a
different feature set. The default evaluation reuses those 36 subjects,
so the scores describe the split used for model selection.

Higher AUROC and average precision indicate better ranking. A lower Brier
score indicates smaller probability errors. These scores describe behavior
under the [simulator's assumptions](simulation.md). Read [validation](validation.md)
for how to interpret calibration and direction checks, or follow the
[package guide](package_layout.md) to trace a result through the code.
