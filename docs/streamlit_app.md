# Streamlit browser app

Use the app to generate synthetic cohorts, compare baseline models and run
ICg-Bench. **Only upload synthetic data.** Keep real patient, participant and
other identifying information off the server.

## Start the app

From the package repository, use the same Python environment for both commands.

```bash
python -m pip install -e ".[app]"
python -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit. The repository's `requirements.txt`
installs the same app extra for hosts that use a requirements file. For tests
and linting, use `python -m pip install -e ".[dev,app]"`.

## Choose a workflow

| Tab | What to do | What you get |
| --- | --- | --- |
| **Demo** | Click **Run demo**. | A cohort, baseline model comparison, selected model evaluation, theory graph, plots by default and `streamlit_run_manifest.json`. |
| **Simulate** | Click **Generate cohort**. | A cohort CSV and simulation metadata. With plots enabled, select an archetype in the legend to highlight a representative trajectory. |
| **Train/Evaluate** | Choose the current simulation or upload a synthetic cohort CSV. Click **Train model**. | Model comparison, saved model, diagnostics and optional evaluation. |
| **Benchmark** | Choose a synthetic cohort and MB-CNet variant, then click **Run benchmark**. | Prediction scores, recovery of simulated states and intervention conformity against four references. |
| **Outputs** | Select a run, then a file. | Previews and downloads for this session. |
| **Handbook** | Search for words within a section, or clear the search and select **Full handbook**. | The [handbook](handbook.md) and offline PDF and HTML downloads. |

The initial **Example cohort** in Demo and Simulate is a fixed preview. Changing
settings leaves it in place until you run your configuration. Open
**Advanced settings** to choose a run name and seed. In Demo and Simulate,
**Sample from priors** draws one coefficient set for the whole cohort.
Record both seeds when using this mode.

## Train on a cohort and read the results

1. In **Simulate**, click **Generate cohort**, then **Train on this cohort**.
   This opens **Train/Evaluate** with that cohort selected. To reuse a Demo
   cohort, download `synthetic_icg_cohort.csv` and upload it in **Train/Evaluate**.
2. Keep the default target `future_cancer_transition_event` for the standard
   cohort. Both training and test rows need examples of both outcomes. If
   events are scarce, try a larger cohort or longer follow-up.
3. Click **Train model**. The **Selected model** has the highest test AUROC
   among the **Multiomics + qAOP** candidates. A different feature set may
   have the highest AUROC overall. Changing the chart metric only changes
   the comparison view.
4. Open **Selected model evaluation** to inspect predictive scores and
   calibration. **Evaluate after training** is enabled by default and reuses
   the test split used for selection. **Evaluate on full cohort** includes
   training subjects. The comparison and model diagnostics remain on the
   test split in both cases.

Use the [CLI](cli.md#evaluate) to evaluate a saved model without retraining.
Keep the original cohort in its training-time row order. The app accepts
cohort CSVs and offers model bundles for download.

## Run a benchmark

The [Benchmark](benchmark.md) tab fits a separate MB-CNet model. Its default
response threshold is 0.005, or half a percentage point of mean predicted
risk. A pass requires the expected direction and a change of at least that
magnitude. An edit with no expected direction for a given reference is
unscored for that reference.

Download `benchmark_summary.json`, `bottleneck_recovery.csv`,
`intervention_conformity.csv` and the generated cohort CSV. Record the test
fraction separately. To include source and benchmark identifiers and timings,
use the CLI. This example matches the standard browser defaults, including
the **Sign-constrained** variant and 30% test fraction.

```bash
icg-cast bench run --cohort linear_lowhet --variant sign_constrained --n 400 --months 36 --seed 7
```

## Save your work

Use **Download run (.zip)** on a result or in **Outputs**. If the files
total more than 128 MiB before compression, use **Individual files**.
CSV previews show up to 500 rows in Outputs. The downloaded CSV is complete.

- Each browser session gets its own folder under
  `outputs/streamlit/s_<random>/<run-name>`. A new session cannot reopen the
  previous session's list. Download files before leaving.
- Run names are shared across tabs. The app converts names to safe folder
  names, so `trial 1` and `trial_1` refer to the same run. Choose distinct
  names to keep both results.
- The app writes to a private staging folder. Success publishes the run
  and replaces any previous run of the same name. A failed workflow leaves
  the previous completed run in place.
- Storage is temporary. By default the app keeps the latest ten completed
  runs per session. Cleanup runs before new work starts. Other sessions
  become eligible for removal 24 hours after their session folder was
  last modified, or earlier under storage pressure. Viewing a file does
  not extend this period.

## Hosting and limits

Configure these environment variables on the server. The values below are
defaults. The hosting platform may impose stricter limits.

| Variable | Default | Scope |
| --- | ---: | --- |
| `ICG_CAST_APP_MAX_SUBJECTS` | 5000 | Subjects in Demo or Simulate, or rows in an uploaded cohort |
| `ICG_CAST_APP_MAX_BENCH_SUBJECTS` | 2000 | Subjects in Benchmark |
| `ICG_CAST_APP_MAX_UPLOAD_MB` | 25 | MiB per uploaded CSV |
| `ICG_CAST_APP_MAX_CONCURRENT_RUNS` | 2 | Simultaneous runs per server process across sessions |
| `ICG_CAST_APP_MAX_RUNS_PER_SESSION` | 10 | Completed runs kept per session |
| `ICG_CAST_APP_KEEP_HOURS` | 24 | Hours before an idle session is eligible for cleanup |
| `ICG_CAST_APP_MAX_DISK_MB` | 2000 | MiB across session folders before cleanup targets older idle sessions |

The app accepts up to 2,000 columns per CSV and 1–240 simulated months.
The minimum cohort size is 20 for Demo and Simulate and 40 for Benchmark.
If the server is busy, try again later. If storage remains full after
cleanup, the app declines new runs. Configure network access and any
authentication through the hosting environment.
