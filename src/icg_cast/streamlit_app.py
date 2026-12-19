"""Streamlit browser app for ICg-CaST workflows.

The app is safe to expose as a public website behind a reverse proxy or tunnel:

- visitors cannot name server paths; each browser session writes to its own
  random folder under ``outputs/streamlit`` and sees only that folder;
- run sizes, uploads and concurrent runs are capped (see :class:`AppLimits`);
- old session folders are deleted after a set time or when the folder grows
  past a size cap.

The caps can be changed with the ``ICG_CAST_APP_*`` environment variables
listed in :func:`app_limits`.
"""

from __future__ import annotations

import io
import json
import logging
import re
import secrets
from collections.abc import Callable
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd

try:  # Streamlit is an optional app dependency.
    import streamlit as st
except ModuleNotFoundError:  # pragma: no cover - exercised only without the app extra.
    st = None  # type: ignore[assignment]

from icg_cast._branding import BENCH_NAME, PROJECT_LONG_NAME, PROJECT_NAME, VERSION
from icg_cast.app.benchmark import _benchmark
from icg_cast.app.downloads import (
    MAX_ZIP_INPUT_MB,
    RunFile,
    download_file,
    download_zip,
    run_files,
    zip_available,
)
from icg_cast.app.session import (
    _SESSION_KEY,
    APP_OUTPUT_ROOT,
    MAX_MONTHS,
    MAX_RUN_NAME,
    MAX_UPLOAD_COLUMNS,
    AppLimits,
    _run_name,
    app_limits,
    disk_full,
    prune_outputs,
    run_dirs,
    run_slot,
    staged_run,
)
from icg_cast.app.session import _safe_name as _safe_name
from icg_cast.app.session import new_run_dir as new_run_dir
from icg_cast.app.workflows import _demo, _simulate, train_and_evaluate
from icg_cast.benchmark import dgp as _dgp
from icg_cast.benchmark import list_generator_names
from icg_cast.config import SimConfig
from icg_cast.simulator import simulate_cohort

HANDBOOK_URL = "https://icg-cast.readthedocs.io/en/latest/handbook.html"
HANDBOOK_FILES = {"PDF": ("ICg-CaST_handbook.pdf", "application/pdf"), "HTML": ("ICg-CaST_handbook.html", "text/html")}
_IMAGE_LINE = re.compile(r"^!\[(?P<caption>[^\]]*)\]\((?P<path>[^)]+)\)\s*$")

LOGGER = logging.getLogger(__name__)
_BUSY_MESSAGE = "The server is busy with other runs. Please try again in a minute."
_SYNTHETIC_ONLY = "Upload synthetic cohorts only. Do not upload data about real people."


def handbook_dir() -> Any:
    """The packaged handbook folder (Markdown source, built HTML and PDF, figures)."""
    return resources.files("icg_cast") / "data" / "handbook"


def handbook_parts(markdown: str) -> list[tuple[str, str, str]]:
    """Split the handbook into ("markdown", text, "") and ("image", relative path, caption) parts.

    The leading title line is dropped (the tab has its own heading). Streamlit's markdown cannot load
    relative images, so image lines become separate parts that the app renders with ``st.image``.
    """
    lines = markdown.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    parts: list[tuple[str, str, str]] = []
    buffer: list[str] = []
    for line in lines:
        m = _IMAGE_LINE.match(line)
        if m:
            if "".join(buffer).strip():
                parts.append(("markdown", "\n".join(buffer), ""))
            buffer = []
            parts.append(("image", m.group("path"), m.group("caption")))
        else:
            buffer.append(line)
    if "".join(buffer).strip():
        parts.append(("markdown", "\n".join(buffer), ""))
    return parts


def _require_streamlit() -> None:
    if st is None:
        raise RuntimeError(
            "Streamlit is not installed. Install the app extra with "
            '`python -m pip install -e ".[app]"` and rerun `streamlit run streamlit_app.py`.'
        )


def _session_dir() -> Path:
    """This browser session's private output folder (not created until the first run)."""
    token = st.session_state.get(_SESSION_KEY)
    if not token:
        token = secrets.token_hex(16)
        st.session_state[_SESSION_KEY] = token
    return APP_OUTPUT_ROOT / f"s_{token}"


def _public_run(
    run_name: str,
    limits: AppLimits,
    result_key: str,
    message: str,
    execute: Callable[[Path, Path], dict[str, Any]],
) -> None:
    """Publish files and replace the displayed result only after the workflow succeeds."""
    with run_slot(limits) as acquired:
        if not acquired:
            st.warning(_BUSY_MESSAGE)
            return
        session = _session_dir()
        try:
            prune_outputs(APP_OUTPUT_ROOT, limits, keep=session)
            if disk_full(APP_OUTPUT_ROOT, limits):
                LOGGER.warning("Output folder %s is over its %d MB cap.", APP_OUTPUT_ROOT, limits.max_disk_mb)
                st.warning("The server's output space is full. Please try again later.")
                return
            with st.spinner(message, show_time=True), staged_run(session, run_name, limits) as draft:
                final = session / draft.name
                result = execute(draft, final)
        except Exception as exc:
            LOGGER.exception("App run failed")
            st.error(f"The run failed: {exc}")
            return

        # A successful replacement or the retention limit can invalidate other tabs.
        for key in ("demo_result", "simulation_result", "training_result", "benchmark_result"):
            previous = st.session_state.get(key)
            if previous and (previous["outdir"] == final or not previous["outdir"].is_dir()):
                del st.session_state[key]
        result["outdir"] = final
        st.session_state[result_key] = result


def _bounded_int(value: Any, low: int, high: int, label: str) -> int:
    """Server-side check of a number input; the browser's own bounds are not trusted."""
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{label} must be between {low:,} and {high:,}.")
    return number


def _bounded_float(value: Any, low: float, high: float, label: str) -> float:
    number = float(value)
    if not (low <= number <= high):  # also rejects NaN
        raise ValueError(f"{label} must be between {low} and {high}.")
    return number


def read_uploaded_cohort(data: bytes, limits: AppLimits) -> pd.DataFrame:
    """Parse an uploaded cohort CSV within the size, row and column caps."""
    if len(data) > limits.max_upload_mb * 1024 * 1024:
        raise ValueError(f"The file is larger than {limits.max_upload_mb} MB.")
    try:
        cohort = pd.read_csv(io.BytesIO(data), nrows=limits.max_subjects + 1, low_memory=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Could not read the file as a CSV table ({type(exc).__name__}).") from exc
    if len(cohort) > limits.max_subjects:
        raise ValueError(f"The cohort has more than {limits.max_subjects:,} rows, the limit on this server.")
    if cohort.shape[1] > MAX_UPLOAD_COLUMNS:
        raise ValueError(f"The cohort has more than {MAX_UPLOAD_COLUMNS:,} columns.")
    if cohort.empty:
        raise ValueError("The cohort has no rows.")
    return cohort


def _mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "text/csv"
    if suffix == ".json":
        return "application/json"
    if suffix in {".md", ".txt"}:
        return "text/plain"
    if suffix == ".png":
        return "image/png"
    return "application/octet-stream"


def _read_bytes(path: Path) -> bytes | None:
    """File contents, or None if another session's cleanup deleted the file meanwhile."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = size / 1024
    for unit in ("KB", "MB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _arrow_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Text-convert object columns that mix types (such as bin numbers and 'overall'); Arrow rejects them."""
    out = df
    for column in df.columns:
        values = df[column]
        if values.dtype == object and len({type(v) for v in values.dropna()}) > 1:
            if out is df:
                out = df.copy()
            out[column] = values.map(lambda v: v if pd.isna(v) else str(v))
    return out


def _show_dataframe(label: str, df: pd.DataFrame, *, rows: int = 200) -> None:
    st.subheader(label)
    shown = _arrow_safe(df.head(rows))
    st.dataframe(shown, hide_index=True)
    if len(df) > rows:
        st.caption(f"Showing first {rows:,} of {len(df):,} rows.")


def _workspace(name: str) -> tuple[Any, Any]:
    """Pair a narrow control panel with a wider result surface."""
    left, right = st.columns([1, 2.15], gap="medium")
    return left.container(key=f"icg_controls_{name}"), right.container(key=f"icg_view_{name}")


@lru_cache(maxsize=1)
def _demo_example() -> dict[str, Any]:
    """A fixed, read-only example shared by visitors. Never cache a user's run."""
    cfg = SimConfig(n=120, months=72, seed=7)
    cohort, trajectories = simulate_cohort(cfg)
    return {
        "config": {"n": cfg.n, "months": cfg.months},
        "trajectories": trajectories,
        "events": int(cohort["future_cancer_transition_event"].sum()),
    }


def _preview_cohort(scope: str) -> None:
    from icg_cast.app.results import show_trajectories

    example = _demo_example()
    cfg = example["config"]
    st.subheader("Example cohort", anchor=False)
    st.caption("Default settings · Seed 7 · Run your configuration to replace this example.")
    subjects, duration, events = st.columns(3)
    subjects.metric("Synthetic subjects", f'{cfg["n"]:,}')
    duration.metric("Follow-up", f'{cfg["months"]} months')
    events.metric("Event rate", f'{example["events"] / cfg["n"]:.1%}')
    st.markdown("**Latent risk over time**")
    show_trajectories(example, scope=f"{scope}_example")


def _run_input(prefix: str, key: str) -> str:
    if key not in st.session_state:
        st.session_state[key] = _run_name(prefix)
    return st.text_input(
        "Run name", key=key, max_chars=MAX_RUN_NAME,
        help="Outputs are grouped by name. Reusing a name replaces that run in this session.",
    )


def _seed_input(key: str) -> int:
    return st.number_input(
        "Seed", min_value=0, max_value=1_000_000, value=7, step=1, key=key,
        help="Reuse a seed and the same settings to reproduce a synthetic run.",
    )


def _test_input(prefix: str) -> float:
    return st.number_input(
        "Test fraction", min_value=0.10, max_value=0.80, value=0.30, step=0.05, key=f"{prefix}_test",
        help="The fraction of subjects held out for model comparison. A value of 0.30 reserves 30%.",
    )


def _target_input(prefix: str) -> str:
    return st.text_input(
        "Target column", value="future_cancer_transition_event", max_chars=100,
        key=f"{prefix}_target", help="The binary outcome to predict. Use the exact column name in the cohort.",
    )


def _cohort_controls(limits: AppLimits, *, demo: bool) -> tuple[str, dict[str, Any]]:
    prefix = "demo" if demo else "sim"
    n = st.number_input(
        "Synthetic subjects", min_value=20, max_value=limits.max_subjects, value=min(120, limits.max_subjects),
        step=20, key=f"{prefix}_n", help="Small cohorts can have too few events to split for training.",
    )
    months = st.number_input(
        "Months", min_value=1, max_value=MAX_MONTHS, value=72, step=6, key=f"{prefix}_months",
        help="Number of monthly steps in each subject’s simulated trajectory.",
    )
    with st.expander("Advanced settings", icon=":material/tune:"):
        name = _run_input("demo" if demo else "simulate", f"{prefix}_run_name")
        seed = _seed_input(f"{prefix}_seed")
        hazard = st.number_input(
            "Event hazard scale", min_value=0.0, max_value=1.0, value=0.020, step=0.001,
            format="%.3f", key=f"{prefix}_hazard",
            help="Scales the accumulated latent risk used to draw synthetic events.",
        )
        mode = st.selectbox(
            "Coefficient mode", ["point", "prior_sample"], key=f"{prefix}_coeff_mode",
            format_func={"point": "Fixed estimates", "prior_sample": "Sample from priors"}.get,
            help="Use registry point estimates or sample one set of coefficients for this cohort.",
        )
        coeff_seed = st.number_input(
            "Coefficient seed", min_value=0, max_value=1_000_000, value=int(seed), step=1,
            disabled=mode == "point", key=f"{prefix}_coeff_seed",
            help="Controls the coefficient draw when sampling from priors.",
        )
        params = {
            "n": n,
            "months": months,
            "seed": seed,
            "event_hazard_scale": hazard,
            "coefficient_mode": mode,
            "coefficient_seed": coeff_seed if mode == "prior_sample" else None,
        }
        if demo:
            params.update(target=_target_input(prefix), test_size=_test_input(prefix))
        params["plots"] = st.checkbox("Render plots", value=True, key=f"{prefix}_plots")
    return name, params


def _validate_cohort(params: dict[str, Any], limits: AppLimits) -> None:
    """Check all submitted settings on the server before starting a run."""
    params["n"] = _bounded_int(params["n"], 20, limits.max_subjects, "Synthetic subjects")
    params["months"] = _bounded_int(params["months"], 1, MAX_MONTHS, "Months")
    params["seed"] = _bounded_int(params["seed"], 0, 1_000_000, "Seed")
    params["event_hazard_scale"] = _bounded_float(params["event_hazard_scale"], 0, 1, "Event hazard scale")
    if params["coefficient_seed"] is not None:
        params["coefficient_seed"] = _bounded_int(params["coefficient_seed"], 0, 1_000_000, "Coefficient seed")
    if "test_size" in params:
        params["test_size"] = _bounded_float(params["test_size"], 0.10, 0.80, "Test fraction")


def _show_files(outdir: Path, *, scope: str, files: list[RunFile] | None = None) -> None:
    session = _session_dir()
    if files is None:
        files = run_files(session, outdir)
    if not files:
        st.info("This run has no available files. Run it again to recreate them.")
        return

    key = f"downloads-{scope}-{outdir.name}"
    if zip_available(files):
        st.download_button(
            "Download run (.zip)",
            data=lambda: download_zip(session, outdir, files),
            file_name=f"{outdir.name}.zip",
            mime="application/zip",
            icon=":material/download:",
            key=f"{key}-zip",
            on_click="ignore",
        )
    else:
        st.info(f"This run exceeds the {MAX_ZIP_INPUT_MB} MB ZIP limit. Download individual files below.")

    in_outputs = scope == "outputs"
    with st.expander(
        f"Individual files ({len(files)})",
        expanded=in_outputs,
        key=f"{key}-files",
        on_change="rerun",
    ) as panel:
        if not panel.open:
            return
        base = session if in_outputs else outdir
        choices = {file.path.relative_to(base).as_posix(): file for file in files}
        file_key = f"{scope}_file"
        if st.session_state.get(file_key) not in choices:
            st.session_state.pop(file_key, None)
        selected = st.selectbox("File", list(choices), key=file_key)
        file = choices[selected]
        st.download_button(
            f"Download file ({_human_size(file.size)})",
            data=lambda: download_file(session, outdir, file),
            file_name=file.path.name,
            mime=_mime_type(file.path),
            key=f"{key}-download",
            on_click="ignore",
        )
        _render_file(file.path)


def _show_demo_result(result: dict[str, Any]) -> None:
    from icg_cast.app.results import show_cohort, show_model_comparison, show_trajectories

    outdir = result["outdir"]
    simulation = result["simulate"]
    st.subheader("Demo results", anchor=False)
    st.caption(f"Run `{outdir.name}`")
    show_cohort(simulation)
    show_model_comparison(result, "demo")
    if simulation["trajectories"]:
        with st.expander("Representative risk trajectories", on_change="rerun") as panel:
            if panel.open:
                show_trajectories(simulation, "demo")
    _show_model_details(result)
    _show_files(outdir, scope="demo")


def _show_simulation_result(result: dict[str, Any]) -> None:
    from icg_cast.app.results import show_cohort, show_trajectories

    outdir = result["outdir"]
    summary = result["summary"]
    st.subheader("Simulated cohort", anchor=False)
    st.caption(f"Run `{outdir.name}`")
    show_cohort(result)
    columns, probability, risk = st.columns(3)
    columns.metric("Columns", f"{int(summary['n_columns']):,}")
    probability.metric("Mean event probability", f"{summary['mean_future_event_probability']:.1%}")
    risk.metric("Mean final latent risk", f"{summary['mean_final_latent_risk']:.3f}")
    if result["trajectories"]:
        st.markdown("#### Representative risk trajectories")
        show_trajectories(result, "simulate")
    with st.expander("Preview cohort rows", on_change="rerun") as panel:
        if panel.open:
            _show_dataframe("Synthetic cohort", result["cohort"], rows=100)
    _show_files(outdir, scope="simulate")


def _show_model_details(result: dict[str, Any]) -> None:
    from icg_cast.app.results import diagnostic_table

    training = result["train"]
    evaluation = result.get("evaluate")
    if evaluation is not None:
        scope = "full cohort including training subjects" if evaluation["full_cohort"] else "same test split"
        with st.expander(f"Selected model evaluation · {scope}", on_change="rerun") as panel:
            if panel.open:
                _show_dataframe("Predictive metrics", diagnostic_table(evaluation["metrics"].astype({"n": int})))
                _show_dataframe("Calibration", diagnostic_table(evaluation["calibration"]))
    with st.expander("Selected model diagnostics · test split", on_change="rerun") as panel:
        if panel.open:
            _show_dataframe("Permutation importance", diagnostic_table(training["importance"]), rows=100)
            _show_dataframe("Biological coherence", diagnostic_table(training["coherence"]))


def _show_training_result(result: dict[str, Any]) -> None:
    from icg_cast.app.results import show_model_comparison

    outdir = result["outdir"]
    st.subheader("Training results", anchor=False)
    st.caption(f"Run `{outdir.name}`")
    st.text(f'Cohort · {result["source"]}')
    show_model_comparison(result, "train")
    _show_model_details(result)
    _show_files(outdir, scope="train")


def _show_benchmark_result(result: dict[str, Any]) -> None:
    from icg_cast.app.results import diagnostic_table, show_benchmark

    outdir = result["outdir"]
    summary = result["summary"]
    st.subheader("Benchmark results", anchor=False)
    cohort = _COHORT_LABELS.get(summary["cohort"], summary["cohort"])
    variant = _MODEL_LABELS.get(summary["variant"], summary["variant"])
    st.caption(f"Run `{outdir.name}` · {cohort} · {variant}")
    st.caption(
        f"{summary['n_train']:,} training subjects · {summary['n_test']:,} test subjects · "
        f"{summary['months']} months · Seed {summary['seed']}"
    )
    show_benchmark(result)
    with st.expander("Intervention and recovery tables", on_change="rerun") as panel:
        if panel.open:
            _show_dataframe("Intervention conformity", diagnostic_table(result["intervention"]))
            _show_dataframe("Bottleneck recovery", diagnostic_table(result["recovery"]), rows=100)
    _show_files(outdir, scope="benchmark")


def _train_on_cohort() -> None:
    st.session_state["workspace"] = "Train/Evaluate"
    st.session_state["use_simulated"] = True
    # Show the selected cohort immediately. Earlier runs remain available in Outputs.
    st.session_state.pop("training_result", None)


def _cohort_tab(limits: AppLimits, *, demo: bool, active: bool) -> None:
    name = "demo" if demo else "simulate"
    result_key = "demo_result" if demo else "simulation_result"
    settings, view = _workspace(name)
    with settings:
        if demo:
            st.subheader("Run a demo", anchor=False)
            st.caption("Simulate a cohort, compare models and evaluate the selected model in one run.")
        else:
            st.subheader("Simulate a cohort", anchor=False)
            st.caption("Generate synthetic observations for training or download them as a CSV.")
        run_name, params = _cohort_controls(limits, demo=demo)
        submitted = st.button(
            "Run demo" if demo else "Generate cohort",
            type="primary", icon=":material/play_arrow:", width="stretch",
        )
    if not active:
        return
    with view:
        if submitted:
            try:
                _validate_cohort(params, limits)
            except ValueError as exc:
                st.error(str(exc))
                return
            message = "Simulating, training and evaluating models…" if demo else "Simulating cohort…"
            run = _demo if demo else _simulate
            _public_run(
                run_name, limits, result_key, message,
                lambda draft, final: run(outdir=draft, final_outdir=final, **params),
            )

        result = st.session_state.get(result_key)
        if result is None:
            _preview_cohort(name)
        elif demo:
            _show_demo_result(result)
        else:
            st.button("Train on this cohort", icon=":material/arrow_forward:", on_click=_train_on_cohort)
            _show_simulation_result(result)


def _train_tab(limits: AppLimits, *, active: bool) -> None:
    settings, view = _workspace("train")
    simulation = st.session_state.get("simulation_result")
    with settings:
        st.subheader("Train and evaluate", anchor=False)
        if simulation is None:
            st.session_state["use_simulated"] = False
        use_simulated = st.checkbox(
            "Use the cohort from the Simulate tab", key="use_simulated", disabled=simulation is None,
        )
        uploaded = None
        if use_simulated and simulation is not None:
            st.caption(f'Using **{simulation["outdir"].name}** · {len(simulation["cohort"]):,} subjects')
        else:
            st.caption(_SYNTHETIC_ONLY)
            uploaded = st.file_uploader(
                "Cohort CSV", type=["csv"],
                help=f"Up to {limits.max_upload_mb} MB and {limits.max_subjects:,} rows.",
            )
        evaluate = st.checkbox("Evaluate after training", value=True, key="train_evaluate")
        with st.expander("Advanced settings", icon=":material/tune:"):
            run_name = _run_input("model", "train_run_name")
            seed = _seed_input("train_seed")
            test_size = _test_input("train")
            target = _target_input("train")
            full_cohort = st.checkbox(
                "Evaluate on full cohort", disabled=not evaluate,
                help="Includes subjects used for fitting. Use the default test split for held-out results.",
            )
            plots = st.checkbox("Render plots", value=True, key="train_plots")
        submitted = st.button(
            "Train model", type="primary", icon=":material/play_arrow:", width="stretch",
            disabled=not use_simulated and uploaded is None,
        )

    if not active:
        return
    with view:
        if submitted:
            try:
                seed_value = _bounded_int(seed, 0, 1_000_000, "Seed")
                test_fraction = _bounded_float(test_size, 0.10, 0.80, "Test fraction")
                upload_bytes: bytes | None = None
                if use_simulated and simulation is not None:
                    cohort = simulation["cohort"]
                    source = simulation["outdir"].name
                elif uploaded is not None:
                    upload_bytes = uploaded.getvalue()
                    cohort = read_uploaded_cohort(upload_bytes, limits)
                    source = uploaded.name
                else:
                    raise ValueError("Choose a simulated cohort or upload a synthetic cohort CSV.")
                if target not in cohort.columns:
                    raise ValueError("The target column is missing. Check its name in Advanced settings.")
            except ValueError as exc:
                st.error(str(exc))
                return

            def train(draft: Path, _final: Path) -> dict[str, Any]:
                if upload_bytes is not None:
                    (draft / "uploaded_cohort.csv").write_bytes(upload_bytes)
                return train_and_evaluate(
                    cohort=cohort, outdir=draft, seed=seed_value, target=target,
                    test_size=test_fraction, plots=plots, evaluate=evaluate,
                    full_cohort=full_cohort, source=source,
                )

            _public_run(run_name, limits, "training_result", "Training baseline models…", train)

        result = st.session_state.get("training_result")
        if result:
            _show_training_result(result)
        elif use_simulated and simulation is not None:
            st.subheader("Cohort ready for training", anchor=False)
            cohort = simulation["cohort"]
            st.caption(f'{simulation["outdir"].name} · {len(cohort):,} subjects · {len(cohort.columns):,} columns')
            st.dataframe(_arrow_safe(cohort.head(6)), hide_index=True)
            st.caption("Preview of the first six rows. Training uses the complete cohort and your chosen split.")
        else:
            st.subheader("Choose a synthetic cohort", anchor=False)
            st.write("Generate a cohort in Simulate or upload a cohort CSV from a previous ICg-CaST run.")
            st.markdown("**What the comparison includes**")
            st.write(
                "Logistic regression, random forest and Extra Trees are compared across feature sets. "
                "The multiomics + qAOP model with the highest test AUROC is selected for evaluation."
            )
            st.caption("The default evaluation reuses the test subjects used for selection.")


_COHORT_LABELS = {
    "linear_lowhet": "Linear · Low heterogeneity",
    "nonlinear_mixhost": "Nonlinear · Mixed hosts",
    "partial_observability": "Partial observability",
    "nonlinear_obs": "Nonlinear observations",
    "misspecified_signs": "One reversed sign",
    "misspecified_signs_v2": "Two reversed signs",
}
_MODEL_LABELS = {
    "v0_1": "Unconstrained",
    "sign_constrained": "Sign-constrained",
    "sign_constrained_augmented": "Sign-constrained + augmented",
}


def _benchmark_tab(limits: AppLimits, *, active: bool) -> None:
    settings, view = _workspace("benchmark")
    with settings:
        st.subheader(BENCH_NAME, anchor=False)
        cohort_name = st.selectbox(
            "Synthetic cohort", list_generator_names(), format_func=lambda name: _COHORT_LABELS.get(name, name),
            help="The data-generating process defines the simulated cohort and its observation conditions.",
        )
        variant_name = st.selectbox(
            "MB-CNet variant", list(_MODEL_LABELS), index=1, format_func=_MODEL_LABELS.get,
            help="Select learned signs, prior sign constraints or constraints with extra reference-labelled rows.",
        )
        n = st.number_input(
            "Synthetic subjects", min_value=40, max_value=limits.max_bench_subjects,
            value=min(400, limits.max_bench_subjects), step=40, key="bench_n",
        )
        months = st.number_input("Months", min_value=1, max_value=MAX_MONTHS, value=36, step=6, key="bench_months")
        with st.expander("Advanced settings", icon=":material/tune:"):
            run_name = _run_input("benchmark", "bench_run_name")
            seed = _seed_input("bench_seed")
            test_size = _test_input("bench")
            responsive_threshold = st.number_input(
                "Response threshold", min_value=0.0, max_value=1.0, value=0.005, step=0.001, format="%.3f",
                help="Minimum absolute change in mean predicted risk for a response. 0.005 is half a percentage point.",
            )
        submitted = st.button("Run benchmark", type="primary", icon=":material/play_arrow:", width="stretch")
    if not active:
        return
    with view:
        if submitted:
            try:
                params = {
                    "cohort_name": cohort_name,
                    "variant_name": variant_name,
                    "n": _bounded_int(n, 40, limits.max_bench_subjects, "Synthetic subjects"),
                    "months": _bounded_int(months, 1, MAX_MONTHS, "Months"),
                    "seed": _bounded_int(seed, 0, 1_000_000, "Seed"),
                    "test_size": _bounded_float(test_size, 0.10, 0.80, "Test fraction"),
                    "responsive_threshold": _bounded_float(responsive_threshold, 0, 1, "Response threshold"),
                }
            except ValueError as exc:
                st.error(str(exc))
                return
            _public_run(
                run_name, limits, "benchmark_result", "Running benchmark…",
                lambda draft, _: _benchmark(outdir=draft, **params),
            )

        if "benchmark_result" in st.session_state:
            _show_benchmark_result(st.session_state.benchmark_result)
        else:
            variant = _dgp.load_variant(cohort_name)
            st.subheader("Benchmark design", anchor=False)
            st.markdown(f"**{_COHORT_LABELS.get(cohort_name, cohort_name)}**")
            st.write(variant.description)
            st.caption(f"ICg-Bench cohort · {cohort_name}")
            st.markdown("**What this run measures**")
            st.markdown(
                "- **Prediction** — discrimination and probability error on held-out subjects.\n"
                "- **State recovery** — how well inferred bottleneck states match simulated states.\n"
                "- **Intervention conformity** — whether changes in predicted risk follow expected directions."
            )
            st.caption("Interventions edit the fitted model. The resulting scores describe its behavior.")


def _render_file(path: Path) -> None:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            rows = pd.read_csv(path, nrows=501)
            st.dataframe(_arrow_safe(rows.head(500)), hide_index=True)
            if len(rows) > 500:
                st.caption("Previewing the first 500 rows.")
        elif suffix in {".json", ".md", ".txt", ".png"}:
            data = _read_bytes(path)
            if data is None:
                st.info("The file has expired. Run the analysis again to recreate it.")
            elif suffix == ".json":
                st.json(json.loads(data.decode("utf-8")), expanded=False)
            elif suffix == ".png":
                st.image(data, width="stretch")
            else:
                st.code(data.decode("utf-8"), language="markdown")
        else:
            st.caption("Download this file to open it locally.")
    except (OSError, ValueError):
        st.info("A preview is unavailable for this file.")


def _outputs_tab(limits: AppLimits) -> None:
    st.subheader("Run outputs", anchor=False)
    st.caption(
        f"Only this browser session can access your latest {limits.max_runs_per_session} runs. "
        f"Files expire after {limits.keep_hours} hours of inactivity or earlier if storage fills up. "
        "Download your work before leaving this page."
    )
    session = _session_dir()
    try:
        folders = sorted(run_dirs(session), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    except OSError:
        st.info("The run list changed during cleanup.")
        if st.button("Reload outputs"):
            st.rerun()
        return
    runs = {run.name: files for run in folders if (files := run_files(session, run))}
    if not runs:
        st.info("No runs yet in this session. Try the demo or generate a synthetic cohort.")
        return
    if st.session_state.get("outputs_run") not in runs:
        st.session_state.pop("outputs_run", None)
    selected = st.selectbox("Run", list(runs), key="outputs_run")
    _show_files(session / selected, scope="outputs", files=runs[selected])


@lru_cache(maxsize=2)
def _packaged_text(name: str) -> str:
    """Cache only static resources shipped with the application."""
    return (resources.files("icg_cast") / "data").joinpath(*name.split("/")).read_text(encoding="utf-8")


def _handbook_tab() -> None:
    folder = handbook_dir()
    st.subheader("User handbook")
    with st.container(horizontal=True):
        for label, (name, mime) in HANDBOOK_FILES.items():
            path = folder / name
            if path.is_file():
                st.download_button(
                    f"Download handbook ({label})",
                    data=path.read_bytes,
                    file_name=name,
                    mime=mime,
                    icon=":material/download:",
                    on_click="ignore",
                )
        st.link_button("Read online", HANDBOOK_URL, icon=":material/open_in_new:")

    source = folder / "handbook.md"
    if not source.is_file():
        st.warning("The handbook is not included in this installation.")
        return

    search, navigation = st.columns(2)
    query = search.text_input(
        "Search handbook",
        placeholder="Try coefficient priors or sign constraints",
        key="handbook_search",
        max_chars=120,
    )
    terms = query.casefold().split()
    markdown = _packaged_text("handbook/handbook.md")
    sections: dict[str, str] = {}
    for section in re.split(r"(?m)(?=^#{2,3} )", markdown):
        heading, _, body = section.partition("\n")
        title = heading.lstrip("# ") if heading.startswith("##") else "About this handbook"
        searchable = section.casefold()
        if all(term in searchable for term in terms):
            sections[title] = body if heading.startswith("#") else section
    if not sections:
        st.info("No sections matched. Try fewer words or clear the search.")
        return

    label = "Section"
    default = 0
    if terms:
        count = len(sections)
        label = f"Section · {count} {'match' if count == 1 else 'matches'}"
    else:
        sections["Full handbook"] = markdown
        if "5. The browser app" in sections:
            default = list(sections).index("5. The browser app")
    if st.session_state.get("handbook_section") not in sections:
        st.session_state.pop("handbook_section", None)
    selected = navigation.selectbox(label, list(sections), index=default, key="handbook_section")
    for kind, content, caption in handbook_parts(sections[selected]):
        if kind == "image":
            image = folder.joinpath(*content.split("/"))
            if image.is_file():
                st.image(image.read_bytes(), caption=caption or None)
        else:
            st.markdown(content)


def _header() -> None:
    st.set_page_config(page_title=PROJECT_NAME, page_icon=":material/hub:", layout="wide", menu_items={})
    css = _packaged_text("workbench.css")
    st.html(f"<style>{css}</style>")
    st.html(
        f"""
        <div class="icg-masthead">
          <div class="icg-brand">
            <div class="icg-mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>
            <div>
              <h1>{PROJECT_NAME} <small>v{VERSION}</small></h1>
              <div>{PROJECT_LONG_NAME}</div>
            </div>
          </div>
          <div class="icg-notice">
            <strong>Synthetic data only</strong>
            <div>For methods research and teaching</div>
          </div>
        </div>
        """
    )


def main() -> None:
    _require_streamlit()
    _header()
    limits = app_limits()
    tabs = st.tabs(
        ["Demo", "Simulate", "Train/Evaluate", "Benchmark", "Outputs", "Handbook"],
        key="workspace", on_change="rerun",
    )
    # Keep input controls (especially the CSV uploader) mounted. Streamlit drops
    # widget state when a result, file picker or handbook is hidden by a tab switch.
    for tab, keys in (
        (tabs[0], ("demo_metric",)),
        (tabs[2], ("train_metric",)),
        (tabs[4], ("outputs_run", "outputs_file")),
        (tabs[5], ("handbook_search", "handbook_section")),
    ):
        if not tab.open:
            for key in keys:
                if key in st.session_state:
                    st.session_state[key] = st.session_state[key]
    with tabs[0]:
        _cohort_tab(limits, demo=True, active=tabs[0].open)
    with tabs[1]:
        _cohort_tab(limits, demo=False, active=tabs[1].open)
    with tabs[2]:
        _train_tab(limits, active=tabs[2].open)
    with tabs[3]:
        _benchmark_tab(limits, active=tabs[3].open)
    if tabs[4].open:
        with tabs[4], st.container(key="icg_view_outputs"):
            _outputs_tab(limits)
    if tabs[5].open:
        with tabs[5], st.container(key="icg_view_handbook"):
            _handbook_tab()


if __name__ == "__main__":
    main()
