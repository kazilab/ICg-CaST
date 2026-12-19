"""The browser app is safe to expose publicly: no server paths, private session folders, capped runs."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import pytest

from icg_cast.streamlit_app import (
    AppLimits,
    _bounded_float,
    _bounded_int,
    _safe_name,
    app_limits,
    disk_full,
    new_run_dir,
    prune_outputs,
    read_uploaded_cohort,
    run_slot,
)

ROOT = Path(__file__).resolve().parents[1]
SESSION_A = "s_" + "a" * 32
SESSION_B = "s_" + "b" * 32


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("my run", "my_run"),
        ("../../etc/passwd", "etc_passwd"),
        ("..\\..\\Windows\\win.ini", "Windows_win.ini"),
        ("C:\\temp\\x", "C_temp_x"),
        ("CON", "run_CON"),
        ("nul.txt", "run_nul.txt"),
        ("lpt1", "run_lpt1"),
        ("x" * 200, "x" * 64),
    ],
)
def test_run_names_become_one_safe_path_component(raw: str, expected: str) -> None:
    assert _safe_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "..", "...", " / ", "._-"])
def test_empty_run_names_get_a_generated_name(raw: str) -> None:
    name = _safe_name(raw)
    assert name.startswith("run_")
    assert "/" not in name and "\\" not in name and ".." not in name


def test_limits_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("ICG_CAST_APP_"):
            monkeypatch.delenv(name)
    assert app_limits() == AppLimits()
    assert AppLimits().max_subjects == 5_000 and AppLimits().max_bench_subjects == 2_000
    monkeypatch.setenv("ICG_CAST_APP_MAX_SUBJECTS", "800")
    monkeypatch.setenv("ICG_CAST_APP_MAX_BENCH_SUBJECTS", "not a number")
    monkeypatch.setenv("ICG_CAST_APP_MAX_CONCURRENT_RUNS", "0")
    limits = app_limits()
    assert limits.max_subjects == 800
    assert limits.max_bench_subjects == 2_000  # invalid values keep the default
    assert limits.max_concurrent_runs == 1  # clamped to the minimum


def _make_session(root: Path, name: str, size: int, age_hours: float, now: float) -> Path:
    folder = root / name / "run"
    folder.mkdir(parents=True)
    (folder / "data.bin").write_bytes(b"x" * size)
    stamp = now - age_hours * 3600
    os.utime(root / name, (stamp, stamp))
    return root / name


def test_pruning_deletes_only_expired_or_idle_session_folders(tmp_path: Path) -> None:
    now = time.time()
    limits = AppLimits(keep_hours=24, max_disk_mb=50)
    old = _make_session(tmp_path, SESSION_A, 10, age_hours=30, now=now)
    recent = _make_session(tmp_path, SESSION_B, 10, age_hours=1, now=now)
    other = tmp_path / "not_a_session"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    old_mine = tmp_path / ("s_" + "c" * 32)
    old_mine.mkdir()
    os.utime(old_mine, (now - 100 * 3600, now - 100 * 3600))

    prune_outputs(tmp_path, limits, keep=old_mine, now=now)

    assert not old.exists()  # expired
    assert recent.exists()  # recent, and the folder is under its size cap
    assert other.exists()  # never touches folders that are not sessions
    assert old_mine.exists()  # never deletes the caller's own session


def test_pruning_frees_space_from_idle_sessions_but_not_active_ones(tmp_path: Path) -> None:
    now = time.time()
    limits = AppLimits(keep_hours=24, max_disk_mb=50)
    mb = 1024 * 1024
    idle = _make_session(tmp_path, SESSION_A, 40 * mb, age_hours=2, now=now)
    active = _make_session(tmp_path, SESSION_B, 40 * mb, age_hours=0, now=now)
    assert disk_full(tmp_path, limits)

    prune_outputs(tmp_path, limits, now=now)

    assert not idle.exists()
    assert active.exists()  # used in the last 15 minutes: may still be writing
    assert not disk_full(tmp_path, limits)


def test_new_run_dirs_stay_inside_the_session_and_are_capped(tmp_path: Path) -> None:
    session = tmp_path / SESSION_A
    limits = AppLimits(max_runs_per_session=3)
    first = new_run_dir(session, "../../escape", limits)
    assert first.parent == session
    (first / "stale.csv").write_text("old")
    again = new_run_dir(session, "../../escape", limits)
    assert again == first and not (again / "stale.csv").exists()  # same name replaces the old run
    for index in range(5):
        new_run_dir(session, f"run{index}", limits)
        time.sleep(0.01)
    runs = sorted(p.name for p in session.iterdir())
    assert len(runs) == 3
    assert runs == ["run2", "run3", "run4"]


def test_run_slots_cap_concurrent_runs() -> None:
    limits = AppLimits(max_concurrent_runs=1)
    with run_slot(limits) as first:
        assert first
        with run_slot(limits, wait_seconds=0.01) as second:
            assert not second
    with run_slot(limits) as again:
        assert again  # released after use


def test_uploaded_cohorts_are_capped() -> None:
    limits = AppLimits(max_subjects=50, max_upload_mb=1)
    good = pd.DataFrame({"a": range(50), "future_cancer_transition_event": [0, 1] * 25})
    assert len(read_uploaded_cohort(good.to_csv(index=False).encode(), limits)) == 50
    too_long = pd.DataFrame({"a": range(51)}).to_csv(index=False).encode()
    with pytest.raises(ValueError, match="more than 50 rows"):
        read_uploaded_cohort(too_long, limits)
    with pytest.raises(ValueError, match="larger than 1 MB"):
        read_uploaded_cohort(b"a\n" + b"1\n" * 600_000, limits)
    with pytest.raises(ValueError, match="CSV"):
        read_uploaded_cohort(b"", limits)
    with pytest.raises(ValueError, match="CSV"):
        read_uploaded_cohort(b"\xff\xfe\x00\x00binary", limits)


# ---------------------------------------------------------------- the running app (needs the app extra)


@pytest.fixture
def app_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pytest.importorskip("streamlit")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    for name in list(os.environ):
        if name.startswith("ICG_CAST_APP_"):
            monkeypatch.delenv(name)
    return tmp_path


def _app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _switch(at, label: str):
    # AppTest has no tab click method. Version 1.58 also omits the active tab
    # from subsequent events, so send it with each interaction as the browser does.
    at.session_state["workspace"] = label
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _simulate(at, n: int, run_name: str = "sim_test", months: int = 6):
    _switch(at, "Simulate")
    tab = at.tabs[1]
    tab.text_input(key="sim_run_name").set_value(run_name)
    [w for w in tab.number_input if w.label == "Synthetic subjects"][0].set_value(n)
    [w for w in tab.number_input if w.label == "Months"][0].set_value(months)
    tab.checkbox(key="sim_plots").set_value(False)
    next(b for b in tab.button if b.label == "Generate cohort").click()
    return _switch(at, "Simulate")


def test_app_has_no_server_path_inputs(app_cwd: Path) -> None:
    at = _app()
    labels = {w.label for w in at.text_input}
    assert "Output root" not in labels and "Existing cohort path" not in labels
    assert not any("path" in label.lower() or "root" in label.lower() for label in labels)
    _switch(at, "Outputs")
    assert any("No runs yet" in info.value for info in at.info)


def test_sessions_see_only_their_own_outputs(app_cwd: Path) -> None:
    first = _simulate(_app(), 40, run_name="../../escape")
    assert not first.exception and not first.error, [e.value for e in first.error]
    sessions = list((app_cwd / "outputs" / "streamlit").iterdir())
    assert len(sessions) == 1 and sessions[0].name.startswith("s_")
    assert (sessions[0] / "escape" / "synthetic_icg_cohort.csv").is_file()
    _switch(first, "Outputs")
    files = [s for s in first.selectbox if s.label == "File"][0].options
    assert "escape/synthetic_icg_cohort.csv" in files

    second = _switch(_app(), "Outputs")  # a new browser session
    assert not [s for s in second.selectbox if s.label == "File"]
    assert any("No runs yet" in info.value for info in second.info)


def test_train_uses_the_simulated_cohort(app_cwd: Path) -> None:
    at = _simulate(_app(), 200, months=72)  # enough events to stratify the split
    _switch(at, "Train/Evaluate")
    # Selecting a source now refreshes the form and enables the training action.
    at.tabs[2].checkbox(key="use_simulated").check()
    _switch(at, "Train/Evaluate")
    tab = at.tabs[2]
    [c for c in tab.checkbox if c.label == "Render plots"][0].uncheck()
    next(b for b in tab.button if b.label == "Train model").click()
    _switch(at, "Train/Evaluate")
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert "training_result" in at.session_state
    assert at.session_state.training_result["source"] == "sim_test"
    assert "model" not in at.session_state.training_result["train"]["bundle"]
    assert any("same 60 test subjects" in c.value for c in at.tabs[2].caption)


def test_cohort_shortcut_selects_a_single_source(app_cwd: Path) -> None:
    at = _simulate(_app(), 40)
    next(b for b in at.tabs[1].button if b.label == "Train on this cohort").click().run()
    assert not at.exception
    assert at.session_state["workspace"] == "Train/Evaluate"
    assert at.tabs[2].checkbox(key="use_simulated").value
    assert not at.tabs[2].get("file_uploader")
    assert not next(b for b in at.tabs[2].button if b.label == "Train model").disabled
    at.tabs[2].checkbox(key="use_simulated").uncheck()
    _switch(at, "Train/Evaluate")
    assert len(at.tabs[2].get("file_uploader")) == 1
    assert next(b for b in at.tabs[2].button if b.label == "Train model").disabled


def test_preview_and_settings_do_not_create_runs(app_cwd: Path) -> None:
    at = _app()
    assert at.number_input(key="demo_coeff_seed").disabled
    at.selectbox(key="demo_coeff_mode").select("prior_sample").run()
    assert not at.number_input(key="demo_coeff_seed").disabled
    _switch(at, "Handbook")
    at.text_input(key="handbook_search").set_value("sign constraints")
    _switch(at, "Handbook")
    assert not at.exception
    assert any("4.6" in s.value for s in at.tabs[5].selectbox)
    _switch(at, "Demo")
    assert not at.number_input(key="demo_coeff_seed").disabled
    assert not at.tabs[5].get("download_button")
    _switch(at, "Handbook")
    assert at.text_input(key="handbook_search").value == "sign constraints"
    assert not (app_cwd / "outputs" / "streamlit").exists()


def test_oversized_runs_are_refused_on_the_server(app_cwd: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ICG_CAST_APP_MAX_SUBJECTS", "100")
    at = _app()
    _switch(at, "Simulate")
    tab = at.tabs[1]
    widget = [w for w in tab.number_input if w.label == "Synthetic subjects"][0]
    assert widget.max == 100
    # Bypass the browser's own bound, as a tampered client could. Streamlit clamps the value on the
    # server, and the app checks it again (see test_server_side_bounds); either way no large run starts.
    widget._value = 5_000
    next(b for b in tab.button if b.label == "Generate cohort").click()
    _switch(at, "Simulate")
    assert not at.exception
    if "simulation_result" in at.session_state:
        assert at.session_state["simulation_result"]["config"]["n"] <= 100
    else:
        assert any("between 20 and 100" in e.value for e in at.error)


def test_server_side_bounds() -> None:
    assert _bounded_int(100, 20, 100, "Synthetic subjects") == 100
    with pytest.raises(ValueError, match="between 20 and 100"):
        _bounded_int(5_000, 20, 100, "Synthetic subjects")
    with pytest.raises(ValueError, match="Test size"):
        _bounded_float(float("nan"), 0.1, 0.8, "Test size")


def test_failed_demo_preserves_previous_simulation(app_cwd: Path) -> None:
    at = _simulate(_app(), 40, run_name="sample")
    run = at.session_state["simulation_result"]["outdir"]
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    assert len(pd.read_csv(run / "synthetic_icg_cohort.csv")) == 40

    _switch(at, "Demo")
    at.text_input(key="demo_run_name").set_value("sample")
    at.number_input(key="demo_n").set_value(60)
    at.checkbox(key="demo_plots").uncheck()
    at.text_input(key="demo_target").set_value("missing_target")
    next(b for b in at.tabs[0].button if b.label == "Run demo").click().run()
    assert not at.exception and any("run failed" in e.value for e in at.error)
    assert "demo_result" not in at.session_state
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before
    assert list(run.parent.iterdir()) == [run]
    _switch(at, "Simulate")
    assert len(at.session_state["simulation_result"]["cohort"]) == 40
    assert any(b.label == "Train on this cohort" for b in at.tabs[1].button)


def test_only_the_visible_tab_reads_output_previews(app_cwd: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from icg_cast import streamlit_app

    previews = []
    monkeypatch.setattr(streamlit_app, "_render_file", previews.append)
    at = _simulate(_app(), 40, run_name="first")
    _simulate(at, 60, run_name="second")
    assert not previews and not at.dataframe
    _switch(at, "Outputs")
    assert len(previews) == 1
    at.selectbox(key="outputs_run").select("first")
    _switch(at, "Outputs")
    at.selectbox(key="outputs_file").select("first/synthetic_icg_cohort.csv")
    _switch(at, "Outputs")
    count = len(previews)
    _switch(at, "Simulate")
    assert len(previews) == count
    _switch(at, "Outputs")
    assert at.selectbox(key="outputs_run").value == "first"
    assert at.selectbox(key="outputs_file").value == "first/synthetic_icg_cohort.csv"
    assert len(previews) == count + 1
