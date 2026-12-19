"""Downloads remain limited to the selected run, even after a deferred click."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from icg_cast.app.downloads import MAX_ZIP_INPUT_MB, download_file, download_zip, run_files, zip_available


def test_zip_preserves_one_run_without_touching_outputs(tmp_path: Path) -> None:
    session = tmp_path / "session"
    run = session / "demo"
    (run / "plots").mkdir(parents=True)
    (run / "metrics.csv").write_bytes(b"score\n0.7\n")
    (run / "plots" / "plot.png").write_bytes(b"image")
    other = session / "another"
    other.mkdir()
    (other / "metrics.csv").write_bytes(b"another run")

    files = run_files(session, run)
    with ZipFile(BytesIO(download_zip(session, run, files))) as archive:
        assert archive.namelist() == ["metrics.csv", "plots/plot.png"]
        assert archive.read("metrics.csv") == b"score\n0.7\n"
        assert archive.read("plots/plot.png") == b"image"
    assert files == run_files(session, run)
    assert run_files(tmp_path / "other-session", run) == []
    with pytest.raises(FileNotFoundError):
        download_zip(session, other, files)


def test_changed_run_invalidates_deferred_downloads(tmp_path: Path) -> None:
    run = tmp_path / "demo"
    run.mkdir()
    path = run / "model.csv"
    path.write_bytes(b"first")
    files = run_files(tmp_path, run)
    assert download_file(tmp_path, run, files[0]) == b"first"
    path.write_bytes(b"updated")
    with pytest.raises(FileNotFoundError):
        download_file(tmp_path, run, files[0])
    with pytest.raises(FileNotFoundError):
        download_zip(tmp_path, run, files)


def test_staging_folders_are_never_downloadable(tmp_path: Path) -> None:
    stage = tmp_path / ".staging-123"
    draft = stage / "demo"
    draft.mkdir(parents=True)
    (draft / "partial.csv").write_bytes(b"partial")
    assert run_files(tmp_path, stage) == []
    assert run_files(tmp_path, draft) == []


def test_zip_refuses_oversized_run_before_reading(tmp_path: Path) -> None:
    run = tmp_path / "large"
    run.mkdir()
    with (run / "large.csv").open("wb") as file:
        file.truncate(MAX_ZIP_INPUT_MB * 1024**2 + 1)
    files = run_files(tmp_path, run)
    assert not zip_available(files)
    with pytest.raises(ValueError, match="too large"):
        download_zip(tmp_path, run, files)


def test_symlinks_are_excluded_from_downloads(tmp_path: Path) -> None:
    session = tmp_path / "session"
    run = session / "demo"
    run.mkdir(parents=True)
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "results.csv").write_bytes(b"another session")
    try:
        (run / "linked.csv").symlink_to(outside / "results.csv")
        (session / "linked_run").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("This OS account cannot create symlinks.")
    assert run_files(session, run) == []
    assert run_files(session, session / "linked_run") == []
