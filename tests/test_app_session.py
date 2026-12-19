"""A browser run is visible and counted against retention only after it succeeds."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from icg_cast.app.session import AppLimits, new_run_dir, prune_outputs, run_dirs, staged_run


@pytest.mark.parametrize("run_name", ["result_one", "result one", "unrelated"])
def test_failed_run_keeps_completed_outputs_at_capacity(tmp_path: Path, run_name: str) -> None:
    limits = AppLimits(max_runs_per_session=1)
    old = new_run_dir(tmp_path, "result_one", limits)
    (old / "data.csv").write_bytes(b"completed")

    with pytest.raises(RuntimeError, match="training failed"):
        with staged_run(tmp_path, run_name, limits) as draft:
            assert not list(draft.iterdir())
            (draft / "data.csv").write_bytes(b"partial")
            assert run_dirs(tmp_path) == [old]
            assert (old / "data.csv").read_bytes() == b"completed"
            raise RuntimeError("training failed")

    assert list(tmp_path.iterdir()) == [old]
    assert (old / "data.csv").read_bytes() == b"completed"


def test_success_replaces_same_name_and_only_then_prunes(tmp_path: Path) -> None:
    limits = AppLimits(max_runs_per_session=1)
    old = new_run_dir(tmp_path, "first", limits)
    with staged_run(tmp_path, "../../next", limits) as draft:
        (draft / "old.csv").touch()
        assert run_dirs(tmp_path) == [old]
    target = tmp_path / "next"
    assert list(tmp_path.iterdir()) == [target]
    with staged_run(tmp_path, "next", limits) as draft:
        assert (target / "old.csv").is_file()
        (draft / "new.csv").touch()
    assert list(target.iterdir()) == [target / "new.csv"]
    assert list(tmp_path.iterdir()) == [target]


def test_nested_attempts_are_private_and_safe_from_pruning(tmp_path: Path) -> None:
    session = tmp_path / ("s_" + "a" * 32)
    limits = AppLimits(max_runs_per_session=1, keep_hours=1)
    with staged_run(session, "name", limits) as first:
        (first / "first.csv").touch()
        with staged_run(session, "name", limits) as second:
            (second / "second.csv").touch()
            assert first != second
            assert not run_dirs(session)
            prune_outputs(tmp_path, limits, now=time.time() + 7200)
            assert (first / "first.csv").exists()
        assert (session / "name" / "second.csv").exists()
        assert (first / "first.csv").exists()
    assert list(session.iterdir()) == [session / "name"]
    assert list((session / "name").iterdir()) == [session / "name" / "first.csv"]
    prune_outputs(tmp_path, limits, now=time.time() + 7200)
    assert not session.exists()


@pytest.mark.parametrize("fail_restore", [False, True])
def test_failed_publication_preserves_old_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_restore: bool
) -> None:
    limits = AppLimits()
    old = new_run_dir(tmp_path, "run", limits)
    (old / "complete.csv").touch()
    rename = Path.rename

    def reject_publish(path: Path, target: Path) -> Path:
        if path == draft or (fail_restore and path.name == ".previous"):
            raise OSError("publish failed")
        return rename(path, target)

    with pytest.raises(OSError, match="publish failed"):
        with staged_run(tmp_path, "run", limits) as draft:
            (draft / "partial.csv").touch()
            monkeypatch.setattr(Path, "rename", reject_publish)

    if fail_restore:
        # A second filesystem error should leave a recoverable, private backup.
        assert not run_dirs(tmp_path)
        assert (draft.parent / ".previous" / "complete.csv").is_file()
    else:
        assert list(tmp_path.iterdir()) == [old]
        assert list(old.iterdir()) == [old / "complete.csv"]
