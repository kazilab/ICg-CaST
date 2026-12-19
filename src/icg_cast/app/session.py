"""Manage limits, run slots and private storage for each browser session."""

from __future__ import annotations

import logging
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

APP_OUTPUT_ROOT = Path("outputs") / "streamlit"
LOGGER = logging.getLogger(__name__)
MAX_MONTHS = 240
MAX_UPLOAD_COLUMNS = 2_000
MAX_RUN_NAME = 64
# Session folders are named s_<32 hex digits>; pruning never touches anything else.
_SESSION_DIR = re.compile(r"^s_[0-9a-f]{32}$")
_SESSION_KEY = "_icg_cast_session_token"
# A session folder touched this recently is never pruned to free space: its runs may still be writing.
_ACTIVE_SECONDS = 15 * 60
_WINDOWS_DEVICES = {f"{dev}{i}" for dev in ("COM", "LPT") for i in range(1, 10)}
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | _WINDOWS_DEVICES

# Keep run listings consistent with publication and cleanup. Workflows run outside this lock.
_STORAGE_LOCK = threading.RLock()
_ACTIVE_STAGES: set[Path] = set()


@dataclass(frozen=True)
class AppLimits:
    """Caps that keep one visitor from exhausting the server."""

    max_subjects: int = 5_000  # Demo, Simulate, and rows of an uploaded cohort
    max_bench_subjects: int = 2_000  # Benchmark
    max_upload_mb: int = 25
    max_concurrent_runs: int = 2  # across all visitors
    max_runs_per_session: int = 10  # older runs in the same session are deleted
    keep_hours: int = 24  # session folders older than this are deleted
    max_disk_mb: int = 2_000  # total size of outputs/streamlit before idle sessions are deleted


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        LOGGER.warning("Ignoring %s=%r: not an integer.", name, raw)
        return default
    return max(minimum, value)


def app_limits() -> AppLimits:
    """Read the caps from the environment; unset or invalid values keep the defaults.

    ``ICG_CAST_APP_MAX_SUBJECTS``, ``ICG_CAST_APP_MAX_BENCH_SUBJECTS``, ``ICG_CAST_APP_MAX_UPLOAD_MB``,
    ``ICG_CAST_APP_MAX_CONCURRENT_RUNS``, ``ICG_CAST_APP_MAX_RUNS_PER_SESSION``, ``ICG_CAST_APP_KEEP_HOURS``
    and ``ICG_CAST_APP_MAX_DISK_MB``.
    """
    d = AppLimits()
    return AppLimits(
        max_subjects=_env_int("ICG_CAST_APP_MAX_SUBJECTS", d.max_subjects, minimum=40),
        max_bench_subjects=_env_int("ICG_CAST_APP_MAX_BENCH_SUBJECTS", d.max_bench_subjects, minimum=40),
        max_upload_mb=_env_int("ICG_CAST_APP_MAX_UPLOAD_MB", d.max_upload_mb),
        max_concurrent_runs=_env_int("ICG_CAST_APP_MAX_CONCURRENT_RUNS", d.max_concurrent_runs),
        max_runs_per_session=_env_int("ICG_CAST_APP_MAX_RUNS_PER_SESSION", d.max_runs_per_session),
        keep_hours=_env_int("ICG_CAST_APP_KEEP_HOURS", d.keep_hours),
        max_disk_mb=_env_int("ICG_CAST_APP_MAX_DISK_MB", d.max_disk_mb, minimum=50),
    )


def _run_name(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _safe_name(value: str) -> str:
    """One path component, safe on Windows and POSIX: no separators, no ``..``, no device names."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._-")[:MAX_RUN_NAME].rstrip("._-")
    if not safe:
        return _run_name("run")
    if safe.split(".")[0].upper() in _WINDOWS_RESERVED:
        safe = f"run_{safe}"[:MAX_RUN_NAME]
    return safe


def _tree_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _local_dir(path: Path) -> bool:
    """Reject symlinks and directory junctions that redirect a session or run."""
    return path.is_dir() and not path.is_symlink() and path.resolve() == path.parent.resolve() / path.name


def run_dirs(session: Path) -> list[Path]:
    """Published runs only. Internal staging directories always start with a dot."""
    with _STORAGE_LOCK:
        if not _local_dir(session):
            return []
        return [p for p in session.iterdir() if not p.name.startswith(".") and _local_dir(p)]


def _session_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return [p for p in root.iterdir() if _SESSION_DIR.fullmatch(p.name) and _local_dir(p)]


def _remove_session(folder: Path, mtime: float) -> bool:
    """Recheck after scanning disk usage. A long run may outlive the idle window."""
    with _STORAGE_LOCK:
        try:
            session = folder.resolve()
            if folder.stat().st_mtime != mtime or any(p.parent == session for p in _ACTIVE_STAGES):
                return False
            shutil.rmtree(folder)
            return True
        except OSError:
            return False


def prune_outputs(
    root: Path, limits: AppLimits, *, keep: Path | None = None, now: float | None = None
) -> None:
    """Delete expired session folders, then idle ones (oldest first) while ``root`` is over its size cap.

    Only folders named like a session (``s_`` plus 32 hex digits) directly under ``root`` are deleted.
    ``keep`` (the caller's own session) is never deleted, and neither is any session used in the last
    15 minutes when freeing space.
    """
    now = time.time() if now is None else now
    expiry = now - limits.keep_hours * 3600
    live: list[tuple[float, Path]] = []
    for folder in _session_dirs(root):
        if keep is not None and folder.name == keep.name:
            continue
        try:
            mtime = folder.stat().st_mtime
        except OSError:
            continue
        if mtime < expiry:
            _remove_session(folder, mtime)
        else:
            live.append((mtime, folder))
    cap = limits.max_disk_mb * 1024 * 1024
    total = _tree_size(root) if root.is_dir() else 0
    for mtime, folder in sorted(live):
        if total <= cap:
            break
        if mtime > now - _ACTIVE_SECONDS:
            continue
        size = _tree_size(folder)
        if _remove_session(folder, mtime):
            total -= size


def disk_full(root: Path, limits: AppLimits) -> bool:
    return root.is_dir() and _tree_size(root) > limits.max_disk_mb * 1024 * 1024


def _publish_run(draft: Path, target: Path, limits: AppLimits) -> None:
    """Publish a complete directory under the storage lock, restoring the old run on error."""
    if not _local_dir(draft) or target.is_symlink() or (target.exists() and not _local_dir(target)):
        raise ValueError("Invalid run name.")
    older = sorted(
        (p for p in run_dirs(target.parent) if p != target),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    os.utime(draft)  # retention is based on completion, not the start of a long run
    previous = draft.parent / ".previous"
    if target.exists():
        target.rename(previous)
    try:
        draft.rename(target)
    except BaseException:
        if previous.exists():
            previous.rename(target)
        raise
    for old in older[max(0, limits.max_runs_per_session - 1) :]:
        shutil.rmtree(old, ignore_errors=True)


@contextmanager
def staged_run(session: Path, run_name: str, limits: AppLimits) -> Iterator[Path]:
    """Write privately, then publish as ``session / draft.name`` only on a clean exit.

    Each attempt gets its own hidden directory on the destination filesystem.
    A failed workflow never replaces a completed run or evicts an older one.
    """
    target = session / _safe_name(run_name)
    with _STORAGE_LOCK:
        session.mkdir(parents=True, exist_ok=True)
        if not _local_dir(session) or target.resolve().parent != session.resolve():
            raise ValueError("Invalid run folder.")
        stage = session / f".staging-{secrets.token_hex(8)}"
        stage.mkdir(mode=0o700)
        _ACTIVE_STAGES.add(stage.resolve())
    published = False
    try:
        draft = stage / target.name
        draft.mkdir()
        yield draft
        with _STORAGE_LOCK:
            _publish_run(draft, target, limits)
            published = True
    finally:
        with _STORAGE_LOCK:
            _ACTIVE_STAGES.discard(stage.resolve())
            # If even restoring the old run failed, keep its only copy for recovery.
            if not published and (stage / ".previous").exists():
                LOGGER.error("Could not restore the previous run. Backup retained at %s", stage)
            else:
                shutil.rmtree(stage, ignore_errors=True)


def new_run_dir(session: Path, run_name: str, limits: AppLimits) -> Path:
    """Immediately create an empty run for callers that require a published directory."""
    with staged_run(session, run_name, limits) as draft:
        return session / draft.name


_SLOTS_LOCK = threading.Lock()
_SLOTS: dict[int, threading.BoundedSemaphore] = {}


def _run_slots(limit: int) -> threading.BoundedSemaphore:
    """One process-wide semaphore per limit, shared by every browser session."""
    with _SLOTS_LOCK:
        if limit not in _SLOTS:
            _SLOTS[limit] = threading.BoundedSemaphore(limit)
        return _SLOTS[limit]


@contextmanager
def run_slot(limits: AppLimits, *, wait_seconds: float = 2.0) -> Iterator[bool]:
    """Yield True while holding one of the server's run slots, or False if none frees up in time."""
    slots = _run_slots(limits.max_concurrent_runs)
    acquired = slots.acquire(timeout=wait_seconds)
    try:
        yield acquired
    finally:
        if acquired:
            slots.release()
