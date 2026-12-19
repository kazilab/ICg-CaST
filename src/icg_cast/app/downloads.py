"""Isolate each session's file and ZIP downloads until the visitor clicks."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

# ZIPs are generated in memory on click. Larger runs still offer individual files.
MAX_ZIP_INPUT_MB = 128


@dataclass(frozen=True)
class RunFile:
    path: Path
    size: int
    modified_ns: int


def run_files(session: Path, run: Path) -> list[RunFile]:
    """Only enumerate regular files under a direct, non-linked session run."""
    if run.name.startswith(".") or run.parent != session or session.is_symlink() or run.is_symlink() or not run.is_dir():
        return []
    try:
        base = run.resolve()
        if base.parent != session.resolve():
            return []
        files = []
        for path in sorted(run.rglob("*")):
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(base):
                continue
            name = path.relative_to(run).as_posix()
            if "\\" in name or ":" in name:
                continue
            stat = path.stat()
            files.append(RunFile(path, stat.st_size, stat.st_mtime_ns))
        return files
    except OSError:
        # A concurrent cleanup can remove a session between listing and stat.
        return []


def zip_available(files: list[RunFile]) -> bool:
    return bool(files) and sum(file.size for file in files) <= MAX_ZIP_INPUT_MB * 1024**2


def download_file(session: Path, run: Path, file: RunFile) -> bytes:
    """A user may click a download after the run has been replaced or pruned."""
    if file not in run_files(session, run):
        raise FileNotFoundError("This file has changed or expired. Refresh the run list.")
    with file.path.open("rb") as source:
        data = source.read(file.size + 1)
    if len(data) != file.size or file.path.stat().st_mtime_ns != file.modified_ns:
        raise OSError("This file changed during download. Refresh the run list.")
    return data


def download_zip(session: Path, run: Path, files: list[RunFile]) -> bytes:
    """Package one complete snapshot, with no server paths or extra files on disk."""
    if not zip_available(files):
        raise ValueError("This run is empty or too large for a ZIP download.")
    if files != run_files(session, run):
        raise FileNotFoundError("This run has changed or expired. Refresh the run list.")
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for file in files:
            name = file.path.relative_to(run).as_posix()
            with file.path.open("rb") as source, archive.open(name, "w") as target:
                remaining = file.size
                while remaining:
                    chunk = source.read(min(remaining, 1024**2))
                    if not chunk:
                        raise OSError("This file changed during download. Refresh the run list.")
                    target.write(chunk)
                    remaining -= len(chunk)
    if files != run_files(session, run):
        raise OSError("This run changed during download. Refresh the run list.")
    return buffer.getvalue()
