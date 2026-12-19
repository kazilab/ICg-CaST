"""ICg-Bench leaderboard schema and persistence helpers.

A leaderboard entry records summary scores and the benchmark identity at
scoring time. Keep run settings and the model alongside these files for replay.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .scoring import BenchmarkResult, score_summary

LEADERBOARD_SCHEMA_VERSION = "0.2"
SUPPORTED_LEADERBOARD_SCHEMA_VERSIONS = (LEADERBOARD_SCHEMA_VERSION,)

#: Fields added in schema 0.2. A 0.2 entry must fill them; entries migrated
#: from 0.1 carry :data:`UNRECORDED` because their identity was never stored.
IDENTITY_FIELDS: tuple[str, ...] = (
    "benchmark_version",
    "coefficient_digest",
    "oracle_version",
    "benchmark_identity_hash",
    "conformity_rule",
)
UNRECORDED = "unrecorded (migrated from schema 0.1)"


@dataclass
class LeaderboardEntry:
    """One leaderboard row."""

    variant_name: str
    variant_hash: str
    model_name: str
    package_version: str
    submitted_at: str
    schema_version: str = LEADERBOARD_SCHEMA_VERSION
    auroc: float = float("nan")
    r2_mean: float = float("nan")
    conformity: float = float("nan")
    auroc_target: float = float("nan")
    transfer_gap: float = float("nan")
    composite: float = float("nan")
    notes: str = ""
    benchmark_version: str = ""
    coefficient_digest: str = ""
    oracle_version: str = ""
    benchmark_identity_hash: str = ""
    conformity_rule: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_result(cls, result: BenchmarkResult) -> LeaderboardEntry:
        from ..conformity import CONFORMITY_RULE_ID

        identity = result.benchmark_identity
        if not identity:
            raise LeaderboardSchemaError("missing recorded benchmark identity. Score new runs with run_benchmark")
        if (identity.get("variant_name"), identity.get("variant_config_hash")) != (
            result.variant_name, result.variant_hash,
        ):
            raise LeaderboardSchemaError("recorded benchmark identity does not match the scored variant")
        for key in ("benchmark_version", "coefficient_digest", "oracle_version", "identity_hash"):
            value = identity.get(key)
            if not isinstance(value, str) or not value.strip():
                raise LeaderboardSchemaError(f"recorded benchmark identity requires {key}")
        summary = score_summary(result)
        return cls(
            benchmark_version=str(identity["benchmark_version"]),
            coefficient_digest=str(identity["coefficient_digest"]),
            oracle_version=str(identity["oracle_version"]),
            benchmark_identity_hash=str(identity["identity_hash"]),
            conformity_rule=CONFORMITY_RULE_ID if result.intervention_conformity else "not scored",
            variant_name=result.variant_name,
            variant_hash=result.variant_hash,
            model_name=result.model_name,
            package_version=result.package_version,
            submitted_at=datetime.now(timezone.utc).isoformat(),
            auroc=summary["auroc"],
            r2_mean=summary["r2_mean"],
            conformity=summary["conformity"],
            auroc_target=summary["auroc_target"],
            transfer_gap=summary["transfer_gap"],
            composite=summary["composite"],
            notes=result.notes,
        )


class LeaderboardSchemaError(ValueError):
    """Raised when a leaderboard file or entry does not match the active schema."""


_DESCRIPTORS = ("submitted_at", "variant_name", "variant_hash", "model_name", "package_version")
_SCORES = ("auroc", "r2_mean", "conformity", "auroc_target", "transfer_gap", "composite")
_FIELDS = ("schema_version", *_DESCRIPTORS, *_SCORES, "notes", *IDENTITY_FIELDS)


def validate_leaderboard_entry(entry: LeaderboardEntry | dict[str, Any]) -> LeaderboardEntry:
    """Validate one leaderboard entry and return it as a dataclass."""
    if isinstance(entry, LeaderboardEntry):
        entry = vars(entry)
    if not isinstance(entry, dict):
        raise LeaderboardSchemaError("leaderboard entry must be a LeaderboardEntry or mapping")
    missing = [name for name in _FIELDS if name not in entry]
    if missing:
        raise LeaderboardSchemaError(f"leaderboard entry missing fields: {missing}")
    if entry["schema_version"] != LEADERBOARD_SCHEMA_VERSION:
        raise LeaderboardSchemaError(
            f"unsupported leaderboard schema_version {entry['schema_version']!r}; "
            f"expected {LEADERBOARD_SCHEMA_VERSION!r}"
        )
    for name in (*_DESCRIPTORS, *IDENTITY_FIELDS):
        if not isinstance(entry[name], str) or not entry[name].strip():
            raise LeaderboardSchemaError(f"leaderboard entry {name} must be non-empty text")
    if not isinstance(entry["notes"], str) or not isinstance(entry.get("extra", {}), dict):
        raise LeaderboardSchemaError("leaderboard notes must be text and extra must be an object")

    fields = {name: entry[name] for name in _FIELDS}
    for name in _SCORES:
        value = fields[name]
        try:
            # Missing task scores are null in JSON and NaN in Python and legacy files.
            score = math.nan if value is None else float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise LeaderboardSchemaError(f"invalid leaderboard score {name}") from exc
        if isinstance(value, bool) or math.isinf(score):
            raise LeaderboardSchemaError(f"invalid leaderboard score {name}")
        fields[name] = score
    return LeaderboardEntry(**fields, extra=dict(entry.get("extra", {})))


def migrate_leaderboard_entries(
    entries: list[dict[str, Any]],
    *,
    target_version: str = LEADERBOARD_SCHEMA_VERSION,
) -> list[dict[str, Any]]:
    """Migrate raw leaderboard rows to ``target_version``.

    Migrations are explicit and stepwise. 0.1 -> 0.2 adds the benchmark
    identity fields with the value :data:`UNRECORDED`: a 0.1 row never stored
    its coefficient digest or conformity rule, and none is inferred.
    """
    migrated: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise LeaderboardSchemaError("leaderboard rows must be objects")
        version = str(entry.get("schema_version", ""))
        if version == "0.1" and target_version == "0.2":
            upgraded = dict(entry)
            upgraded.update({name: UNRECORDED for name in IDENTITY_FIELDS})
            upgraded["schema_version"] = "0.2"
            migrated.append(upgraded)
            continue
        if version == target_version:
            migrated.append(dict(entry))
            continue
        raise LeaderboardSchemaError(
            f"no migration registered from leaderboard schema_version {version!r} "
            f"to {target_version!r}"
        )
    return migrated


def load_leaderboard(path: str | os.PathLike[str]) -> list[LeaderboardEntry]:
    """Load and validate a leaderboard JSON file."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LeaderboardSchemaError(f"invalid leaderboard JSON: {exc}") from exc
    if not isinstance(raw, list):
        raise LeaderboardSchemaError("leaderboard JSON must contain a list of entries")
    migrated = migrate_leaderboard_entries(raw)
    return [validate_leaderboard_entry(entry) for entry in migrated]


def _shared_row(entry: LeaderboardEntry) -> dict[str, Any]:
    """Normalize unscored tasks to null for JSON and history comparisons."""
    row = {name: getattr(entry, name) for name in _FIELDS}
    for name in _SCORES:
        if math.isnan(row[name]):
            row[name] = None
    return row


def _load_csv(path: Path) -> list[LeaderboardEntry]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        try:
            header = reader.fieldnames or []
            supported = (set(_FIELDS), set(_FIELDS) - set(IDENTITY_FIELDS))
            if len(set(header)) != len(header) or set(header) not in supported:
                raise LeaderboardSchemaError("unrecognized leaderboard CSV header")
            rows = list(reader)
        except csv.Error as exc:
            raise LeaderboardSchemaError(f"invalid leaderboard CSV: {exc}") from exc
    if any(None in row or None in row.values() for row in rows):
        raise LeaderboardSchemaError("leaderboard CSV rows do not match the header")
    return [validate_leaderboard_entry(row) for row in migrate_leaderboard_entries(rows)]


def append_entry(entry: LeaderboardEntry, outdir: str) -> tuple[str, str]:
    """Append to a validated history, migrating CSV and JSON together when needed."""
    csv_path = Path(outdir) / "leaderboard.csv"
    json_path = Path(outdir) / "leaderboard.json"
    history = load_leaderboard(json_path) if json_path.exists() else None
    if csv_path.exists():
        csv_entries = _load_csv(csv_path)
        if history is None:
            history = csv_entries
        elif [_shared_row(e) for e in history] != [_shared_row(e) for e in csv_entries]:
            raise LeaderboardSchemaError("leaderboard CSV and JSON histories disagree")
    return write_leaderboard([*(history or []), entry], outdir)


def write_leaderboard(entries: list[LeaderboardEntry], outdir: str) -> tuple[str, str]:
    """Replace the leaderboard files with `entries`.

    Useful for regenerating from a list of results during CI.
    """
    entries = [validate_leaderboard_entry(entry) for entry in entries]
    root = Path(outdir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "leaderboard.csv"
    json_path = root / "leaderboard.json"
    with TemporaryDirectory(dir=root) as temp:
        staged_csv = Path(temp) / csv_path.name
        staged_json = Path(temp) / json_path.name
        with staged_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_FIELDS)
            writer.writeheader()
            for entry in entries:
                writer.writerow({key: getattr(entry, key) for key in _FIELDS})
        with staged_json.open("w", encoding="utf-8") as f:
            rows = [_shared_row(e) | {"extra": e.extra} for e in entries]
            json.dump(rows, f, indent=2, default=str, allow_nan=False)

        # A locked second file must not leave the CSV ahead of the JSON.
        previous = Path(temp) / "previous.csv"
        if csv_path.exists():
            shutil.copy2(csv_path, previous)
        staged_csv.replace(csv_path)
        try:
            staged_json.replace(json_path)
        except OSError:
            if previous.exists():
                previous.replace(csv_path)
            else:
                csv_path.unlink()
            raise
    return str(csv_path), str(json_path)
