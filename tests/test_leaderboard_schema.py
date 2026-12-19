from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from icg_cast.benchmark import (
    LeaderboardEntry,
    LeaderboardSchemaError,
    append_entry,
    load_leaderboard,
    validate_leaderboard_entry,
    write_leaderboard,
)


def _entry() -> LeaderboardEntry:
    return LeaderboardEntry(
        variant_name="linear_lowhet",
        variant_hash="abc123def456",
        model_name="smoke-model",
        package_version="0.0-test",
        submitted_at="2026-05-15T00:00:00+00:00",
        auroc=0.8,
        r2_mean=0.7,
        conformity=0.9,
        auroc_target=0.75,
        transfer_gap=0.05,
        composite=0.8,
        benchmark_version="0.1.0",
        coefficient_digest="d" * 64,
        oracle_version="v1.0",
        benchmark_identity_hash="e" * 16,
        conformity_rule="fixed-responsive-v1",
    )


def test_leaderboard_write_and_load_validate_schema(tmp_path: Path) -> None:
    entry = _entry()
    csv_path, json_path = write_leaderboard([entry], str(tmp_path))

    assert Path(csv_path).exists()
    loaded = load_leaderboard(json_path)

    assert len(loaded) == 1
    assert loaded[0].schema_version == "0.2"
    assert loaded[0].coefficient_digest == entry.coefficient_digest
    assert loaded[0].variant_hash == entry.variant_hash


def test_leaderboard_rejects_unsupported_schema_version(tmp_path: Path) -> None:
    entry = replace(_entry(), schema_version="9.9")

    with pytest.raises(LeaderboardSchemaError, match="unsupported leaderboard schema_version"):
        validate_leaderboard_entry(entry)

    with pytest.raises(LeaderboardSchemaError, match="unsupported leaderboard schema_version"):
        append_entry(entry, str(tmp_path))


def test_load_leaderboard_fails_closed_when_migration_missing(tmp_path: Path) -> None:
    path = tmp_path / "leaderboard.json"
    payload = [_entry().__dict__ | {"schema_version": "0.0"}]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(LeaderboardSchemaError, match="no migration registered"):
        load_leaderboard(path)


def test_entry_without_identity_is_rejected() -> None:
    with pytest.raises(LeaderboardSchemaError, match="coefficient_digest must be non-empty"):
        validate_leaderboard_entry(replace(_entry(), coefficient_digest=""))


def test_schema_01_rows_migrate_with_unrecorded_identity(tmp_path: Path) -> None:
    from icg_cast.benchmark.leaderboard import IDENTITY_FIELDS, UNRECORDED

    row = {k: v for k, v in _entry().__dict__.items() if k not in IDENTITY_FIELDS}
    row["schema_version"] = "0.1"
    path = tmp_path / "leaderboard.json"
    path.write_text(json.dumps([row]), encoding="utf-8")
    (loaded,) = load_leaderboard(path)
    assert loaded.schema_version == "0.2"
    assert all(getattr(loaded, name) == UNRECORDED for name in IDENTITY_FIELDS)


def test_entry_from_result_carries_benchmark_identity() -> None:
    from icg_cast.benchmark import load_variant, run_benchmark
    from icg_cast.benchmark.identity import benchmark_identity

    result = run_benchmark(
        load_variant("misspecified_signs"), "m", "0", {"intervention_conformity": {"conformity_score": 1.0}}
    )
    entry = validate_leaderboard_entry(LeaderboardEntry.from_result(result))
    identity = benchmark_identity("misspecified_signs")
    assert entry.coefficient_digest == identity.coefficient_digest
    assert entry.benchmark_identity_hash == identity.identity_hash
    assert entry.conformity_rule == "fixed-responsive-v1"


def test_from_result_never_invents_or_transplants_benchmark_identity() -> None:
    from icg_cast.benchmark import load_variant, run_benchmark

    result = run_benchmark(load_variant("linear_lowhet"), "m", "0", {})
    with pytest.raises(LeaderboardSchemaError, match="missing recorded"):
        LeaderboardEntry.from_result(replace(result, benchmark_identity={}))
    with pytest.raises(LeaderboardSchemaError, match="scored variant"):
        LeaderboardEntry.from_result(replace(result, variant_hash="another"))
    result.benchmark_identity["coefficient_digest"] = None
    with pytest.raises(LeaderboardSchemaError, match="coefficient_digest"):
        LeaderboardEntry.from_result(result)


@pytest.mark.parametrize(
    ("name", "value"),
    [("coefficient_digest", None), ("model_name", False), ("auroc", "bad"), ("auroc", math.inf)],
)
def test_mapping_and_dataclass_reject_the_same_invalid_fields(name: str, value: object) -> None:
    invalid = replace(_entry(), **{name: value})
    for row in (invalid, vars(invalid)):
        with pytest.raises(LeaderboardSchemaError, match=name):
            validate_leaderboard_entry(row)


def test_append_upgrades_both_files_and_keeps_unscored_tasks(tmp_path: Path) -> None:
    from icg_cast.benchmark.leaderboard import IDENTITY_FIELDS, UNRECORDED

    entry = replace(_entry(), auroc_target=math.nan, extra={"seed": 3})
    row = {k: v for k, v in vars(entry).items() if k not in IDENTITY_FIELDS}
    row["schema_version"] = "0.1"
    csv_path = tmp_path / "leaderboard.csv"
    json_path = tmp_path / "leaderboard.json"
    json_path.write_text(json.dumps([row]), encoding="utf-8")
    row.pop("extra")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    append_entry(_entry(), str(tmp_path))
    append_entry(entry, str(tmp_path))
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(rows) == len(raw) == 3
    assert all(r["schema_version"] == "0.2" and None not in r for r in rows)
    assert rows[0]["coefficient_digest"] == raw[0]["coefficient_digest"] == UNRECORDED
    assert raw[0]["auroc_target"] is None
    assert raw[0]["extra"] == {"seed": 3}
    assert math.isnan(load_leaderboard(json_path)[0].auroc_target)


@pytest.mark.parametrize("bad_history", ["{", "[null]", "[]"])
def test_append_failure_leaves_existing_files_intact(tmp_path: Path, bad_history: str) -> None:
    csv_path, json_path = map(Path, write_leaderboard([_entry()], str(tmp_path)))
    before = csv_path.read_bytes()
    json_path.write_text(bad_history, encoding="utf-8")
    with pytest.raises(LeaderboardSchemaError):
        append_entry(_entry(), str(tmp_path))
    assert csv_path.read_bytes() == before
    assert json_path.read_text(encoding="utf-8") == bad_history


def test_failed_json_replacement_restores_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = [Path(p) for p in write_leaderboard([_entry()], str(tmp_path))]
    before = [p.read_bytes() for p in paths]
    original_replace = Path.replace

    def fail_json(source: Path, target: Path) -> Path:
        if target == paths[1]:
            raise PermissionError("locked")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_json)
    with pytest.raises(PermissionError, match="locked"):
        append_entry(_entry(), str(tmp_path))
    assert [p.read_bytes() for p in paths] == before
