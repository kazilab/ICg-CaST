"""Local data-source contracts, exercised using tiny files only."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from icg_cast.data_sources import (
    calibration_provenance_payload,
    load_aopdb_export,
    load_aopwiki_export,
    load_cosmic_sbs_matrix,
    load_ctd_chemical_gene_disease,
    load_gdc_manifest,
    load_lincs_signatures,
    load_sigprofiler_activities,
    load_toxcast_summary,
    map_aop_to_theory_graph,
    read_local_table,
    validate_calibration_provenance,
    validate_provenance_record,
)
from icg_cast.signatures import mutation_context_labels


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_aopwiki_loader_maps_local_edge_list_to_graph(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "aopwiki_edges.csv",
        [
            {"source": "DNA_adducts", "target": "mutation_rate", "relationship": "increases"},
            {"source": "mutation_rate", "target": "driver_acquisition", "relationship": "increases"},
        ],
    )

    bundle = load_aopwiki_export(path)
    graph = map_aop_to_theory_graph(bundle)

    assert bundle.metadata["adapter"] == "aopwiki"
    assert bundle.provenance["source_name"] == "AOP-Wiki"
    assert len(bundle.provenance["sha256"]) == 64
    assert graph.has_edge("DNA_adducts", "mutation_rate")
    assert graph.nodes["DNA_adducts"]["source_name"] == "AOP-Wiki"


def test_cosmic_loader_validates_96_channel_local_matrix(tmp_path: Path) -> None:
    labels = mutation_context_labels()
    path = tmp_path / "cosmic_sbs.csv"
    pd.DataFrame(
        {
            "context": labels,
            "SBS4": [1.0 / len(labels)] * len(labels),
            "SBS24": [2.0 / len(labels)] * len(labels),
        }
    ).to_csv(path, index=False)

    bundle = load_cosmic_sbs_matrix(path)

    assert bundle.metadata["adapter"] == "cosmic"
    assert bundle.metadata["n_contexts"] == 96
    assert bundle.metadata["n_signatures"] == 2
    assert bundle.data.shape == (96, 3)


def test_cosmic_loader_rejects_non_96_channel_matrix(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "bad_cosmic.csv",
        [
            {"context": "A[C>A]A", "SBS4": 1.0},
            {"context": "A[C>A]C", "SBS4": 1.0},
        ],
    )

    with pytest.raises(ValueError, match="96 contexts"):
        load_cosmic_sbs_matrix(path)


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("label", "  ", "distinct"),
        ("label", " x1 ", "distinct"),
        ("label", None, "missing"),
        ("SBS", None, "finite"),
        ("SBS", "inf", "finite"),
        ("SBS", -1, "non-negative"),
    ],
)
def test_cosmic_loader_rejects_invalid_channels(tmp_path, column, value, error):
    rows = [{"label": f"x{i}", "SBS": 1.0} for i in range(96)]
    rows[0][column] = value
    with pytest.raises(ValueError, match=error):
        load_cosmic_sbs_matrix(_write_csv(tmp_path / "matrix.csv", rows))


def test_cosmic_uses_first_column_by_default_and_checks_explicit_name(tmp_path):
    path = _write_csv(tmp_path / "cosmic.csv", [{"label": f"x{i}", "SBS": 2} for i in range(96)])
    bundle = load_cosmic_sbs_matrix(path)
    assert bundle.metadata["context_column"] == "label"
    assert bundle.data["SBS"].sum() == 192
    with pytest.raises(ValueError, match="typo"):
        load_cosmic_sbs_matrix(path, context_column="typo")
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="96 contexts"):
        load_cosmic_sbs_matrix(path)


def test_toxcast_loader_accepts_optional_mapping_file(tmp_path: Path) -> None:
    summary = _write_csv(
        tmp_path / "toxcast_summary.csv",
        [{"chemical_id": "DTXSID001", "assay": "DNA_damage", "hit_call": 1}],
    )
    mapping = _write_csv(
        tmp_path / "kcc_mapping.csv",
        [{"assay": "DNA_damage", "kcc_id": "KCC2", "evidence": "toy fixture"}],
    )

    bundle = load_toxcast_summary(summary, mapping_path=mapping)

    assert bundle.metadata["adapter"] == "toxcast"
    assert bundle.metadata["mapping_rows"] == 1
    assert bundle.data["chemical_id"].iloc[0] == "DTXSID001"


@pytest.mark.parametrize(
    ("loader", "name"),
    [
        (load_ctd_chemical_gene_disease, "ctd"),
        (load_gdc_manifest, "gdc"),
        (load_lincs_signatures, "lincs"),
        (load_sigprofiler_activities, "sigprofiler"),
    ],
)
def test_other_adapters_load_local_mock_tables(tmp_path, loader, name):
    path = _write_csv(tmp_path / "mock.csv", [{"id": "row1", "value": 1.5}])
    bundle = loader(path)
    assert bundle.metadata["adapter"] == name
    assert bundle.metadata["row_count"] == len(bundle.data) == 1
    assert bundle.provenance["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    if name in {"ctd", "sigprofiler"}:
        assert bundle.metadata["columns"] == ["id", "value"]
    if name == "gdc":
        assert "controlled-access" in bundle.metadata["controlled_access_warning"]


@pytest.mark.parametrize(
    "loader, key", [(load_lincs_signatures, "metadata"), (load_toxcast_summary, "mapping")]
)
def test_optional_inputs_are_described_separately(tmp_path, loader, key):
    source = _write_csv(tmp_path / "source.csv", [{"id": 1}])
    extra = _write_csv(tmp_path / "extra.csv", [{"label": "X"}, {"label": "Y"}])
    base = loader(source)
    bundle = loader(source, extra)
    assert base.metadata[f"{key}_rows"] == 0
    assert bundle.metadata[f"{key}_rows"] == 2
    assert bundle.metadata[f"{key}_columns"] == ["label"]
    assert bundle.provenance == base.provenance
    pd.testing.assert_frame_equal(bundle.data, base.data)


def test_aopdb_loader_can_read_local_sqlite_export(tmp_path: Path) -> None:
    path = tmp_path / "aopdb.sqlite"
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("create table edges (source text, target text)")
        con.execute("insert into edges values ('MIE', 'KE')")

    bundle = load_aopdb_export(path, table="edges")

    assert bundle.metadata["adapter"] == "aopdb"
    assert bundle.data.to_dict(orient="records") == [{"source": "MIE", "target": "KE"}]


def test_sqlite_selection_uses_catalog_names_and_skips_internal_tables(tmp_path):
    path = tmp_path / "source #1.sqlite"
    with closing(sqlite3.connect(path)) as con, con:
        con.execute('CREATE TABLE "z""nodes" (id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT)')
        con.execute('INSERT INTO "z""nodes" (label) VALUES (?)', ("X",))
        con.execute('CREATE VIEW labels AS SELECT label FROM "z""nodes"')
    original = path.read_bytes()
    bundle = load_aopdb_export(path)
    assert bundle.metadata["table"] == 'z"nodes'
    assert bundle.data["label"].tolist() == ["X"]
    pd.testing.assert_frame_equal(read_local_table(path, table='Z"nodes'), bundle.data)
    assert read_local_table(path, table="labels").to_dict("records") == [{"label": "X"}]
    for name in ("sqlite_sequence", "missing"):
        with pytest.raises(ValueError, match="unknown SQLite"):
            read_local_table(path, table=name)
    assert path.read_bytes() == original


def test_sqlite_table_option_requires_database(tmp_path):
    path = _write_csv(tmp_path / "source.csv", [{"id": 1}])
    with pytest.raises(ValueError, match="SQLite"):
        load_aopdb_export(path, table="nodes")


@pytest.mark.parametrize(
    "url", ["HTTPS://example.org/a.csv", Path("https://example.org/a.csv"), "s3://bucket/a"]
)
def test_adapters_reject_remote_paths(url):
    with pytest.raises(ValueError, match="local files only"):
        load_gdc_manifest(url)


def test_provenance_schema_validation_rejects_incomplete_records(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "mock.csv", [{"id": "row1", "value": 1.5}])
    bundle = load_lincs_signatures(path)

    assert validate_provenance_record(bundle.provenance)["source_name"].startswith("LINCS L1000")

    broken = dict(bundle.provenance)
    broken["sha256"] = "not-a-digest"
    with pytest.raises(ValueError, match="sha256"):
        validate_provenance_record(broken)


def test_calibration_provenance_payload_is_versioned(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "mock.csv", [{"id": "row1", "value": 1.5}])
    bundle = load_lincs_signatures(path)

    payload = calibration_provenance_payload(
        {"lincs": bundle.provenance},
        coefficient_updates={"n_updates": 1},
    )

    assert payload["schema_version"] == "0.1"
    assert payload["lincs"]["sha256"] == bundle.provenance["sha256"]
    assert payload["coefficient_updates"]["n_updates"] == 1
    assert validate_calibration_provenance(payload) == payload


@pytest.mark.parametrize(
    "change",
    [
        {"citation": None},
        {"license_notes": False},
        {"extra": "value"},
        {"local_file": "FTP://example.org/a"},
        {"retrieval_date": " "},
    ],
)
def test_provenance_record_rejects_invalid_fields(tmp_path, change):
    path = _write_csv(tmp_path / "test.csv", [{"value": 1}])
    valid = load_gdc_manifest(path).provenance
    with pytest.raises(ValueError, match=next(iter(change))):
        validate_provenance_record(valid | change)


@pytest.mark.parametrize("name", ["", "with spaces", "bad/key", 123, "schema_version", "coefficient_updates"])
def test_provenance_source_names_follow_schema(name):
    with pytest.raises(ValueError, match="source name"):
        calibration_provenance_payload({name: {}})


def test_provenance_requires_version_string_and_update_mapping():
    with pytest.raises(ValueError, match="schema_version"):
        validate_calibration_provenance({"schema_version": 0.1})
    with pytest.raises(ValueError, match="coefficient_updates"):
        calibration_provenance_payload({}, coefficient_updates=[])
