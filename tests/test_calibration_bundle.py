"""Check local inputs and saved calibration files at the public API boundary."""

import json

import pandas as pd
import pytest

from icg_cast import CalibrationBundle, build_calibration_bundle, load_calibration_bundle
from icg_cast.cli import main
from icg_cast.signatures import mutation_context_labels
from icg_cast.workflows.calibration import run_calibration


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"signature_labels": mutation_context_labels()}, "together"),
        ({"signature_profiles": {"S": [1] * 96}}, "together"),
        ({"archetype_kcc": {"X": [[0] * 5] * 2}}, "KCC"),
        ({"archetype_kcc": {"X": [None] * 10}}, "finite"),
        ({"archetype_kcc": []}, "archetype_kcc"),
        ({"graph_edges": ["A", "B"]}, "graph_edges"),
        ({"graph_node_attributes": {"A": []}}, "graph_node_attributes"),
        ({"provenance": None}, "provenance"),
        ({"transcript_module_priors": [{"module": "M"}]}, "mean_score"),
    ],
)
def test_invalid_bundles_cannot_replace_good_files_or_load(tmp_path, fields, message):
    path = CalibrationBundle().save(tmp_path / "bundle.json")
    previous = path.read_bytes()
    with pytest.raises(ValueError, match=message):
        CalibrationBundle(**fields).save(path)
    assert path.read_bytes() == previous
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_calibration_bundle(path)


@pytest.mark.parametrize("data", [[], {"signature_profile": {}}])
def test_invalid_json_shape_cannot_silently_load_as_empty_bundle(tmp_path, data):
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="calibration bundle"):
        load_calibration_bundle(path)


@pytest.mark.parametrize("values", [[[1] * 12] * 8, [-1] * 96, [0] * 96, [float("inf")] * 96])
def test_signature_profiles_require_one_finite_nonnegative_vector_with_mass(values):
    bundle = CalibrationBundle(signature_labels=mutation_context_labels(), signature_profiles={"S": values})
    with pytest.raises(ValueError, match="signature"):
        bundle.signature_profile_arrays()


def test_cosmic_selection_and_renames_cannot_drop_profiles_silently(tmp_path):
    path = tmp_path / "matrix.csv"
    data = pd.DataFrame({"context": mutation_context_labels(), "S": 1, "T": 2})
    data.to_csv(path, index=False)
    for columns in ([], ["S", "S"]):
        with pytest.raises(ValueError, match="signature"):
            build_calibration_bundle(cosmic_path=path, cosmic_signature_columns=columns)
    with pytest.raises(KeyError, match="unknown"):
        build_calibration_bundle(cosmic_path=path, cosmic_name_map={"missing": "S"})
    with pytest.raises(ValueError, match="duplicate"):
        run_calibration(output_dir=tmp_path / "results", cosmic_path=path, cosmic_name_map={"S": "T"})
    assert not (tmp_path / "results").exists()
    data.loc[1, "context"] = data.loc[0, "context"]
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="distinct"):
        build_calibration_bundle(cosmic_path=path)


@pytest.mark.parametrize("mapping", ["S=X,S=Y", "S=", "=S"])
def test_cli_rejects_repeated_or_blank_rename_entries(tmp_path, mapping):
    with pytest.raises(ValueError, match="COSMIC name map"):
        main(["calibrate", "--outdir", str(tmp_path), "--cosmic-name-map", mapping])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "option", ["cosmic_name_map", "lincs_module_map", "lincs_metadata_path", "toxcast_mapping", "aopdb_table"]
)
def test_mapping_or_metadata_requires_its_source(option):
    with pytest.raises(ValueError, match="_path is required"):
        build_calibration_bundle(**{option: "orphan"})


@pytest.mark.parametrize(
    "change", [{"n_genes": 0}, {"n_genes": 1.5}, {"n_genes": True}, {"mean_score": "NaN"}]
)
def test_invalid_module_priors_fail_before_export(tmp_path, change):
    row = {"perturbagen": "P", "module": "M", "mean_score": 1.0, **change}
    with pytest.raises(ValueError, match=next(iter(change))):
        CalibrationBundle(transcript_module_priors=[row]).save(tmp_path / "bundle.json")


def test_module_priors_can_omit_counts_for_simulation_but_must_be_unique(tmp_path):
    row = {"perturbagen": "P", "module": "M", "mean_score": 1.0}
    bundle = CalibrationBundle(transcript_module_priors=[row])
    path = bundle.save(tmp_path / "bundle.json")
    assert load_calibration_bundle(path) == bundle
    bundle.transcript_module_priors.append(dict(row))
    with pytest.raises(ValueError, match="duplicate"):
        bundle.save(path)
