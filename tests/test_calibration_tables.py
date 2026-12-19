"""Input and mapping checks using tiny, local calibration tables."""

from pathlib import Path

import pandas as pd
import pytest

from icg_cast import KCC_NAMES
from icg_cast.calibration import (
    calibrate_kcc_priors_from_toxcast,
    calibrate_transcript_modules_from_lincs,
)
from icg_cast.data_sources import load_lincs_signatures, load_toxcast_summary


def test_lincs_counts_each_mapping_once_and_keeps_distinct_modules(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    path.write_text("p,g,s,gene_key\nP , A,1,extra\nP,B,-3,extra\n", encoding="utf-8")
    bundle = load_lincs_signatures(path)
    bundle.data["s"] = bundle.data["s"].astype(str)
    mapping = pd.DataFrame({"id": ["A", "A", "B ", "A"], "group": ["X", " X", "X", "Y"]})
    original = bundle.data.copy()

    result = calibrate_transcript_modules_from_lincs(bundle, mapping, "p", "g", "s", "id", "group")

    assert result.to_dict("records") == [
        {"perturbagen": "P", "module": "X", "mean_score": -1.0, "n_genes": 2},
        {"perturbagen": "P", "module": "Y", "mean_score": 1.0, "n_genes": 1},
    ]
    pd.testing.assert_frame_equal(bundle.data, original)


def test_toxcast_deduplicates_resolved_kcc_aliases_per_assay(tmp_path: Path) -> None:
    path = tmp_path / "hits.csv"
    path.write_text("c,a,h,_assay\n C,A ,0.5,extra\nC,B,0,extra\n", encoding="utf-8")
    bundle = load_toxcast_summary(path)
    mapping = pd.DataFrame(
        {
            "id": ["A", "A", "B", "A"],
            "target": ["kcc 2", KCC_NAMES[1], f"kcc2_{KCC_NAMES[1]}", "label (KCC10)"],
        }
    )
    original = mapping.copy()

    priors = calibrate_kcc_priors_from_toxcast(bundle, mapping, "c", "a", "h", "id", "target")

    assert priors == {"C": (0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5)}
    pd.testing.assert_frame_equal(mapping, original)


def test_toxcast_rejects_chemical_keys_that_collide_as_text(tmp_path: Path) -> None:
    path = tmp_path / "hits.csv"
    path.write_text("chemical_id,assay,hit_call\nC,A,1\nD,A,0\n", encoding="utf-8")
    bundle = load_toxcast_summary(path)
    bundle.data["chemical_id"] = [1, "1"]
    with pytest.raises(ValueError, match="chemical_id"):
        calibrate_kcc_priors_from_toxcast(bundle, pd.DataFrame({"assay": ["A"], "kcc_id": ["KCC1"]}))


def test_lincs_rejects_nonfinite_mean_from_extreme_scores(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    path.write_text("perturbagen,gene,score\nP,A,1e308\nP,B,1e308\n", encoding="utf-8")
    mapping = pd.DataFrame({"gene": ["A", "B"], "module": ["X", "X"]})
    with pytest.raises(ValueError, match="mean_score"):
        calibrate_transcript_modules_from_lincs(load_lincs_signatures(path), mapping)


@pytest.mark.parametrize("score", ["", "invalid", "nan", "-inf", "inf"])
def test_lincs_rejects_bad_scores_before_averaging(tmp_path: Path, score: str) -> None:
    path = tmp_path / "scores.csv"
    path.write_text(f"perturbagen,gene,score\nP,A,1\nP,B,{score}\n", encoding="utf-8")
    mapping = pd.DataFrame({"gene": ["A", "B"], "module": ["X", "X"]})
    with pytest.raises(ValueError, match="score"):
        calibrate_transcript_modules_from_lincs(load_lincs_signatures(path), mapping)


@pytest.mark.parametrize("hit", ["", "invalid", "nan", "-inf", "inf", "-0.1", "1.1"])
def test_toxcast_rejects_bad_hits_instead_of_clipping(tmp_path: Path, hit: str) -> None:
    path = tmp_path / "hits.csv"
    path.write_text(f"chemical_id,assay,hit_call\nC,A,1\nC,B,{hit}\n", encoding="utf-8")
    mapping = pd.DataFrame({"assay": ["A", "B"], "kcc_id": ["KCC1", "KCC1"]})
    with pytest.raises(ValueError, match="hit_call"):
        calibrate_kcc_priors_from_toxcast(load_toxcast_summary(path), mapping)


@pytest.mark.parametrize("bad_id", ["preKCC1", "KCC1XYZ", "KCC0", "KCC11", "KCC1/KCC2", "KCC2.3", None])
def test_toxcast_rejects_partial_or_ambiguous_mappings(tmp_path: Path, bad_id: str | None) -> None:
    path = tmp_path / "hits.csv"
    path.write_text("chemical_id,assay,hit_call\nC,A,1\n", encoding="utf-8")
    mapping = pd.DataFrame({"assay": ["A", "A"], "kcc_id": ["KCC1", bad_id]})
    with pytest.raises(ValueError, match="kcc_id"):
        calibrate_kcc_priors_from_toxcast(load_toxcast_summary(path), mapping)


@pytest.mark.parametrize("identifier", [None, "  "])
def test_missing_identifiers_cannot_join_or_disappear(tmp_path: Path, identifier: str | None) -> None:
    path = tmp_path / "scores.csv"
    path.write_text("perturbagen,gene,score\nP,A,1\n", encoding="utf-8")
    bundle = load_lincs_signatures(path)
    mapping = pd.DataFrame({"gene": ["A"], "module": [identifier]})
    with pytest.raises(ValueError, match="module"):
        calibrate_transcript_modules_from_lincs(bundle, mapping)

    path = tmp_path / "hits.csv"
    path.write_text("chemical_id,assay,hit_call\nC,A,1\n", encoding="utf-8")
    hits = load_toxcast_summary(path)
    hits.data["assay"] = identifier
    with pytest.raises(ValueError, match="assay"):
        calibrate_kcc_priors_from_toxcast(hits, pd.DataFrame({"assay": [identifier], "kcc_id": ["KCC1"]}))
