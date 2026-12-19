"""Coefficient overlay checks using small synthetic registries and bundles."""

import json

import pytest

from icg_cast.calibration import CalibrationBundle, calibrated_registry_from_bundle
from icg_cast.coefficients import CoefficientCard, CoefficientRegistry


def test_toxcast_preserves_signatures_and_distinguishes_additions_from_upgrades() -> None:
    signature = CoefficientCard("archetypes.known.signature", "original", evidence_level="E1")
    vector = CoefficientCard("archetypes.known.kcc", [0.5] * 10, evidence_level="E4")
    base = CoefficientRegistry([signature, vector])
    bundle = CalibrationBundle(archetype_kcc={"known": [0.0] * 10, "new": [0.0] * 10})

    updated, summary = calibrated_registry_from_bundle(base, bundle)

    assert updated.card(signature.name) == signature
    assert base.card(vector.name) == vector
    assert summary["evidence_upgrade_count"] == 1
    assert summary["e1_e3_after"] - summary["e1_e3_before"] == 2
    records = {row["coefficient"]: row for row in summary["updates"]}
    assert summary["n_updates"] == len(records) == 3
    assert records[vector.name]["old_value"] == [0.5] * 10
    assert records["archetypes.new.kcc"]["old_value"] is None
    fallback = records["archetypes.new.signature"]
    assert fallback["new_value"] == updated.get_str("archetypes.new.signature") == "aging"
    assert fallback["evidence_level"] == "E5"
    assert "synthetic" in fallback["source"].lower()
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary


def test_lincs_records_previous_values_and_scales_by_module_mean() -> None:
    prior = CoefficientCard("calibration.lincs.a.demo.mean_score", 3.0, evidence_level="E3")
    weight = CoefficientCard("omics.transcript.demo.mock_coeff", 2.0)
    base = CoefficientRegistry([prior, weight])
    bundle = CalibrationBundle(
        transcript_module_priors=[
            {"perturbagen": "A", "module": "demo", "mean_score": 0.0, "n_genes": 1},
            {"perturbagen": "B", "module": "demo", "mean_score": 2.0, "n_genes": 2},
        ]
    )

    updated, summary = calibrated_registry_from_bundle(base, bundle)

    records = {row["coefficient"]: row for row in summary["updates"]}
    assert records[prior.name]["old_value"] == 3.0
    assert records[prior.name]["new_value"] == 0.0
    assert updated.get(weight.name) == pytest.approx(2.0 * 1.075)
    assert summary["evidence_upgrade_count"] == 1


@pytest.mark.parametrize("source", ["toxcast", "lincs"])
def test_normalized_name_collisions_fail_before_overwriting_cards(source: str) -> None:
    names = ("sample one", "sample-one")
    if source == "toxcast":
        bundle = CalibrationBundle(archetype_kcc={name: [0.0] * 10 for name in names})
    else:
        bundle = CalibrationBundle(
            transcript_module_priors=[
                {"perturbagen": name, "module": "demo", "mean_score": 1.0, "n_genes": 2} for name in names
            ]
        )
    with pytest.raises(ValueError, match="sample_one"):
        calibrated_registry_from_bundle(CoefficientRegistry([]), bundle)


@pytest.mark.parametrize("values", [[0.0] * 9, [1.01] * 10, [float("nan")] * 10])
def test_overlay_validates_vectors_instead_of_clipping(values: list[float]) -> None:
    with pytest.raises(ValueError):
        calibrated_registry_from_bundle(
            CoefficientRegistry([]), CalibrationBundle(archetype_kcc={"A": values})
        )


def test_overlay_requires_gene_counts_for_lincs_prior_cards() -> None:
    row = {"perturbagen": "A", "module": "demo", "mean_score": 1.0}
    with pytest.raises(ValueError, match="n_genes"):
        calibrated_registry_from_bundle(
            CoefficientRegistry([]), CalibrationBundle(transcript_module_priors=[row])
        )


def test_overlay_rejects_malformed_edge_records() -> None:
    with pytest.raises(ValueError, match="graph_edges"):
        calibrated_registry_from_bundle(CoefficientRegistry([]), CalibrationBundle(graph_edges=[None]))


def test_aopwiki_uses_opposite_endpoints_and_skips_invalid_confidence() -> None:
    first = CoefficientCard("dynamics.ros.input_kcc1_slope", 2.0)
    fifth = CoefficientCard("dynamics.ros.input_kcc5_slope", 3.0)
    base = CoefficientRegistry([first, fifth])
    bundle = CalibrationBundle(
        graph_edges=[
            {"source": "other", "target": "oxidative_stress"},
            {"source": "KCC1", "target": "ROS", "confidence": "nan", "weight": "high"},
            {"source": "ROS", "target": "kcc5_oxidative_stress", "confidence": "inf"},
        ]
    )

    updated, summary = calibrated_registry_from_bundle(base, bundle)

    assert summary["n_updates"] == 2
    assert updated.get(first.name) == pytest.approx(2.0 * 1.20)
    assert updated.get(fifth.name) == pytest.approx(3.0 * 1.05)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
