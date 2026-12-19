"""Regression checks for the app's run files and retained display data."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
import pytest

from icg_cast import cli, counterfactuals, models
from icg_cast._branding import COHORT_FILENAME
from icg_cast.app import workflows
from icg_cast.workflows import baselines

SIMULATION = {
    "n": 140,
    "months": 12,
    "seed": 7,
    "event_hazard_scale": 0.15,
    "coefficient_mode": "point",
    "coefficient_seed": None,
}
TARGET = "future_cancer_transition_event"


def test_model_card_uses_both_model_name_and_feature_set(tmp_path: Path) -> None:
    metrics = pd.DataFrame(
        [
            ("transcriptomic", "extra_trees", 0.99, 0.93, 0.08),
            ("multiomics_plus_qAOP", "extra_trees", 0.95, 0.91, 0.12),
            ("multiomics_plus_qAOP", "random_forest", 0.92, 0.90, 0.15),
        ],
        columns=["feature_set", "model", "roc_auc", "average_precision", "brier_score"],
    )
    bundle = {
        "model_name": "extra_trees",
        "feature_set": "multiomics_plus_qAOP",
        "feature_columns": ["tx_1"],
        "target": TARGET,
    }
    tests = pd.DataFrame({"expected_direction": [-1], "observed_direction": [-1]})
    with patch.object(baselines, "train_baselines", return_value=(metrics, pd.DataFrame(), tests, bundle)):
        baselines.run_training(pd.DataFrame(), tmp_path, seed=7, target=TARGET, test_size=0.3, plots=False)
    card = (tmp_path / "model_card.md").read_text(encoding="utf-8")
    assert "- ROC AUC: 0.95" in card
    assert "- average precision: 0.91" in card
    assert "- Brier score: 0.12" in card


@pytest.fixture
def single_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep training, prediction and the split real without fitting all the tree ensembles.
    baselines = models._baseline_models
    monkeypatch.setattr(
        models, "_baseline_models", lambda seed: {"logistic_l2": baselines(seed)["logistic_l2"]}
    )


def test_demo_reuses_heldout_diagnostics_and_exports_full_bundle(tmp_path: Path, single_model) -> None:
    outdir = tmp_path / ".staging" / "token" / "demo"
    final = tmp_path / "demo"
    outdir.mkdir(parents=True)
    (outdir / "unrelated.txt").write_text("keep", encoding="utf-8")
    (outdir / "evaluation_model_card.md").write_text("Full-cohort evaluation", encoding="utf-8")
    (outdir / "streamlit_run_manifest.json").write_text("{}", encoding="utf-8")
    with patch.object(
        counterfactuals, "counterfactual_tests", wraps=counterfactuals.counterfactual_tests
    ) as tests:
        result = workflows._demo(
            **SIMULATION,
            target=TARGET,
            test_size=0.3,
            plots=True,
            outdir=outdir,
            final_outdir=final,
        )
        tests.assert_called_once()

    assert not final.exists()
    metadata = json.loads((outdir / "simulation_metadata.json").read_text(encoding="utf-8"))
    assert metadata["outdir"] == str(final)
    manifest = json.loads((outdir / "streamlit_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["outputs"] == sorted(
        p.name for p in outdir.iterdir() if p.name not in {"streamlit_run_manifest.json", "unrelated.txt"}
    )
    assert (outdir / "unrelated.txt").read_text(encoding="utf-8") == "keep"
    assert "evaluation_model_card.md" in manifest["outputs"]
    card = (outdir / "evaluation_model_card.md").read_text(encoding="utf-8")
    assert "stored test split" in card and "Full-cohort" not in card
    assert f"- ROC AUC: {result['evaluate']['metrics'].iloc[0]['roc_auc']}" in card

    simulation = result["simulate"]
    assert "cohort" not in simulation and "outdir" not in simulation
    assert simulation["trajectories"]
    assert all(list(frame) == ["month", "latent_risk"] for frame in simulation["trajectories"].values())
    cohort = pd.read_csv(outdir / COHORT_FILENAME)
    assert simulation["summary"]["events"] == cohort[TARGET].sum()
    bundle = joblib.load(outdir / "model_bundle.joblib")
    assert result["train"]["bundle"] == {
        "model_name": bundle["model_name"],
        "feature_set": bundle["feature_set"],
        "target": TARGET,
        "n_train": len(bundle["train_index"]),
        "n_test": len(bundle["test_index"]),
    }
    metrics, calibration, _, _ = models.evaluate_bundle(cohort, bundle)
    pd.testing.assert_frame_equal(result["evaluate"]["metrics"], metrics)
    pd.testing.assert_frame_equal(result["evaluate"]["calibration"], calibration)
    for name in ("counterfactual_tests.csv", "biological_coherence.csv"):
        assert (outdir / name).read_bytes() == (outdir / f"evaluation_{name}").read_bytes()


def test_full_cohort_evaluation_recomputes_diagnostics(tmp_path: Path, single_model) -> None:
    sim = workflows._simulate(**SIMULATION, plots=False, outdir=tmp_path / "simulation")
    assert not sim["trajectories"]
    outdir = tmp_path / "training"
    with patch.object(
        counterfactuals, "counterfactual_tests", wraps=counterfactuals.counterfactual_tests
    ) as tests:
        result = workflows.train_and_evaluate(
            cohort=sim["cohort"],
            outdir=outdir,
            seed=7,
            target=TARGET,
            test_size=0.3,
            plots=False,
            evaluate=True,
            full_cohort=True,
            source="simulation",
        )
        assert [len(call.args[1]) for call in tests.call_args_list] == [42, 140]
    assert result["evaluate"]["metrics"].iloc[0]["n"] == len(sim["cohort"])
    assert result["evaluate"]["full_cohort"] is True
    assert "Full-cohort evaluation" in (outdir / "evaluation_model_card.md").read_text(encoding="utf-8")
    assert "test split" in (outdir / "model_card.md").read_text(encoding="utf-8")
    bundle = joblib.load(outdir / "model_bundle.joblib")
    _, _, counterfactual, coherence = models.evaluate_bundle(sim["cohort"], bundle, use_heldout=False)
    for name, table in (("counterfactual_tests", counterfactual), ("biological_coherence", coherence)):
        assert (outdir / f"evaluation_{name}.csv").read_bytes() == table.to_csv(index=False).encode()


def test_cli_and_app_report_the_saved_model_and_keep_training_files(tmp_path: Path, single_model) -> None:
    sim = workflows._simulate(**SIMULATION, plots=False, outdir=tmp_path / "source")
    cohort_path = sim["outdir"] / COHORT_FILENAME
    app_dir, cli_dir = tmp_path / "app", tmp_path / "cli"
    workflows.train_and_evaluate(
        cohort=pd.read_csv(cohort_path),
        outdir=app_dir,
        seed=7,
        target=TARGET,
        test_size=0.3,
        plots=False,
        evaluate=True,
        full_cohort=False,
        source=cohort_path.name,
    )
    args = ["--cohort", str(cohort_path), "--outdir", str(cli_dir)]
    assert cli.main(["train", *args, "--no-plots"]) == 0
    bundle_path = cli_dir / "model_bundle.joblib"
    bundle = joblib.load(bundle_path)
    heldout, _, _, _ = models.evaluate_bundle(pd.read_csv(cohort_path), bundle)
    card = (cli_dir / "model_card.md").read_text(encoding="utf-8")
    assert f"- model: {bundle['model_name']}" in card
    assert f"- feature set: {bundle['feature_set']}" in card
    for display, column in (
        ("ROC AUC", "roc_auc"),
        ("average precision", "average_precision"),
        ("Brier score", "brier_score"),
    ):
        assert f"- {display}: {heldout.iloc[0][column]}" in card
    before = {p.name: p.read_bytes() for p in cli_dir.iterdir()}
    for name in (
        "model_card.md",
        "model_metrics.csv",
        "counterfactual_tests.csv",
        "biological_coherence.csv",
    ):
        assert before[name] == (app_dir / name).read_bytes()
    assert cli.main(["evaluate", *args, "--model", str(bundle_path), "--full-cohort"]) == 0
    assert all((cli_dir / name).read_bytes() == data for name, data in before.items())
    assert "Full-cohort evaluation" in (cli_dir / "evaluation_model_card.md").read_text(encoding="utf-8")
    assert pd.read_csv(cli_dir / "evaluation_metrics.csv").iloc[0]["n"] == SIMULATION["n"]


def test_cli_demo_skips_plots_in_files_and_manifest(tmp_path: Path, single_model) -> None:
    args = [
        "make-demo",
        "--n",
        "140",
        "--months",
        "12",
        "--seed",
        "7",
        "--event-hazard-scale",
        "0.15",
        "--no-plots",
        "--outdir",
        str(tmp_path),
    ]
    assert cli.main(args) == 0
    manifest = json.loads((tmp_path / "demo_manifest.json").read_text(encoding="utf-8"))
    assert manifest["steps"] == ["simulate", "train", "evaluate", "graph"]
    assert not list(tmp_path.glob("*.png"))
    assert "evaluation_model_card.md" in manifest["outputs"]
    assert set(manifest["outputs"]) == {p.name for p in tmp_path.iterdir()} - {"demo_manifest.json"}


def test_workflows_create_nested_output_paths_and_support_test_only_bundles(
    tmp_path: Path, single_model
) -> None:
    sim = workflows._simulate(**SIMULATION, plots=False, outdir=tmp_path / "source")
    cohort = sim["cohort"]
    trained = baselines.run_training(
        cohort, str(tmp_path / "new" / "training"), seed=7, target=TARGET, test_size=0.3, plots=False
    )
    assert trained.evaluation is None and all(path.is_file() for path in trained.paths.values())
    bundle = trained.bundle.copy()
    del bundle["train_index"]
    evaluated = baselines.run_evaluation(
        cohort, bundle, str(tmp_path / "new" / "evaluation"), full_cohort=False
    )
    assert evaluated.metrics.iloc[0]["n"] == len(bundle["test_index"])
    assert all(path.is_file() for path in evaluated.paths.values())
    del bundle["test_index"]
    with pytest.raises(ValueError, match="no stored test split"):
        baselines.run_evaluation(cohort, bundle, tmp_path, full_cohort=False)
    full = baselines.run_evaluation(cohort, bundle, tmp_path, full_cohort=True)
    assert full.metrics.iloc[0]["n"] == len(cohort)


@pytest.mark.parametrize(
    "split",
    [
        {"test_index": []},
        {"test_index": [-1, 0]},
        {"test_index": [0, 4]},
        {"test_index": [True, 1]},
        {"test_index": [0.5, 1]},
        {"test_index": [1, 1]},
        {"test_index": [[1, 2]]},
        {"test_index": [0, 1], "train_index": [2, 2]},
        {"test_index": [0, 1], "train_index": [1, 2]},
        {"test_index": [0, 1], "train_index": [2]},
    ],
)
def test_invalid_saved_split_fails_before_prediction_or_export(tmp_path: Path, split: dict) -> None:
    cohort = pd.DataFrame({"dose": [0, 1, 0, 1], TARGET: [0, 1, 0, 1]})
    bundle = {"feature_columns": ["dose"], **split}
    with pytest.raises(ValueError, match="index|splits"):
        baselines.run_evaluation(cohort, bundle, tmp_path, full_cohort=False)
    assert not list(tmp_path.iterdir())
