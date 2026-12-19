"""Check that the workbench, CLI benchmark and sensitivity audit fit the same experiment."""

import json
from contextlib import nullcontext
from unittest.mock import patch

import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from icg_cast import audit, cli
from icg_cast.app.benchmark import _benchmark
from icg_cast.benchmark import runner
from icg_cast.benchmark.identity import benchmark_identity, frozen_registry
from icg_cast.bottleneck import MechanismBottleneckClassifier
from icg_cast.coefficients import active_registry, use_registry


def test_direct_evaluation_keeps_fitted_registry_and_caller_interventions(monkeypatch):
    selected = frozen_registry().replace_card("dynamics.latent_risk.dna_coupling", effect_direction=-1)
    monkeypatch.setattr(
        MechanismBottleneckClassifier, "_stage1", lambda self: DecisionTreeRegressor(random_state=7)
    )
    with use_registry(selected):
        fitted = runner.fit_benchmark(
            cohort_name="linear_lowhet", variant_name="sign_constrained", seed=7,
            n=120, months=36, test_size=0.25,
        )
        baseline, _, original = runner.evaluate_benchmark(fitted, responsive_threshold=0.005)
    fitted.model.intervene("state_final_DNA_adducts", scale=0.2)
    edited = fitted.model.predict_proba(fitted.x_test)
    with use_registry(frozen_registry()):
        summary, _, table = runner.evaluate_benchmark(fitted, responsive_threshold=0.005)
        assert active_registry() is frozen_registry()
    assert (fitted.model.predict_proba(fitted.x_test) == edited).all()
    assert summary["benchmark_identity"] == benchmark_identity(fitted.cohort_name, selected).to_dict()
    assert summary["source_identity"]["registry_source"] == "explicit_registry"
    assert summary["source_identity"]["registry_path"] is None
    assert summary["source_identity"]["registry_file_sha256"] is None
    assert summary["brier"] == baseline["brier"]
    pd.testing.assert_frame_equal(table, original)


@pytest.mark.filterwarnings("ignore:augment_with_interventions.*:RuntimeWarning")
@pytest.mark.parametrize("override", [False, True], ids=["frozen", "override"])
def test_benchmark_horizon_and_registry_across_interfaces(tmp_path, monkeypatch, capsys, override):
    selected = frozen_registry()
    if override:
        key = "dynamics.latent_risk.intercept"
        selected = selected.replace_card(key, default_value=selected.get(key) + 0.05)

    def checked(call):
        def verify(*args, **kwargs):
            assert active_registry() is selected
            return call(*args, **kwargs)

        return verify

    model = MechanismBottleneckClassifier
    monkeypatch.setattr(model, "_stage1", lambda self: DecisionTreeRegressor(random_state=self.random_state))
    web = tmp_path / "web"
    csv = tmp_path / "interventions.csv"
    audit_csv = tmp_path / "audit.csv"
    cohort = "linear_lowhet"
    variant = "sign_constrained_augmented"
    options = [
        "--cohort",
        cohort,
        "--variant",
        variant,
        "--n",
        "120",
        "--months",
        "36",
        "--seed",
        "7",
        "--test-size",
        "0.25",
        "--responsive-threshold",
        "0.012",
    ]
    with (
        use_registry(selected) if override else nullcontext(),
        patch.object(runner, "generate", wraps=checked(runner.generate)) as generate,
        patch.object(model, "fit", autospec=True, side_effect=checked(model.fit)) as fit,
        patch.object(runner, "score_conformity", wraps=checked(runner.score_conformity)) as score,
        patch.object(audit, "prior_sensitivity", wraps=checked(audit.prior_sensitivity)) as sensitivity,
        patch.object(runner, "source_identity", return_value={"package_version": "test"}) as source,
    ):
        result = _benchmark(
            cohort_name=cohort,
            variant_name=variant,
            n=120,
            months=36,
            seed=7,
            test_size=0.25,
            responsive_threshold=0.012,
            outdir=web,
        )
        source.assert_not_called()
        assert cli.main(["bench", "run", *options, "--write-intervention-csv", str(csv)]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert cli.main(["bench", "audit", *options, "--out", str(audit_csv)]) == 0

    assert active_registry() is None
    assert [call.kwargs["months"] for call in generate.call_args_list] == [36, 36, 36]
    assert [call.args[0].augment_months for call in fit.call_args_list] == [36, 36, 36]
    assert score.call_count == 2
    sensitivity.assert_called_once()
    assert csv.read_bytes() == (web / "intervention_conformity.csv").read_bytes()
    assert summary.pop("config") == {"n": 120, "months": 36, "test_size": 0.25, "responsive_threshold": 0.012}
    assert summary.pop("benchmark_identity") == benchmark_identity(cohort, selected).to_dict()
    assert summary.pop("source_identity") == source.return_value
    timings = summary.pop("wall_clock_seconds")
    assert set(timings) == {"generate", "fit", "predict", "total"}
    assert all(0 <= seconds <= timings["total"] for seconds in timings.values())
    assert result["summary"] == {**summary, "months": 36, "response_threshold": 0.012}

    rows = pd.read_csv(audit_csv)
    assert set(rows["bottleneck_unit"]) == set(result["recovery"]["bottleneck_unit"])
    assert rows["baseline_auroc"].tolist() == pytest.approx([summary["auroc"]] * len(rows))
    assert rows["baseline_responsive_dgp"].tolist() == pytest.approx([summary["dgp_conformity"]] * len(rows))
