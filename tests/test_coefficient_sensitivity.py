"""Regression tests for the full sensitivity table and the focused CLI."""

from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from icg_cast import cli
from icg_cast.audit.coefficient_sensitivity import (
    _auto_flag_coefficients,
    identify_load_bearing_coefficients,
    run_coefficient_sensitivity_audit,
)
from icg_cast.audit.validate_reviews import check_coefficient_reviews
from icg_cast.coefficients import CoefficientCard, CoefficientRegistry, use_registry


@pytest.fixture
def cards():
    with use_registry(
        CoefficientRegistry(
            [
                CoefficientCard("rate", 0.2),
                CoefficientCard("weights", (0.25, 0.75)),
                CoefficientCard("label", "group"),
            ]
        )
    ):
        yield


def test_full_review_list_is_independent_of_heatmap_limit(tmp_path: Path) -> None:
    names = [f"rate_{i:02d}" for i in range(12)]
    changes = {name: -(0.21 + i / 100) for i, name in enumerate(names)}
    changes.update(boundary=0.20, small=0.01, negligible=-0.009)
    df = pd.DataFrame(
        [
            {
                "coefficient": name,
                "relative_change": change,
                "evidence_level": "E2" if name == names[0] else "E5",
                "source": "fixture",
            }
            for name, peak in changes.items()
            for change in (0.0, peak)
        ]
    )
    path = tmp_path / "flags.csv"
    flags = _auto_flag_coefficients(df, path)
    assert identify_load_bearing_coefficients(df) == names
    influential = flags[flags.flag == "LOAD_BEARING"]
    assert influential.coefficient.tolist() == names[::-1]
    assert influential.requires_action.tolist() == [True] * 11 + [False]
    assert flags.loc[flags.flag == "CANDIDATE_FOR_REMOVAL", "coefficient"].tolist() == ["negligible"]
    # Even high-evidence cards require expert review. Names here are synthetic.
    report = check_coefficient_reviews(flags_file=path)
    assert set(report.required) == set(names)
    assert not report.approved


@pytest.mark.parametrize(
    ("selection", "error"),
    [
        ("typo", "typo"),
        ("rate,typo", "typo"),
        ("label", "label"),
        ("rate,label", "label"),
        (" , ", "at least one"),
    ],
)
def test_bad_selection_fails_before_simulation_or_writes(
    cards,
    selection: str,
    error: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    previous = tmp_path / "coefficient_flags.csv"
    previous.write_bytes(b"previous run")
    with patch.object(cli, "simulate_cohort") as simulate:
        code = cli.main(["coeffs", "sensitivity", "--coefficients", selection, "--outdir", str(tmp_path)])
    output = capsys.readouterr()
    assert code == 2 and error in output.err
    assert not output.out
    simulate.assert_not_called()
    assert list(tmp_path.iterdir()) == [previous]
    assert previous.read_bytes() == b"previous run"


def test_default_skips_labels_and_produces_a_real_heatmap(cards, tmp_path: Path) -> None:
    simulate = Mock(return_value=(pd.DataFrame(), {}))
    df = run_coefficient_sensitivity_audit(
        simulate,
        None,
        metrics_fn=lambda _: {"mean": 1.0},
        output_dir=tmp_path,
    )
    assert set(df.coefficient) == {"rate", "weights"}
    assert simulate.call_count == 6
    assert (tmp_path / "coefficient_sensitivity_heatmap.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("metrics", [{}, {"mean": float("nan")}])
def test_invalid_metrics_cannot_produce_placeholder_files(cards, tmp_path: Path, metrics) -> None:
    with pytest.raises(ValueError, match="no metrics|Non-finite"):
        run_coefficient_sensitivity_audit(
            lambda _: (pd.DataFrame(), {}),
            None,
            metrics_fn=lambda _: metrics,
            output_dir=tmp_path,
        )
    assert not list(tmp_path.iterdir())
