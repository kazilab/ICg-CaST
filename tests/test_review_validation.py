"""Approval-gate tests for coefficient review records (completion plan A3).

The pending-review fixture is an immutable copy of the record as it stood on
6 November 2026. Other cases are derived from its rows in temporary files, with
the hash header rewritten as each case requires.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from icg_cast.audit.validate_reviews import (
    APPROVAL_PROBLEMS,
    DECISION_APPROVED,
    REQUIRED_REVIEW_COLUMNS,
    REVIEW_HASH_PREFIX,
    STRUCTURAL_PROBLEMS,
    bundled_review_path,
    check_coefficient_reviews,
    coefficient_cards_sha256,
    declared_cards_hash,
    main,
    read_review_table,
    validate_coefficient_reviews,
)
from icg_cast.coefficients.registry import bundled_registry_path

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PENDING_FIXTURE = FIXTURES / "coefficient_review_pending_2026-11-06.csv"
PENDING_FIXTURE_SHA256 = "b586f7937f69cfa9e221e0600603f2beba1581a29fd37fd718090fb4e0a6ccfc"
PENDING_FIXTURE_DECLARED_HASH = "9ce4382f4fa6d6c24f999b07a7d2bb8e602ca5df7e2f932609555b9bc83c455c"
CARDS = bundled_registry_path()
LOAD_BEARING = "dynamics.latent_risk.clone_coupling"


def _write_review(path: Path, rows: pd.DataFrame, header_hash: str | None) -> Path:
    lines = [] if header_hash is None else [f"# {REVIEW_HASH_PREFIX} {header_hash}"]
    lines.append(rows.to_csv(index=False).rstrip("\n"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _pending_rows() -> pd.DataFrame:
    return read_review_table(PENDING_FIXTURE)


def _approved_rows() -> pd.DataFrame:
    rows = _pending_rows()
    rows["decision"] = DECISION_APPROVED
    rows["reviewed_by"] = "Example Reviewer (fixture)"
    rows["review_date"] = "2026-11-06"
    rows["dissent_notes"] = ""
    return rows


def _flags(tmp_path: Path, coefficients: list[str]) -> Path:
    path = tmp_path / "coefficient_flags.csv"
    pd.DataFrame({"coefficient": coefficients, "flag": "LOAD_BEARING"}).to_csv(path, index=False)
    return path


@pytest.fixture()
def current_hash() -> str:
    return coefficient_cards_sha256(CARDS)


# --------------------------------------------------------------------------
# The immutable fixture and the shared reader
# --------------------------------------------------------------------------


def test_pending_fixture_is_unchanged() -> None:
    assert hashlib.sha256(PENDING_FIXTURE.read_bytes()).hexdigest() == PENDING_FIXTURE_SHA256
    assert declared_cards_hash(PENDING_FIXTURE) == PENDING_FIXTURE_DECLARED_HASH


def test_reader_skips_hash_comment() -> None:
    rows = read_review_table(PENDING_FIXTURE)
    assert list(rows.columns) == list(REQUIRED_REVIEW_COLUMNS)
    assert len(rows) == 21
    assert set(rows["decision"]) == {"draft_pending_expert_signoff"}
    assert LOAD_BEARING in set(rows["coefficient"])


# --------------------------------------------------------------------------
# Draft versus approved
# --------------------------------------------------------------------------


def test_pending_record_with_current_hash_is_valid_but_not_approved(tmp_path: Path, current_hash: str) -> None:
    review = _write_review(tmp_path / "review.csv", _pending_rows(), current_hash)
    report = check_coefficient_reviews(review, flags_file=_flags(tmp_path, [LOAD_BEARING]), cards_file=CARDS)

    assert report.structurally_valid
    assert not report.approved
    assert report.codes == {"not_approved"}
    assert [p.coefficient for p in report.problems] == [LOAD_BEARING]
    assert not validate_coefficient_reviews(
        review, _flags(tmp_path, [LOAD_BEARING]), CARDS, verbose=False
    )


def test_every_pending_row_fails_when_all_are_required(tmp_path: Path, current_hash: str) -> None:
    rows = _pending_rows()
    review = _write_review(tmp_path / "review.csv", rows, current_hash)
    report = check_coefficient_reviews(
        review, required_coefficients=rows["coefficient"], cards_file=CARDS
    )
    assert report.structurally_valid
    assert {p.coefficient for p in report.problems if p.code == "not_approved"} == set(rows["coefficient"])


def test_approved_record_with_current_hash_passes(tmp_path: Path, current_hash: str) -> None:
    review = _write_review(tmp_path / "review.csv", _approved_rows(), current_hash)
    report = check_coefficient_reviews(review, flags_file=_flags(tmp_path, [LOAD_BEARING]), cards_file=CARDS)
    assert report.approved, report.problems
    assert validate_coefficient_reviews(review, _flags(tmp_path, [LOAD_BEARING]), CARDS, verbose=False)


@pytest.mark.parametrize("decision", ["rejected", "needs_revision", "draft_pending_expert_signoff"])
def test_non_approval_decisions_fail(tmp_path: Path, current_hash: str, decision: str) -> None:
    rows = _approved_rows()
    rows.loc[rows["coefficient"] == LOAD_BEARING, "decision"] = decision
    review = _write_review(tmp_path / "review.csv", rows, current_hash)
    report = check_coefficient_reviews(review, required_coefficients=[LOAD_BEARING], cards_file=CARDS)
    assert report.structurally_valid
    assert report.codes == {"not_approved"}


def test_missing_review_row_fails(tmp_path: Path, current_hash: str) -> None:
    rows = _approved_rows()
    rows = rows[rows["coefficient"] != LOAD_BEARING]
    review = _write_review(tmp_path / "review.csv", rows, current_hash)
    report = check_coefficient_reviews(review, required_coefficients=[LOAD_BEARING], cards_file=CARDS)
    assert report.structurally_valid
    assert report.codes == {"missing_review"}


def test_no_required_coefficients_is_not_vacuous_approval(tmp_path: Path, current_hash: str) -> None:
    review = _write_review(tmp_path / "review.csv", _approved_rows(), current_hash)
    report = check_coefficient_reviews(review, cards_file=CARDS)
    assert report.structurally_valid
    assert report.codes == {"no_required_coefficients"}
    assert not report.approved


# --------------------------------------------------------------------------
# Stale registry versions
# --------------------------------------------------------------------------


def test_stale_hash_does_not_hide_pending_decision(tmp_path: Path) -> None:
    """The immutable fixture itself: stale hash AND pending decision both reported."""
    report = check_coefficient_reviews(
        PENDING_FIXTURE, flags_file=_flags(tmp_path, [LOAD_BEARING]), cards_file=CARDS
    )
    assert report.declared_hash == PENDING_FIXTURE_DECLARED_HASH
    assert report.current_hash != PENDING_FIXTURE_DECLARED_HASH
    assert report.codes == {"stale_registry_hash", "not_approved"}
    assert report.structurally_valid
    assert not report.approved


def test_stale_hash_blocks_otherwise_approved_record(tmp_path: Path) -> None:
    review = _write_review(tmp_path / "review.csv", _approved_rows(), "0" * 64)
    report = check_coefficient_reviews(review, required_coefficients=[LOAD_BEARING], cards_file=CARDS)
    assert report.codes == {"stale_registry_hash"}
    assert not report.approved


def test_registry_change_makes_an_approval_stale(tmp_path: Path, current_hash: str) -> None:
    review = _write_review(tmp_path / "review.csv", _approved_rows(), current_hash)
    edited = tmp_path / "cards.yaml"
    edited.write_bytes(CARDS.read_bytes() + b"\n# trailing edit\n")
    report = check_coefficient_reviews(review, required_coefficients=[LOAD_BEARING], cards_file=edited)
    assert report.codes == {"stale_registry_hash"}


# --------------------------------------------------------------------------
# Malformed records
# --------------------------------------------------------------------------


def test_duplicate_rows_are_invalid(tmp_path: Path, current_hash: str) -> None:
    rows = _approved_rows()
    rows = pd.concat([rows, rows[rows["coefficient"] == LOAD_BEARING]], ignore_index=True)
    review = _write_review(tmp_path / "review.csv", rows, current_hash)
    report = check_coefficient_reviews(review, required_coefficients=[LOAD_BEARING], cards_file=CARDS)
    assert "duplicate_rows" in report.codes
    assert not report.structurally_valid


def test_missing_hash_header_is_invalid(tmp_path: Path) -> None:
    review = _write_review(tmp_path / "review.csv", _approved_rows(), None)
    report = check_coefficient_reviews(review, required_coefficients=[LOAD_BEARING], cards_file=CARDS)
    assert "missing_hash_header" in report.codes
    assert not report.structurally_valid


@pytest.mark.parametrize(
    ("column", "value", "code"),
    [
        ("decision", "approved-ish", "invalid_decision"),
        ("reviewed_by", "", "missing_reviewer"),
        ("review_date", "", "invalid_review_date"),
        ("review_date", "13/05/2026", "invalid_review_date"),
        ("review_date", "2026-02-30", "invalid_review_date"),
        ("review_date", "2026-W01-1", "invalid_review_date"),
        ("coefficient", "dynamics.not_a_card", "unknown_coefficient"),
    ],
)
def test_malformed_rows_are_invalid(
    tmp_path: Path, current_hash: str, column: str, value: str, code: str
) -> None:
    rows = _approved_rows()
    rows.loc[rows.index[0], column] = value
    review = _write_review(tmp_path / "review.csv", rows, current_hash)
    report = check_coefficient_reviews(review, required_coefficients=[LOAD_BEARING], cards_file=CARDS)
    assert code in report.codes
    assert not report.structurally_valid
    assert not report.approved


def test_problem_codes_are_partitioned() -> None:
    assert not (STRUCTURAL_PROBLEMS & APPROVAL_PROBLEMS)


# --------------------------------------------------------------------------
# The live bundled record, assessed for what it actually says
# --------------------------------------------------------------------------


def test_live_record_is_assessed_honestly() -> None:
    """No permanent assertion that the live record fails: derive the expected outcome from it."""
    live = bundled_review_path()
    rows = read_review_table(live)
    report = check_coefficient_reviews(live, required_coefficients=rows["coefficient"])

    assert report.structurally_valid, report.problems
    stale = declared_cards_hash(live) != coefficient_cards_sha256()
    assert ("stale_registry_hash" in report.codes) == stale
    not_approved = {p.coefficient for p in report.problems if p.code == "not_approved"}
    assert not_approved == set(rows.loc[rows["decision"].str.strip() != DECISION_APPROVED, "coefficient"])
    assert report.approved == (not stale and not not_approved)


def test_cli_requires_coefficients_and_reports_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main([])
    assert main(["--review-file", str(PENDING_FIXTURE), "--require", LOAD_BEARING]) == 1
    out = capsys.readouterr().out
    assert "[stale_registry_hash]" in out
    assert "[not_approved]" in out
    assert "obtain a new review" in out
