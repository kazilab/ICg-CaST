"""Coefficient review validation.

Two questions are kept separate:

* **Structural validity** - is the review record well formed? It has the
  registry-hash header, the required columns, no duplicate rows, only known
  coefficients, a recognised ``decision`` for every row, and a reviewer and
  ISO date wherever a decision is recorded. A draft record can be
  structurally valid.
* **Approval** - does the record show expert approval for the coefficients
  that need it? That additionally requires the declared registry hash to match
  the registry being checked, and every required coefficient to carry the
  explicit decision ``approved`` with a named reviewer and an actual date.
  Pending, rejected, and needs-revision decisions never count as approval.

:func:`check_coefficient_reviews` reports every problem found rather than
stopping at the first, so a stale registry hash cannot hide a missing or
pending decision. :func:`validate_coefficient_reviews` is the approval gate.

Default paths come from the installed package (the bundled registry and
review record), never from the current directory. The sensitivity flags file is
a generated output and is passed explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from icg_cast.coefficients.registry import default_registry_path, load_registry

REVIEW_HASH_PREFIX = "coefficient_cards_sha256:"
BUNDLED_REVIEW_RESOURCE = "data/coefficient_review.csv"

REQUIRED_REVIEW_COLUMNS: tuple[str, ...] = (
    "coefficient",
    "reviewed_by",
    "review_date",
    "decision",
    "dissent_notes",
)

#: Decision vocabulary documented in CONTRIBUTING.md.
DECISION_APPROVED = "approved"
REVIEW_DECISIONS: frozenset[str] = frozenset(
    {DECISION_APPROVED, "rejected", "needs_revision", "draft_pending_expert_signoff"}
)

# Problem codes. Structural codes make a record invalid; approval codes only
# block an approval claim.
STRUCTURAL_PROBLEMS: frozenset[str] = frozenset(
    {
        "missing_file",
        "missing_hash_header",
        "missing_columns",
        "duplicate_rows",
        "unknown_coefficient",
        "invalid_decision",
        "missing_reviewer",
        "invalid_review_date",
    }
)
APPROVAL_PROBLEMS: frozenset[str] = frozenset(
    {
        "stale_registry_hash",
        "no_required_coefficients",
        "missing_review",
        "not_approved",
    }
)


@dataclass(frozen=True)
class ReviewProblem:
    """One reason a review record is invalid or does not show approval."""

    code: str
    message: str
    coefficient: str | None = None


@dataclass
class ReviewReport:
    """Outcome of checking a review record against a registry."""

    review_file: Path
    cards_file: Path
    declared_hash: str | None
    current_hash: str | None
    required: tuple[str, ...]
    problems: list[ReviewProblem] = field(default_factory=list)

    @property
    def codes(self) -> set[str]:
        return {p.code for p in self.problems}

    @property
    def structurally_valid(self) -> bool:
        """True when the record is well formed, whatever its decisions are."""
        return not (self.codes & STRUCTURAL_PROBLEMS)

    @property
    def approved(self) -> bool:
        """True only when every required coefficient has a current approval."""
        return not self.problems

    def problems_for(self, coefficient: str) -> list[ReviewProblem]:
        return [p for p in self.problems if p.coefficient == coefficient]


def bundled_review_path() -> Path:
    """Return the review record bundled with the installed package."""
    return Path(__file__).resolve().parents[1] / BUNDLED_REVIEW_RESOURCE


def coefficient_cards_sha256(cards_file: str | Path | None = None) -> str:
    """Return the SHA-256 digest of a coefficient-card registry file.

    Defaults to the registry that :func:`default_registry_path` resolves.
    """
    path = Path(cards_file) if cards_file is not None else default_registry_path()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def declared_cards_hash(review_file: str | Path) -> str | None:
    """Read the registry digest from the review CSV's leading comment lines."""
    for raw_line in Path(review_file).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith("#"):
            return None
        comment = line.lstrip("#").strip()
        if comment.startswith(REVIEW_HASH_PREFIX):
            return comment.split(":", 1)[1].strip()
    return None


def read_review_table(review_file: str | Path) -> pd.DataFrame:
    """Read a review CSV, skipping its ``#`` comment header.

    Use this reader everywhere a review file is loaded so the documented hash
    comment is never mistaken for the column header. All cells are read as
    strings; missing cells become empty strings.
    """
    return pd.read_csv(review_file, comment="#", dtype=str, keep_default_na=False)


def _load_bearing_from_flags(flags_file: str | Path) -> list[str]:
    flags = pd.read_csv(flags_file, comment="#", dtype=str, keep_default_na=False)
    if not {"coefficient", "flag"} <= set(flags.columns):
        raise ValueError(f"{flags_file} must have 'coefficient' and 'flag' columns")
    return flags.loc[flags["flag"].str.strip() == "LOAD_BEARING", "coefficient"].str.strip().tolist()


def _is_iso_date(value: str) -> bool:
    """True for a calendar date written exactly as YYYY-MM-DD."""
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def check_coefficient_reviews(
    review_file: str | Path | None = None,
    *,
    flags_file: str | Path | None = None,
    required_coefficients: Iterable[str] = (),
    cards_file: str | Path | None = None,
) -> ReviewReport:
    """Check a review record and report every problem found.

    Parameters
    ----------
    review_file:
        Review CSV. Defaults to the record bundled with the package.
    flags_file:
        Output of ``icg-cast coeffs sensitivity``; its ``LOAD_BEARING`` rows
        become required coefficients.
    required_coefficients:
        Further coefficients that must be approved, for example a bounded
        expert-review packet.
    cards_file:
        Registry to check against. Defaults to :func:`default_registry_path`.
    """
    review_path = Path(review_file) if review_file is not None else bundled_review_path()
    cards_path = Path(cards_file) if cards_file is not None else default_registry_path()

    required: list[str] = [c.strip() for c in required_coefficients if c.strip()]
    if flags_file is not None:
        required.extend(_load_bearing_from_flags(flags_file))
    required_unique = tuple(dict.fromkeys(required))

    report = ReviewReport(
        review_file=review_path,
        cards_file=cards_path,
        declared_hash=None,
        current_hash=None,
        required=required_unique,
    )
    add = report.problems.append

    for path in (review_path, cards_path):
        if not path.exists():
            add(ReviewProblem("missing_file", f"{path} not found"))
    if report.problems:
        return report

    report.declared_hash = declared_cards_hash(review_path)
    report.current_hash = coefficient_cards_sha256(cards_path)
    if not report.declared_hash:
        add(
            ReviewProblem(
                "missing_hash_header",
                f"{review_path} lacks a '# {REVIEW_HASH_PREFIX} <sha256>' header",
            )
        )
    elif report.declared_hash != report.current_hash:
        add(
            ReviewProblem(
                "stale_registry_hash",
                f"{review_path} was reviewed against registry hash {report.declared_hash}; "
                f"{cards_path} hashes to {report.current_hash}",
            )
        )

    reviews = read_review_table(review_path)
    missing_cols = [c for c in REQUIRED_REVIEW_COLUMNS if c not in reviews.columns]
    if missing_cols:
        add(ReviewProblem("missing_columns", f"{review_path} missing columns: {missing_cols}"))
        return report
    reviews = reviews.apply(lambda col: col.str.strip())

    duplicated = sorted(set(reviews.loc[reviews["coefficient"].duplicated(), "coefficient"]))
    for coeff in duplicated:
        add(ReviewProblem("duplicate_rows", f"{coeff} has more than one review row", coeff))

    registry_names = set(load_registry(cards_path).names())
    for coeff in sorted(set(reviews["coefficient"]) - registry_names):
        add(ReviewProblem("unknown_coefficient", f"{coeff} is not in {cards_path}", coeff))

    for row in reviews.itertuples(index=False):
        coeff = row.coefficient
        if row.decision not in REVIEW_DECISIONS:
            add(
                ReviewProblem(
                    "invalid_decision",
                    f"{coeff}: decision {row.decision!r} is not one of {sorted(REVIEW_DECISIONS)}",
                    coeff,
                )
            )
        if not row.reviewed_by:
            add(ReviewProblem("missing_reviewer", f"{coeff}: reviewed_by is empty", coeff))
        if not _is_iso_date(row.review_date):
            add(
                ReviewProblem(
                    "invalid_review_date",
                    f"{coeff}: review_date {row.review_date!r} is not an ISO date (YYYY-MM-DD)",
                    coeff,
                )
            )

    if not required_unique:
        add(
            ReviewProblem(
                "no_required_coefficients",
                "no coefficients to approve; pass a sensitivity flags file or an explicit list",
            )
        )
    by_name = {row.coefficient: row for row in reviews.itertuples(index=False)}
    for coeff in required_unique:
        row = by_name.get(coeff)
        if row is None:
            add(ReviewProblem("missing_review", f"{coeff} has no review row", coeff))
        elif row.decision != DECISION_APPROVED:
            add(
                ReviewProblem(
                    "not_approved",
                    f"{coeff}: decision is {row.decision!r}, not {DECISION_APPROVED!r}",
                    coeff,
                )
            )
    return report


def validate_coefficient_reviews(
    review_file: str | Path | None = None,
    flags_file: str | Path | None = None,
    cards_file: str | Path | None = None,
    *,
    required_coefficients: Iterable[str] = (),
    verbose: bool = True,
) -> bool:
    """Approval gate: True only if every required coefficient is approved.

    Required coefficients are the ``LOAD_BEARING`` rows of ``flags_file`` plus
    ``required_coefficients``. A structurally valid draft record returns False.
    """
    report = check_coefficient_reviews(
        review_file,
        flags_file=flags_file,
        required_coefficients=required_coefficients,
        cards_file=cards_file,
    )
    if verbose:
        _print_report(report)
    return report.approved


def _print_report(report: ReviewReport) -> None:
    status = "approved" if report.approved else (
        "structurally valid, NOT approved" if report.structurally_valid else "INVALID"
    )
    print(f"review record: {report.review_file}")
    print(f"registry:      {report.cards_file}")
    print(f"required:      {len(report.required)} coefficient(s)")
    print(f"status:        {status}")
    for problem in report.problems:
        print(f"  [{problem.code}] {problem.message}")
    if "stale_registry_hash" in report.codes:
        print("Use the registry that was reviewed or obtain a new review for the current registry.")
        print("Changing the checksum alone cannot establish approval.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m icg_cast.audit.validate_reviews",
        description="Check that load-bearing coefficients carry a current expert approval.",
    )
    parser.add_argument("--review-file", type=Path, default=None,
                        help="review CSV (default: the record bundled with the package)")
    parser.add_argument("--cards-file", type=Path, default=None,
                        help="coefficient registry (default: ICG_CAST_COEFFICIENTS_PATH or the bundled registry)")
    parser.add_argument("--flags-file", type=Path, default=None,
                        help="coefficient_flags.csv from `icg-cast coeffs sensitivity`")
    parser.add_argument("--require", action="append", default=[], metavar="COEFFICIENT",
                        help="coefficient that must be approved (repeatable)")
    args = parser.parse_args(argv)
    if args.flags_file is None and not args.require:
        parser.error("pass --flags-file and/or --require; an approval check needs coefficients to check")
    ok = validate_coefficient_reviews(
        args.review_file, args.flags_file, args.cards_file, required_coefficients=args.require,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
