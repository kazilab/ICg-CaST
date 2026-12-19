"""Cross-species human-relevance estimation.

The Human Relevance Transfer Index (HRTI) counts active key events in a
user-supplied conservation table::

    HRTI = conserved_human_KE_activation
          / (conserved_human_KE_activation + rodent_specific_KE_activation)

The canonical score preserves that denominator. Conserved key events that are
active in rodents but inactive in humans are reported separately and in a
coverage-adjusted score, because they can represent species divergence rather
than missing evidence.

The caller supplies the labels and activations. This descriptive ratio
does not estimate the probability of an effect in humans.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd


@dataclass
class HRTIResult:
    """Result of an HRTI computation."""

    score: float
    """Index value in ``[0, 1]`` or ``nan`` when the denominator is zero."""

    n_conserved_human: int
    """Count of key events flagged conserved between species **and** active in humans."""

    n_rodent_specific: int
    """Count of key events flagged rodent-specific and active in the rodent assay."""

    reasons: list[str]
    """Per-key-event annotations explaining the contribution."""

    n_conserved_inactive_in_human: int = 0
    """Count of conserved KEs active in rodents but inactive in humans."""

    coverage_adjusted_score: float = float("nan")
    """Score penalizing conserved rodent-active KEs that are inactive in humans."""

    def to_dict(self) -> dict[str, object]:
        return {
            "hrti_score": float(self.score),
            "coverage_adjusted_hrti_score": float(self.coverage_adjusted_score),
            "n_conserved_human": int(self.n_conserved_human),
            "n_rodent_specific": int(self.n_rodent_specific),
            "n_conserved_inactive_in_human": int(self.n_conserved_inactive_in_human),
            "reasons": list(self.reasons),
        }

    def to_frame(self) -> pd.DataFrame:
        """Return the index and its component counts as a one-row export table."""
        return pd.DataFrame([self.to_dict()])


_REQUIRED_COLUMNS = ("key_event", "conservation", "human_activation", "rodent_activation")


def _finite_number(value: object, field: str) -> float:
    invalid = f"{field} must be a finite number"
    if not pd.api.types.is_scalar(value) or isinstance(value, (complex, np.complexfloating, np.timedelta64)):
        raise ValueError(invalid)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(invalid) from exc
    if not isfinite(number):
        raise ValueError(invalid)
    return number


def human_relevance_transfer_index(
    table: pd.DataFrame,
    activation_threshold: float = 0.5,
) -> HRTIResult:
    """Compute HRTI from a long-form key-event activation table.

    Args:
        table: DataFrame with columns
            ``[key_event, conservation, human_activation, rodent_activation]``.
            ``conservation`` is one of ``"conserved"`` or ``"rodent_specific"``
            (other labels are treated as ``"unknown"`` and ignored in the
            counts). Each row contributes independently. Activations used
            to classify a row must be finite.
        activation_threshold: an activation value at or above this is treated
            as "active". Values in ``[0, 1]`` are recommended.

    Returns:
        An :class:`HRTIResult` with the score, contributing counts, and a
        per-key-event reason list. ``HRTIResult.score`` is ``nan`` when both
        contributing counts are zero (insufficient evidence). Conserved key
        events that are rodent-active but human-inactive are not part of the
        canonical denominator, but are exposed as
        ``n_conserved_inactive_in_human`` and penalize
        ``coverage_adjusted_score``.
    """
    missing = set(_REQUIRED_COLUMNS).difference(table.columns)
    if missing:
        raise KeyError(f"HRTI table missing required columns: {sorted(missing)}")
    rows = table.loc[:, list(_REQUIRED_COLUMNS)]
    if not rows.columns.is_unique:
        raise ValueError("HRTI requires a single column for each required field")
    threshold = _finite_number(activation_threshold, "activation_threshold")

    conserved_human = 0
    rodent_specific = 0
    conserved_inactive_in_human = 0
    reasons: list[str] = []

    for key, label, human, rodent in rows.itertuples(index=False, name=None):
        if not pd.api.types.is_scalar(key) or pd.isna(key) or not str(key).strip():
            raise ValueError("HRTI requires a non-empty key_event for each row")
        conservation = str(label).strip().lower()
        if conservation not in {"conserved", "rodent_specific"}:
            reasons.append(f"{key}: conservation '{conservation}' not scored")
            continue
        if conservation == "conserved" and _finite_number(human, f"{key}: human_activation") >= threshold:
            conserved_human += 1
            reasons.append(f"{key}: conserved KE active in human (+1 numerator)")
            continue

        rodent_active = _finite_number(rodent, f"{key}: rodent_activation") >= threshold
        if conservation == "rodent_specific":
            if rodent_active:
                rodent_specific += 1
                reasons.append(f"{key}: rodent-specific KE active (+1 denominator only)")
            else:
                reasons.append(f"{key}: rodent-specific but inactive (ignored)")
        elif rodent_active:
            conserved_inactive_in_human += 1
            reasons.append(
                f"{key}: conserved KE active in rodent but inactive in human "
                "(coverage-adjusted denominator only)"
            )
        else:
            reasons.append(f"{key}: conserved but inactive in both species (ignored)")

    denominator = conserved_human + rodent_specific
    score = float(conserved_human / denominator) if denominator else float("nan")
    adjusted_denominator = denominator + conserved_inactive_in_human
    coverage_adjusted_score = (
        float(conserved_human / adjusted_denominator) if adjusted_denominator else float("nan")
    )
    return HRTIResult(
        score=score,
        n_conserved_human=conserved_human,
        n_rodent_specific=rodent_specific,
        n_conserved_inactive_in_human=conserved_inactive_in_human,
        coverage_adjusted_score=coverage_adjusted_score,
        reasons=reasons,
    )
