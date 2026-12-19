"""Scalar and curve views of the ordered calibration bins and final summary row."""

from __future__ import annotations

import numpy as np

from ..models import calibration_metrics

__all__ = [
    "calibration_curve",
    "calibration_metrics",
    "expected_calibration_error",
]


def expected_calibration_error(
    y: np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Return the ECE scalar from :func:`icg_cast.models.calibration_metrics`."""
    table = calibration_metrics(y, proba, n_bins=n_bins)
    return float(table["expected_calibration_error"].iat[-1])


def calibration_curve(
    y: np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-bin (mean_predicted, observed_fraction, n) for a reliability plot."""
    bins = calibration_metrics(y, proba, n_bins=n_bins).iloc[:-1]
    return (
        bins["mean_predicted_risk"].to_numpy(dtype=float),
        bins["observed_event_rate"].to_numpy(dtype=float),
        bins["n"].to_numpy(dtype=int),
    )
