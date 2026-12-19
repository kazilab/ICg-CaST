"""Time-to-event outcomes and causal time-shift estimands.

Adds a time-to-threshold outcome alongside `future_cancer_transition_event`
and estimates changes in restricted mean survival time (RMST) under model
interventions.

This module deliberately avoids `lifelines`, `pysurvival`, and other extra
dependencies for v0.1 because the survival task is simple right-censored RMST.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Literal

import numpy as np
import pandas as pd

SurvivalReason = Literal["event", "administrative", "truncated"]


def _threshold_outcome(
    months: np.ndarray, risk: np.ndarray, threshold: float, horizon: int | None
) -> tuple[int, int, SurvivalReason]:
    """Use the first crossing in calendar order and censor at the last available month."""
    last = int(months.max(initial=0))
    cutoff = last if horizon is None else min(horizon, last)
    crossings = months[(months <= cutoff) & (risk >= threshold)]
    if crossings.size:
        return int(crossings.min()), 1, "event"
    if horizon is not None and last < horizon:
        return last, 0, "truncated"
    return cutoff, 0, "administrative"


def time_to_event(
    trajectory: pd.DataFrame,
    column: str = "latent_risk",
    threshold: float = 0.5,
    horizon: int | None = None,
) -> tuple[int, int, SurvivalReason]:
    """Return ``(time_index, event_observed, reason)`` for threshold crossing.

    Uses the simulator's one-based ``month`` column when present, otherwise
    the one-based row position. Right-censors at `horizon` or the last
    available month. ``reason`` is ``"event"`` for an observed
    crossing, ``"administrative"`` for censoring at the requested horizon, and
    ``"truncated"`` when the trajectory ends before the requested horizon.
    """
    if column not in trajectory.columns:
        raise KeyError(f"trajectory missing column: {column}")
    if horizon is not None and (not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0):
        raise ValueError("horizon must be a positive integer or None")
    months = trajectory["month"].to_numpy() if "month" in trajectory else np.arange(1, len(trajectory) + 1)
    return _threshold_outcome(months, trajectory[column].to_numpy(), threshold, horizon)


def add_survival_columns(
    cohort: pd.DataFrame,
    trajectories: Mapping[str, pd.DataFrame],
    horizon: int,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Append `time_to_high_risk_threshold` and `event_observed` to a cohort.

    `trajectories` must map every cohort `sample_id` to its per-month trajectory
    dataframe. Missing trajectories raise instead of being silently censored.
    """
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if "sample_id" not in cohort.columns:
        raise KeyError("cohort missing column: sample_id")
    out = cohort.copy()
    times = np.full(len(out), fill_value=horizon, dtype=int)
    events = np.zeros(len(out), dtype=int)
    reasons: list[SurvivalReason] = ["administrative"] * len(out)
    missing = [str(sid) for sid in out["sample_id"].tolist() if sid not in trajectories]
    if missing:
        raise KeyError(f"missing trajectories for sample_id(s): {missing}")
    for i, sid in enumerate(out["sample_id"].tolist()):
        t, e, reason = time_to_event(trajectories[sid], threshold=threshold, horizon=horizon)
        times[i] = t
        events[i] = e
        reasons[i] = reason
    out["time_to_high_risk_threshold"] = times
    out["event_observed"] = events
    out["time_to_event_reason"] = reasons
    return out


def _survival_steps(times: np.ndarray, events: np.ndarray, horizon: int) -> Iterator[tuple[int, float]]:
    """Yield the right-continuous Kaplan–Meier estimate at each observed month."""
    times = np.asarray(times, dtype=int)
    events = np.asarray(events, dtype=int)
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")
    if times.size != events.size:
        raise ValueError("times and events must have the same length")
    if not np.isin(events, [0, 1]).all():
        raise ValueError("events must be encoded as 0/1")
    n_at_risk = times.size
    survival = 1.0
    yield 0, survival
    for month in np.unique(times[(times >= 0) & (times <= horizon)]):
        tied = times == month
        deaths = int(np.sum(tied & (events == 1)))
        if deaths:
            survival *= (n_at_risk - deaths) / n_at_risk
        n_at_risk -= int(np.sum(tied))
        yield int(month), survival


def restricted_mean_survival(times: np.ndarray, events: np.ndarray, horizon: int) -> float:
    """Kaplan-Meier-based RMST up to `horizon`.

    Uses a grouped step-function integral. Events after `horizon` are treated
    as administratively censored at `horizon`. For tied rows at the same time,
    events are applied in one canonical Kaplan-Meier step before same-time
    censoring removes subjects from the risk set.
    """
    rmst = 0.0
    prev_month, prev_survival = 0, 1.0
    for month, survival in _survival_steps(times, events, horizon):
        rmst += prev_survival * (month - prev_month)
        prev_month, prev_survival = month, survival
    return float(rmst + prev_survival * (horizon - prev_month))


def survival_curves(cohort: pd.DataFrame, group_col: str, horizon: int) -> pd.DataFrame:
    """Monthly Kaplan–Meier survival by group, using the same risk sets as RMST."""
    curves = []
    for group, rows in cohort.groupby(group_col):
        steps = list(_survival_steps(
            rows["time_to_high_risk_threshold"].to_numpy(), rows["event_observed"].to_numpy(), horizon
        ))
        times, survival = zip(*steps, strict=True)
        months = np.arange(horizon + 1)
        indices = np.searchsorted(times, months, side="right") - 1
        curves.append(pd.DataFrame({group_col: group, "month": months, "survival": np.asarray(survival)[indices]}))
    if not curves:
        return pd.DataFrame(columns=[group_col, "month", "survival"])
    return pd.concat(curves, ignore_index=True)


def counterfactual_rmst_difference(
    model,
    cohort: pd.DataFrame,
    intervention: Callable[[pd.DataFrame], pd.DataFrame],
    horizon: int,
    threshold: float = 0.5,
    n_bootstrap: int = 200,
    random_state: int | None = 7,
) -> tuple[float, float, float]:
    """Counterfactual RMST difference under a feature-space intervention.

    The intervention is applied via a user-supplied callable that takes a
    feature dataframe and returns the perturbed one. Because we do not re-run
    the simulator, the time-to-event under intervention is inferred from the
    model's risk trajectory: months are counted until predicted risk first
    crosses `threshold`. The input must already be a per-month panel with
    ``sample_id`` and ``month`` columns; standard ``simulate_cohort`` output
    must be joined/melted with retained trajectories before calling this.
    This is a coarse proxy; the proper version would re-simulate.

    Returns (point_estimate, ci_low, ci_high) at 95%.
    """
    required = {"sample_id", "month"}
    missing = required - set(cohort.columns)
    if missing:
        raise KeyError(
            "counterfactual RMST requires a per-month panel with columns: "
            f"{sorted(required)}; missing {sorted(missing)}"
        )

    # Keep both the intervention's input and seeded subject draws independent of panel row order.
    cohort = cohort.sort_values(["sample_id", "month"]).reset_index(drop=True)
    rng = np.random.default_rng(random_state)

    def _rmst_for(df: pd.DataFrame) -> float:
        group_column = "_survival_id" if "_survival_id" in df.columns else "sample_id"
        groups = df.groupby(group_column, sort=False, observed=True).indices
        model_frame = df.drop(columns=["_survival_id"], errors="ignore")
        proba = model.predict_proba(model_frame)[:, 1]
        months = df["month"].to_numpy()
        times = np.empty(len(groups), dtype=int)
        events = np.empty_like(times)
        for i, positions in enumerate(groups.values()):
            times[i], events[i], _ = _threshold_outcome(
                months[positions], proba[positions], threshold, horizon
            )
        return restricted_mean_survival(times, events, horizon)

    def _bootstrap_panel(sample_ids: np.ndarray) -> pd.DataFrame:
        pieces = []
        for replicate_id, sid in enumerate(sample_ids):
            piece = cohort.loc[cohort["sample_id"] == sid].copy()
            piece["_survival_id"] = f"{sid}__bootstrap_{replicate_id}"
            pieces.append(piece)
        return pd.concat(pieces, ignore_index=True)

    def _difference(panel: pd.DataFrame) -> float:
        baseline = _rmst_for(panel)
        return _rmst_for(intervention(panel.copy())) - baseline

    delta = _difference(cohort)

    n = cohort["sample_id"].nunique()
    ids = cohort["sample_id"].unique()
    diffs = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        sample_ids = rng.choice(ids, size=n, replace=True)
        sub = _bootstrap_panel(sample_ids)
        diffs[b] = _difference(sub)
    ci_low, ci_high = np.quantile(diffs, [0.025, 0.975])
    return delta, float(ci_low), float(ci_high)


def survival_table(
    cohort: pd.DataFrame,
    group_col: str = "chemical_archetype",
    horizon: int | None = None,
) -> pd.DataFrame:
    """Per-group RMST summary table for reporting and tests.

    When ``time_to_event_reason`` is present (as added by
    :func:`add_survival_columns`), the table also breaks the non-event count
    into administrative (``n_censored_administrative``, reached horizon
    without crossing the threshold) and truncated (``n_censored_truncated``,
    trajectory ended before horizon) bins. Counts and event rates refer to
    the reporting horizon, which can differ from the original follow-up.
    """
    if horizon is None:
        horizon = int(cohort["time_to_high_risk_threshold"].max())
    has_reason = "time_to_event_reason" in cohort.columns
    rows: list[dict[str, object]] = []
    for name, sub in cohort.groupby(group_col):
        times = sub["time_to_high_risk_threshold"].to_numpy()
        events = sub["event_observed"].to_numpy()
        rmst = restricted_mean_survival(times, events, horizon=horizon)
        observed = (events == 1) & (times <= horizon)
        row: dict[str, object] = {
            group_col: name,
            "n": int(len(sub)),
            "event_rate": float(observed.mean()),
            "rmst": rmst,
            "horizon": int(horizon),
        }
        if has_reason:
            row["n_events"] = int(observed.sum())
            row["n_censored_administrative"] = int((~observed & (times >= horizon)).sum())
            row["n_censored_truncated"] = int((~observed & (times < horizon)).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rmst", ascending=False).reset_index(drop=True)
