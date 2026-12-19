"""Per-coefficient sensitivity audit."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from icg_cast.coefficients import CoefficientCard, CoefficientRegistry, use_registry
from icg_cast.coefficients import registry as default_registry

MetricFn = Callable[[pd.DataFrame], dict[str, float]]
SimulateFn = Callable[[Any], tuple[pd.DataFrame, dict[str, pd.DataFrame]]]

LOAD_BEARING_THRESHOLD = 0.20
HEATMAP_LIMIT = 10


def default_sensitivity_metrics(cohort: pd.DataFrame) -> dict[str, float]:
    """Small downstream metric set used by the coefficient sensitivity CLI."""
    return {
        "event_probability_mean": float(cohort["future_event_probability"].mean()),
        "latent_risk_mean": float(cohort["state_final_latent_risk"].mean()),
        "dna_adducts_mean": float(cohort["state_final_DNA_adducts"].mean()),
        "ros_mean": float(cohort["state_final_ROS"].mean()),
        "clone_fraction_mean": float(cohort["state_final_clone_fraction"].mean()),
    }


def _scale_value(value: object, scale: float) -> object:
    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        values = np.asarray(value, dtype=float)
        arr = values * scale
        if np.all((0.0 <= values) & (values <= 1.0)):
            arr = np.clip(arr, 0.0, 1.0)
        return tuple(float(x) for x in arr)
    scaled = float(value) * scale
    if isinstance(value, int):
        return int(round(max(0.0, scaled)))
    if 0.0 <= float(value) <= 1.0:
        return float(np.clip(scaled, 0.0, 1.0))
    return scaled


def _scaled_registry(
    base: CoefficientRegistry,
    card: CoefficientCard,
    scale: float,
) -> CoefficientRegistry:
    return base.replace_cards([replace(card, default_value=_scale_value(card.default_value, scale))])


def _config_with_n(base_config: Any, n_samples: int | None) -> Any:
    if n_samples is None or not hasattr(base_config, "n"):
        return base_config
    return replace(base_config, n=int(n_samples))


def _sensitivity_cards(
    registry: CoefficientRegistry,
    names: Sequence[str] | None,
) -> list[CoefficientCard]:
    """Validate a focused selection in full before running any simulations."""
    if names is None:
        cards = [card for card in registry if not card.is_string]
    else:
        if isinstance(names, str):
            names = [names]
        selected = dict.fromkeys(name.strip() for name in names)
        unknown = [name for name in selected if name not in registry]
        if unknown:
            raise ValueError(f"Unknown coefficient(s): {', '.join(map(repr, unknown))}")
        cards = [registry.card(name) for name in selected]
        categorical = [card.name for card in cards if card.is_string]
        if categorical:
            raise ValueError(f"Cannot scale non-numeric coefficient(s): {', '.join(categorical)}")
    if not cards:
        raise ValueError("Select at least one numeric coefficient for the sensitivity audit.")
    return cards


def run_coefficient_sensitivity_audit(
    simulate_fn: SimulateFn,
    base_config: Any,
    metrics_fn: MetricFn = default_sensitivity_metrics,
    coefficients_to_test: Sequence[str] | None = None,
    output_dir: str | Path = "outputs/audit",
    n_samples: int | None = 300,
    scales: Sequence[float] = (0.5, 1.0, 2.0),
) -> pd.DataFrame:
    """Sweep each coefficient and record downstream metric movement.

    By default, audit all numeric cards. Explicit selections must contain
    only known numeric cards. Use the same config and seed across scales,
    measuring change against the 1x run or the nearest supplied scale.
    """
    base_registry = default_registry()
    cards = _sensitivity_cards(base_registry, coefficients_to_test)
    if len(scales) == 0:
        raise ValueError("Provide at least one scale for the sensitivity audit.")
    config = _config_with_n(base_config, n_samples)

    rows: list[dict[str, object]] = []
    for card in cards:
        metric_by_scale: dict[float, dict[str, float]] = {}
        for scale in scales:
            active = _scaled_registry(base_registry, card, float(scale))
            with use_registry(active):
                cohort, _ = simulate_fn(config)
            metrics = metrics_fn(cohort)
            if not metrics:
                raise ValueError(
                    f"The sensitivity audit produced no metrics for {card.name} at scale {scale}."
                )
            if not all(np.isfinite(value) for value in metrics.values()):
                raise ValueError(f"Non-finite sensitivity metric for {card.name} at scale {scale}.")
            metric_by_scale[float(scale)] = metrics

        baseline = metric_by_scale.get(1.0)
        if baseline is None:
            baseline_scale = min(metric_by_scale, key=lambda s: abs(s - 1.0))
            baseline = metric_by_scale[baseline_scale]

        for scale, metrics in metric_by_scale.items():
            for metric_name, value in metrics.items():
                base_value = float(baseline[metric_name])
                denom = max(abs(base_value), 1e-8)
                rows.append(
                    {
                        "coefficient": card.name,
                        "scale": scale,
                        "metric": metric_name,
                        "value": float(value),
                        "baseline_value": base_value,
                        "relative_change": (float(value) - base_value) / denom,
                        "evidence_level": card.evidence_level,
                        "source": card.source,
                    }
                )

    df = pd.DataFrame(rows)
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "coefficient_sensitivity.csv", index=False)
    _generate_sensitivity_heatmap(df, outdir / "coefficient_sensitivity_heatmap.png")
    _auto_flag_coefficients(df, outdir / "coefficient_flags.csv")
    return df


def _generate_sensitivity_heatmap(df: pd.DataFrame, path: Path) -> None:
    """Generate a compact heatmap of max absolute relative changes."""
    pivot = (
        df.assign(abs_change=df["relative_change"].abs())
        .pivot_table(index="coefficient", columns="metric", values="abs_change", aggfunc="max")
        .fillna(0.0)
    )
    top = pivot.max(axis=1).nlargest(HEATMAP_LIMIT).index
    pivot = pivot.loc[top]
    values = pivot.to_numpy(dtype=float)
    fig = Figure(figsize=(11, max(3.5, 2.4 + 0.38 * len(pivot))))
    ax = fig.subplots()
    im = ax.imshow(values, aspect="auto", cmap="magma", vmin=0, vmax=max(values.max(), LOAD_BEARING_THRESHOLD))
    if len(pivot.columns) <= 8:
        for (row, col), value in np.ndenumerate(values):
            color = "black" if im.norm(value) > 0.65 else "white"
            ax.text(col, row, f"{value:.1%}", ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(np.arange(len(pivot.columns)), labels=list(pivot.columns), rotation=35, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)), labels=list(pivot.index))
    ax.set_title("Maximum absolute relative change by coefficient", pad=12)
    # Matplotlib 3.7 and 3.8 can misread the percent sign in a bare format string.
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, format=StrMethodFormatter("{x:.0%}"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def identify_load_bearing_coefficients(
    sensitivity_df: pd.DataFrame,
    threshold: float = LOAD_BEARING_THRESHOLD,
) -> list[str]:
    """Return every coefficient exceeding the threshold on at least one metric."""
    if sensitivity_df.empty:
        return []
    exceeds = sensitivity_df["relative_change"].abs() > threshold
    return sorted(sensitivity_df.loc[exceeds, "coefficient"].unique())


def _auto_flag_coefficients(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Apply the review rule to the entire sweep, independently of the heatmap."""
    summary = (
        df.assign(max_change=df["relative_change"].abs())
        .groupby("coefficient")
        .agg(
            max_change=("max_change", "max"),
            evidence_level=("evidence_level", "first"),
            source=("source", "first"),
        )
    )
    candidates = summary.loc[summary["max_change"] < 0.01].assign(
        flag="CANDIDATE_FOR_REMOVAL",
        requires_action=False,
        reason="<1% movement on every audited metric",
    )
    influential = summary.loc[identify_load_bearing_coefficients(df)].sort_values(
        "max_change",
        ascending=False,
        kind="stable",
    )
    flagged = influential.assign(
        flag="LOAD_BEARING",
        requires_action=~influential["evidence_level"].isin(["E1", "E2"]),
        reason=f">{LOAD_BEARING_THRESHOLD:.0%} movement on at least one audited metric",
    )
    columns = ["coefficient", "flag", "max_change", "evidence_level", "source", "requires_action", "reason"]
    flags = pd.concat([candidates, flagged]).reset_index()[columns]
    flags.to_csv(path, index=False)
    return flags
