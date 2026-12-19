"""Draw result tables and charts for the optional Streamlit application."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

_MODELS = {
    "logistic_l2": "L2 logistic regression",
    "random_forest": "Random forest",
    "extra_trees": "Extra Trees",
}
_FEATURES = {
    "chemical_KCC_host": "Chemical, KCC and host",
    "qAOP_state_final": "Final qAOP state",
    "qAOP_state_auc": "qAOP state AUC",
    "qAOP_state": "Combined qAOP states",
    "transcriptomic": "Transcriptomic",
    "epigenomic": "Epigenomic",
    "mutational_signature": "Mutational signature",
    "multiomics_plus_qAOP": "Multiomics + qAOP",
}
_SCORES = {"roc_auc": "AUROC", "average_precision": "Average precision", "brier_score": "Brier score"}
_ARCHETYPES = {
    "inert_control": "Inert control",
    "pah_tobacco_like": "PAH/tobacco-like",
    "aflatoxin_like": "Aflatoxin-like",
    "aristolochic_like": "Aristolochic-like",
    "cyp2e1_ros_like": "CYP2E1/ROS-like",
    "metal_epigenetic_like": "Metal/epigenetic",
    "endocrine_receptor_like": "Endocrine receptor",
    "immune_suppression_like": "Immune suppression",
}


def diagnostic_table(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the original column names and numeric precision in the downloadable files."""
    names = {
        **_SCORES,
        "n": "Subjects",
        "recovery_r2": "Recovery R²",
        "permutation_importance_mean_auc_drop": "Mean AUROC drop",
        "permutation_importance_sd": "SD of AUROC drop",
        "best_multiomics_model": "Model",
        "scored": "Scored under prior",
    }
    return data.replace({"best_multiomics_model": _MODELS}).rename(
        columns=lambda name: names.get(name, name.replace("_", " ").capitalize().replace("dgp", "DGP"))
    )


def show_cohort(simulation: dict[str, Any]) -> None:
    config = simulation["config"]
    summary = simulation["summary"]
    st.caption(
        f"{summary['n_rows']:,} synthetic subjects · {config['months']} months · "
        f"{summary['events']:,} transition events ({summary['event_rate']:.1%}) · Seed {config['seed']}"
    )


def show_trajectories(simulation: dict[str, Any], scope: str) -> None:
    trajectories = simulation.get("trajectories")
    if not trajectories:
        return
    data = pd.concat(
        frame[["month", "latent_risk"]].assign(Archetype=_ARCHETYPES.get(name, name.replace("_", " ")))
        for name, frame in trajectories.items()
    )
    selected = alt.selection_point(fields=["Archetype"], bind="legend")
    chart = (
        alt.Chart(data)
        .mark_line(point=simulation["config"]["months"] == 1, strokeWidth=2)
        .encode(
            x=alt.X("month:Q", title="Simulated month", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("latent_risk:Q", title="Latent risk", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Archetype:N", legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=126)
            ),
            opacity=alt.condition(selected, alt.value(1), alt.value(0.12)),
            tooltip=[
                "Archetype:N",
                alt.Tooltip("month:Q", title="Month"),
                alt.Tooltip("latent_risk:Q", title="Latent risk", format=".3f"),
            ],
        )
        .add_params(selected)
        .properties(height=220)
    )
    st.caption("One simulated subject per exposure archetype. Select a legend entry to focus on its trajectory.")
    st.altair_chart(chart, key=f"{scope}_trajectories", width="stretch")


def _show_rankings(metrics: pd.DataFrame, scope: str) -> None:
    score = st.radio("Comparison metric", list(_SCORES.values()), horizontal=True, key=f"{scope}_metric")
    direction = "lower is better" if score == "Brier score" else "higher is better"
    chart = (
        alt.Chart(metrics)
        .mark_point(filled=True, size=70)
        .encode(
            x=alt.X(score, type="quantitative", title=f"{score} · {direction}", scale=alt.Scale(zero=False)),
            y=alt.Y("Feature set:N", title=None, sort=None, axis=alt.Axis(labelLimit=140)),
            yOffset="Model:N",
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(range=["#08796f", "#385b96", "#be7119"]),
                legend=alt.Legend(orient="bottom", columns=1, title=None),
            ),
            shape=alt.Shape("Model:N", legend=alt.Legend(orient="bottom", columns=1, title=None)),
            tooltip=["Feature set:N", "Model:N", alt.Tooltip(score, type="quantitative", format=".4f")],
        )
        .properties(height=36 * metrics["Feature set"].nunique())
    )
    st.altair_chart(chart, key=f"{scope}_comparison", width="stretch")


def show_model_comparison(result: dict[str, Any], scope: str) -> None:
    training = result["train"]
    bundle = training["bundle"]
    metrics = training["metrics"]
    candidates = metrics[metrics["feature_set"] == bundle["feature_set"]]
    chosen = candidates[candidates["model"] == bundle["model_name"]].iloc[0]
    leaders = metrics[metrics["roc_auc"] == metrics["roc_auc"].max()]
    test_size = bundle["n_test"]
    evaluation = result.get("evaluate")
    st.markdown("#### Model comparison")
    if bundle["target"] != "future_cancer_transition_event":
        st.text(f"Target column · {bundle['target']}")
    if evaluation is None:
        st.caption(f"Model selection used {test_size:,} test subjects. Additional evaluation was off.")
    elif evaluation["full_cohort"]:
        st.caption(f"Model selection used {test_size:,} test subjects.")
        st.warning(
            f"Full-cohort evaluation includes the {bundle['n_train']:,} subjects used for training. "
            "The comparisons below use test scores only."
        )
    else:
        st.caption(f"Model selection and evaluation used the same {test_size:,} test subjects.")

    def show_model(row: pd.Series, label: str, reason: str) -> None:
        description, value = st.columns([3, 1], vertical_alignment="center")
        description.caption(label)
        description.markdown(f"**{_MODELS[row['model']]} · {_FEATURES[row['feature_set']]}**")
        description.caption(reason)
        value.metric("AUROC", f"{row['roc_auc']:.3f}")

    with st.container(border=True, key=f"icg_selected_{scope}"):
        reason = f"Highest AUROC among {len(candidates)} models using this feature set."
        if chosen["roc_auc"] == leaders.iloc[0]["roc_auc"]:
            reason += " Also highest overall." if len(leaders) == 1 else " Tied for highest overall."
        show_model(chosen, "Selected model", reason)
    if chosen["roc_auc"] < leaders.iloc[0]["roc_auc"]:
        reason = f"Highest score across {metrics['feature_set'].nunique()} feature sets."
        if len(leaders) > 1:
            reason += f" Shared by {len(leaders)} models."
        show_model(leaders.iloc[0], "Highest AUROC overall", reason)

    display = metrics.replace({"model": _MODELS, "feature_set": _FEATURES}).rename(
        columns={"feature_set": "Feature set", "model": "Model", "n_features": "Features", **_SCORES}
    )
    if training["plots"]:
        _show_rankings(display, scope)
    with st.expander(f"Compare all {len(metrics)} models on the test split", on_change="rerun") as panel:
        if panel.open:
            st.dataframe(display, hide_index=True)


def show_benchmark(result: dict[str, Any]) -> None:
    summary = result["summary"]
    scores = [
        ("AUROC", "auroc", "Ability to rank simulated events above non-events. Higher is better."),
        ("Average precision", "auprc", "Precision averaged over increases in recall. Higher is better."),
        ("Brier score", "brier", "Mean squared error of event probabilities. Lower is better."),
    ]
    for column, (label, key, help_text) in zip(st.columns(len(scores)), scores, strict=True):
        column.metric(label, f"{summary[key]:.3f}", help=help_text)

    st.markdown("#### Intervention conformity")
    st.caption(
        "A model response passes when its mean risk change matches the expected direction and "
        f"reaches a magnitude of at least {summary['response_threshold']:g}. "
        "Only interventions with an expected direction count."
    )
    intervention = result["intervention"]
    references = {
        "prior": "Structural prior",
        "dgp": "Cohort equation",
        "oracle": "Reference risk oracle",
        "biology": "Biological risk equation",
    }
    rows = []
    for key, name in references.items():
        scored = intervention[f"expected_direction_{key}"].ne(0)
        passed = intervention.loc[scored, f"passes_{key}"].sum()
        rows.append(
            {
                "Reference": name,
                "Passed": f"{passed} of {scored.sum()}" if scored.any() else "Unscored",
                "Conformity": summary[f"{key}_conformity"] * 100,
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            "Conformity": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%")
        },
    )

    st.markdown("#### Bottleneck recovery")
    st.caption(f"Mean test R² across the simulated states is {summary['recovery_r2_mean']:.3f}.")
    recovery = result["recovery"].copy()
    recovery["State"] = recovery["bottleneck_unit"].str.removeprefix("state_final_").str.replace("_", " ")
    chart = (
        alt.Chart(recovery)
        .mark_bar(color="#08796f", size=13)
        .encode(
            x=alt.X("recovery_r2:Q", title="Test R²", scale=alt.Scale(domainMax=1)),
            y=alt.Y("State:N", title=None, sort="-x"),
            tooltip=["State:N", alt.Tooltip("recovery_r2:Q", title="Test R²", format=".3f")],
        )
        .properties(height=25 * len(recovery))
    )
    st.altair_chart(chart, key="benchmark_recovery", width="stretch")
