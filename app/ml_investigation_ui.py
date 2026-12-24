"""Streamlit diagnostics for ML performance investigation."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ml_engine import TrainingResult
from app.ml_investigation import investigate_model_performance, run_development_horizon_experiments


def _calibration_plot(diagnostics: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
        line={"dash": "dot", "color": "#94a3b8"},
    ))
    for name, data in diagnostics["calibration"].items():
        points = data["points"]
        if points.empty:
            continue
        fig.add_trace(go.Scatter(
            x=points["mean_predicted_probability"],
            y=points["observed_positive_rate"],
            mode="lines+markers", name=name,
        ))
    fig.update_layout(
        title="Held-out calibration diagnostics",
        xaxis={"title": "Mean predicted probability", "range": [0, 1]},
        yaxis={"title": "Observed positive rate", "range": [0, 1]},
        height=420, paper_bgcolor="#111827", plot_bgcolor="#111827",
        font={"color": "#e5e7eb"}, margin={"l": 10, "r": 10, "t": 55, "b": 30},
    )
    return fig


def render_ml_performance_investigation() -> None:
    st.subheader("ML Performance Investigation")
    st.warning(
        "This page audits the latest held-out run. It does not alter the final test period or claim profitability."
    )
    result: TrainingResult = st.session_state.get("ml_training_result")
    if result is None:
        st.info("Train a model from ML Prediction Engine first. This page will then inspect that run without retraining it.")
        return

    diagnostics = investigate_model_performance(result)
    st.subheader("Class distribution")
    distribution = diagnostics["class_distribution"]
    rows = [{"window": name, **values} for name, values in distribution.items() if name != "development_validation_windows"]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    validation_windows = diagnostics["validation_windows"]
    if not validation_windows.empty:
        st.caption("Each validation window is shown separately; overlapping validation windows are not combined into a single independent sample.")
        st.dataframe(validation_windows, use_container_width=True, hide_index=True)

    st.subheader("Baseline verification")
    majority = diagnostics["majority_baseline"]
    momentum = diagnostics["momentum_baseline"]
    st.write(
        f"Majority baseline selected class **{majority['selected_class']}** from training positive rate "
        f"**{majority['training_positive_rate']:.3f}**. Predicts one class only: **{majority['predicts_one_class']}**. "
        f"Implementation matches expected behavior: **{majority['implementation_matches']}**."
    )
    st.write(
        f"Momentum baseline definition: {momentum['definition']}. "
        f"Implementation matches the held-out 20-day return feature: **{momentum['implementation_matches']}**."
    )

    st.subheader("Held-out probability and confusion diagnostics")
    st.dataframe(diagnostics["probability_diagnostics"], use_container_width=True, hide_index=True)
    st.dataframe(diagnostics["confusion_diagnostics"], use_container_width=True, hide_index=True)

    st.subheader("Training gap, Brier score, log loss, and calibration")
    if not diagnostics["model_gaps"].empty:
        st.dataframe(diagnostics["model_gaps"], use_container_width=True, hide_index=True)
    st.plotly_chart(_calibration_plot(diagnostics), use_container_width=True, config={"displaylogo": False})
    for name, calibration in diagnostics["calibration"].items():
        if calibration["unavailable_reason"]:
            st.caption(f"{name}: {calibration['unavailable_reason']}")

    st.subheader("Feature diagnostics")
    st.caption("Missingness is measured before dropping rolling-window warm-up rows. High correlation can make individual feature attribution unstable.")
    st.dataframe(diagnostics["missing_values"], use_container_width=True, hide_index=True)
    correlations = diagnostics["high_correlations"]
    if correlations.empty:
        st.success("No feature pair exceeded the absolute correlation threshold of 0.90 in the labeled data.")
    else:
        st.dataframe(correlations, use_container_width=True, hide_index=True)
    if diagnostics["zero_variance_features"]:
        st.warning(f"Zero-variance features: {', '.join(diagnostics['zero_variance_features'])}")

    for note in diagnostics["notes"]:
        st.caption(note)

    st.subheader("Development-only horizon experiments")
    st.caption(
        "These experiments use only dates before the existing final test start. They cannot change the final test result and are not automatically promoted to production."
    )
    if st.button("Run development-only horizon experiments", key="ml_horizon_experiments"):
        with st.spinner("Running experiments outside the untouched final test period…"):
            experiments = run_development_horizon_experiments(result)
        st.session_state["ml_horizon_experiments"] = experiments
    experiments = st.session_state.get("ml_horizon_experiments")
    if experiments is not None:
        st.dataframe(experiments, use_container_width=True, hide_index=True)
