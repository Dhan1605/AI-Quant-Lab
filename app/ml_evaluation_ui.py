"""Dedicated held-out ML Model Evaluation dashboard."""

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_provider import format_timestamp
from app.ml_engine import (
    BASELINE_MAJORITY, BASELINE_MOMENTUM, TrainingResult,
    comparison_table,
)
from app.ml_evaluation import calibration_points, evaluation_ranges, held_out_predictions


MODEL_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "brier_score", "log_loss"]


def _display_metric(value) -> str:
    return "Unavailable" if value is None or pd.isna(value) else f"{float(value):.4f}"


def _metric_table(result: TrainingResult) -> pd.DataFrame:
    table = comparison_table(result)
    columns = ["model"] + [column for column in MODEL_METRICS if column in table.columns]
    display = table[columns].copy()
    for column in MODEL_METRICS:
        if column in display:
            display[column] = display[column].map(_display_metric)
    return display


def _performance_chart(result: TrainingResult) -> go.Figure:
    table = comparison_table(result)
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig = go.Figure()
    colors = ["#38bdf8", "#a78bfa", "#22c55e", "#f59e0b", "#fb7185"]
    for index, metric in enumerate(metrics):
        if metric not in table:
            continue
        fig.add_trace(
            go.Bar(
                x=table["model"],
                y=table[metric],
                name=metric.replace("_", " ").title(),
                marker_color=colors[index],
            )
        )
    fig.update_layout(
        title="Held-out classification metrics",
        barmode="group",
        yaxis={"range": [0, 1], "title": "Score"},
        height=430,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#e5e7eb"},
        margin={"l": 10, "r": 10, "t": 55, "b": 30},
        legend={"orientation": "h", "y": 1.12},
    )
    return fig


def _confusion_matrix_chart(result: TrainingResult, name: str) -> go.Figure:
    output = held_out_predictions(result, name)
    actual = np.asarray(output["y_true"], dtype=int)
    predicted = np.asarray(output["y_prediction"], dtype=int)
    matrix = np.zeros((2, 2), dtype=int)
    for actual_value, predicted_value in zip(actual, predicted):
        matrix[actual_value, predicted_value] += 1
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            text=matrix,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=f"{name} · held-out confusion matrix",
        height=330,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#e5e7eb"},
        margin={"l": 10, "r": 10, "t": 55, "b": 20},
    )
    return fig


def _calibration_chart(result: TrainingResult, names: List[str]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
            line={"color": "#94a3b8", "dash": "dot"},
        )
    )
    colors = ["#38bdf8", "#a78bfa", "#22c55e", "#f59e0b", "#fb7185"]
    unavailable = []
    for index, name in enumerate(names):
        points, reason = calibration_points(result, name)
        if reason:
            unavailable.append(f"{name}: {reason}")
            continue
        fig.add_trace(
            go.Scatter(
                x=points["mean_predicted_probability"],
                y=points["observed_positive_rate"],
                mode="lines+markers",
                name=name,
                line={"color": colors[index % len(colors)]},
            )
        )
    fig.update_layout(
        title="Held-out probability calibration",
        xaxis={"title": "Mean predicted probability", "range": [0, 1]},
        yaxis={"title": "Observed positive rate", "range": [0, 1]},
        height=470,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#e5e7eb"},
        margin={"l": 10, "r": 10, "t": 55, "b": 35},
    )
    return fig, unavailable


def render_ml_model_evaluation() -> None:
    """Render held-out evaluation only; never retrain models on this page."""

    st.subheader("ML Model Evaluation")
    st.warning(
        "This page displays genuine held-out test predictions from the most recent training run. "
        "It never retrains models and does not show training-set performance as out-of-sample performance."
    )
    result = st.session_state.get("ml_training_result")
    if result is None or not hasattr(result, "evaluation_predictions"):
        st.info(
            "No held-out evaluation is available in this session. Open ML Prediction Engine, train the models once, "
            "then return here."
        )
        return

    names = list(result.evaluation_predictions.keys())
    main_models = [name for name in names if name not in {BASELINE_MAJORITY, BASELINE_MOMENTUM}]
    selected_name = st.selectbox("Detailed diagnostics", names, key="ml_evaluation_model")
    st.caption(
        f"Overall training range: {format_timestamp(result.train_start)} → {format_timestamp(result.train_end)} · "
        f"Overall test range: {format_timestamp(result.test_start)} → {format_timestamp(result.test_end)} · "
        f"Production labeled sample: {result.training_rows:,} · Held-out test sample: {result.test_rows:,}"
    )

    st.subheader("Performance comparison table")
    st.dataframe(_metric_table(result), use_container_width=True, hide_index=True)
    st.caption(
        "Accuracy, precision, recall, F1, ROC-AUC, Brier score, and log loss are calculated from held-out test predictions. "
        "Unavailable means the test sample cannot support that metric."
    )
    st.plotly_chart(_performance_chart(result), use_container_width=True, config={"displaylogo": False})

    st.subheader("Training, validation, and test windows")
    ranges = []
    for name in names:
        metadata = evaluation_ranges(result, name)
        ranges.append({"Model": name, **metadata})
    ranges_frame = pd.DataFrame(ranges)
    for column in ["training_start", "training_end", "validation_start", "validation_end", "test_start", "test_end"]:
        if column in ranges_frame:
            ranges_frame[column] = ranges_frame[column].map(
                lambda value: value if value.startswith("Unavailable") else format_timestamp(value)
            )
    st.dataframe(ranges_frame, use_container_width=True, hide_index=True)
    st.caption(
        "Validation rows are the walk-forward validation windows inside the training period. "
        "Baselines have no fitted validation windows, so their validation range is unavailable by design."
    )

    st.subheader("Confusion matrix")
    st.plotly_chart(_confusion_matrix_chart(result, selected_name), use_container_width=True, config={"displaylogo": False})
    st.caption("Rows are actual classes; columns are predicted classes. Class 1 means the forward return was positive.")

    st.subheader("Calibration curve")
    calibration, unavailable = _calibration_chart(result, names)
    st.plotly_chart(calibration, use_container_width=True, config={"displaylogo": False})
    for message in unavailable:
        st.caption(message)
    st.caption(
        "Calibration uses held-out probabilities grouped into quantile bins. A curve close to the diagonal means "
        "predicted probabilities were closer to observed frequencies in this test sample; it is not a guarantee of future calibration."
    )
