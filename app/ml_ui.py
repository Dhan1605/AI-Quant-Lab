"""Streamlit presentation for the Phase 3 ML Prediction Engine."""

from dataclasses import asdict
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ai_provider import AIProviderError, build_ai_client
from app.config import Stock
from app.data_provider import DataProviderError, format_timestamp, get_history
from app.ml_engine import (
    LOGISTIC_REGRESSION, RANDOM_FOREST, XGBOOST,
    TrainingResult, available_models, comparison_table,
    generate_prediction, model_availability_note, train_models,
)
from app.ml_features import FeatureConfig, FeatureEngineeringError, build_feature_frame
from app.ml_storage import list_predictions, save_model_run, save_prediction
from app.prompts import build_ml_explanation_prompt


def _metric_value(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{float(value):.3f}"


def _probability_chart(prediction: dict) -> go.Figure:
    values = [prediction["probability_positive"], prediction["probability_non_positive"]]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=["Positive return", "Zero / negative return"],
            orientation="h",
            marker_color=["#22c55e", "#f87171"],
            text=[f"{value:.1%}" for value in values],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Model output probabilities",
        xaxis={"range": [0, 1], "tickformat": ".0%"},
        height=180,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#e5e7eb"},
        margin={"l": 10, "r": 20, "t": 45, "b": 20},
        showlegend=False,
    )
    return fig


def _comparison_view(result: TrainingResult) -> None:
    st.subheader("Model Performance")
    table = comparison_table(result)
    display = table.copy()
    for column in ["accuracy", "precision", "recall", "f1", "roc_auc", "validation_accuracy_mean"]:
        if column in display:
            display[column] = display[column].map(lambda value: "—" if pd.isna(value) else f"{value:.3f}")
    for column in ["brier_score", "log_loss", "validation_accuracy_std"]:
        if column in display:
            display[column] = display[column].map(lambda value: "—" if pd.isna(value) else f"{value:.3f}")
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.caption(
        "Out-of-sample metrics use the final chronological test window. "
        "Validation mean/std are walk-forward windows inside the training period."
    )
    st.caption(
        "Baselines are included for context. A higher accuracy alone does not make a model preferable; "
        "calibration, Brier score, and stability also matter."
    )


def _feature_importance_display(frame: pd.DataFrame, limit: int = 12) -> pd.DataFrame:
    """Create the one sorted frame consumed by both chart and table."""

    return frame.sort_values(
        ["permutation_importance", "native_importance_normalized"],
        ascending=[False, False],
        kind="mergesort",
    ).head(limit).copy()


def _feature_importance_view(result: TrainingResult, selected_model: str) -> None:
    run = result.runs[selected_model]
    st.subheader("Feature Importance")
    importance = _feature_importance_display(run.feature_importance)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=importance["native_importance_normalized"],
            y=importance["feature"],
            orientation="h",
            name="Native magnitude",
            marker_color="#38bdf8",
        )
    )
    fig.add_trace(
        go.Bar(
            x=importance["permutation_importance_normalized"],
            y=importance["feature"],
            orientation="h",
            name=f"Permutation ({importance['permutation_metric'].iloc[0]})",
            marker_color="#f59e0b",
        )
    )
    fig.update_layout(
        title=f"{selected_model} global importance diagnostics",
        xaxis_title="Normalized diagnostic magnitude (permutation retains sign)",
        height=430,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font={"color": "#e5e7eb"},
        margin={"l": 10, "r": 10, "t": 50, "b": 20},
        barmode="group",
        showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
    st.dataframe(importance, use_container_width=True, hide_index=True)
    st.caption(
        "Native magnitude is absolute Logistic Regression coefficient size (signed coefficients remain in the table) "
        "or the model's native tree importance. Permutation importance measures the change in the out-of-sample "
        "metric after shuffling one feature; negative values mean that shuffling improved that metric in this sample."
    )
    st.caption(
        "Correlated features can split coefficient magnitude or substitute for one another under permutation. "
        "Therefore neither diagnostic proves causation, and low or negative permutation importance does not prove a feature is economically irrelevant."
    )


def _save_model_metadata(stock: Stock, result: TrainingResult) -> dict:
    model_ids = {}
    config = {
        "horizon": result.horizon,
        "target_definition": result.target_definition,
        "feature_names": result.feature_names,
    }
    for name, run in result.runs.items():
        model_ids[name] = save_model_run(
            ticker=stock.ticker,
            model_name=name,
            model_version=f"phase3-{result.trained_at_utc}",
            horizon=result.horizon,
            feature_version="phase3-v1",
            feature_config=config,
            metrics=run.evaluation,
            train_start=run.train_start,
            train_end=run.train_end,
            test_start=run.test_start,
            test_end=run.test_end,
            training_rows=run.training_rows,
            trained_at_utc=run.trained_at_utc,
        )
    return model_ids


def render_ml_prediction_engine(stock: Stock, period: str = "5y") -> None:
    """Render the ML page while keeping all calculations in app.ml_engine."""

    st.subheader("ML Prediction Engine")
    st.warning(
        "Research and education only. This model estimates historical patterns for a positive "
        "forward return; it is not a guaranteed confidence level, buy/sell signal, or trading instruction."
    )
    st.caption(
        "Target: 1 when the close-to-close return over the selected horizon is positive, otherwise 0. "
        "Features are calculated only from information available on each historical date."
    )

    horizon = st.selectbox("Prediction horizon (trading sessions)", [5, 10, 20], index=0, key="ml_horizon")
    lookback = st.selectbox("ML history", ["3y", "5y", "max"], index=1, key="ml_lookback")
    models = available_models()
    selected_model = st.selectbox("Model", models, key="ml_model")
    st.caption(f"{model_availability_note()} · Random seed: 42 · Stock: {stock.symbol}")

    train_key = f"{stock.ticker}:{lookback}:{horizon}"
    result: Optional[TrainingResult] = st.session_state.get("ml_training_result")
    if st.session_state.get("ml_training_key") != train_key:
        result = None

    if st.button("Train Model", type="primary", key="ml_train_button", use_container_width=True):
        try:
            with st.spinner(f"Retrieving {lookback} history and training models…"):
                raw = get_history(stock.ticker, period=lookback)
                feature_frame = build_feature_frame(raw, FeatureConfig(horizon=horizon))
                result = train_models(feature_frame, FeatureConfig(horizon=horizon))
                model_ids = _save_model_metadata(stock, result)
            st.session_state["ml_training_result"] = result
            st.session_state["ml_training_key"] = train_key
            st.session_state["ml_model_ids"] = model_ids
            st.session_state.pop("ml_prediction", None)
            st.success("Models trained and metadata saved locally.")
        except (DataProviderError, FeatureEngineeringError, ValueError) as exc:
            st.error(f"Could not train the ML models: {exc}")
            result = None

    if result is None:
        st.info("Choose the stock, horizon, and model, then click Train Model. The first run may take a moment to retrieve history.")
        return

    st.caption(
        f"Training period: {format_timestamp(result.train_start)} → {format_timestamp(result.train_end)} · "
        f"Test period: {format_timestamp(result.test_start)} → {format_timestamp(result.test_end)} · "
        f"Training rows: {result.training_rows:,} · Test rows: {result.test_rows:,}"
    )
    st.caption(f"Target distribution: {result.target_distribution} · Trained at UTC: {result.trained_at_utc}")
    _comparison_view(result)

    prediction_col, explanation_col = st.columns([1, 1])
    with prediction_col:
        if st.button("Generate Prediction", key="ml_prediction_button", use_container_width=True):
            try:
                prediction = generate_prediction(result, selected_model)
                model_id = st.session_state.get("ml_model_ids", {}).get(selected_model)
                prediction_id = save_prediction(stock.ticker, model_id, prediction)
                prediction["id"] = prediction_id
                prediction["stock"] = stock.symbol
                st.session_state["ml_prediction"] = prediction
            except (FeatureEngineeringError, ValueError) as exc:
                st.error(f"Could not generate the prediction: {exc}")
    with explanation_col:
        explain_clicked = st.button("Explain with Ollama", key="ml_explain_button", use_container_width=True)

    prediction = st.session_state.get("ml_prediction")
    if prediction:
        st.divider()
        st.subheader(f"{prediction['stock']} · Forward return research prediction")
        left, right = st.columns([1, 1])
        with left:
            st.metric("Positive-return probability", f"{prediction['probability_positive']:.1%}")
            st.metric("Non-positive probability", f"{prediction['probability_non_positive']:.1%}")
        with right:
            st.plotly_chart(_probability_chart(prediction), use_container_width=True, config={"displaylogo": False})
        st.caption(
            f"Model: {prediction['model']} · Horizon: {prediction['horizon']} sessions · "
            f"Prediction date: {format_timestamp(prediction['prediction_date'])} · "
            f"Latest underlying market date: {format_timestamp(prediction['latest_market_data_date'])}"
        )
        st.caption(
            f"Production training sample: {prediction['training_sample_size']:,} rows · "
            f"Model trained: {format_timestamp(prediction['last_model_training_date'])} · "
            f"Prediction ID: {prediction['id']}"
        )
        if explain_clicked:
            try:
                client = build_ai_client()
                explanation_prompt = build_ml_explanation_prompt(
                    stock.symbol,
                    prediction,
                    result.runs[selected_model].evaluation,
                    result.runs[selected_model].feature_importance.head(10).to_dict("records"),
                )
                with st.spinner("Asking Ollama to explain the calculated result…"):
                    explanation = client.generate(explanation_prompt)
                st.subheader("Ollama explanation")
                st.markdown(explanation.text)
                st.caption("Ollama explains the Python-calculated output; it does not create or modify the probabilities.")
            except (AIProviderError, ValueError) as exc:
                st.error(f"Could not generate an Ollama explanation: {exc}")

    _feature_importance_view(result, selected_model)

    history = list_predictions(stock.ticker)
    if history:
        st.subheader("Prediction History")
        history_frame = pd.DataFrame(history)
        st.dataframe(
            history_frame[
                [
                    "id", "model_name", "horizon", "prediction_date",
                    "probability_positive", "probability_non_positive",
                    "predicted_class", "created_at_utc",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
