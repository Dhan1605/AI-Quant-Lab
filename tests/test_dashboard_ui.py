from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import app.dashboard as dashboard
import app.backtesting_ui as backtesting_ui


def _test_history() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=260, freq="B")
    close = pd.Series(np.linspace(100, 180, 260), index=index)
    frame = pd.DataFrame(
        {"Open": close - 1, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1000},
        index=index,
    )
    frame.attrs["provider"] = "Test provider"
    frame.attrs["last_data_timestamp"] = index[-1].isoformat()
    frame.attrs["retrieved_at_utc"] = "2024-12-31T00:00:00+00:00"
    return frame


def test_sidebar_navigation_exposes_ai_assistant(monkeypatch):
    monkeypatch.setattr(dashboard, "get_history", lambda ticker, period="2y": _test_history())
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)

    assert not app.exception
    navigation = app.sidebar.radio[0]
    assert "AI Research Assistant" in navigation.options

    navigation.set_value("AI Research Assistant").run(timeout=20)

    assert not app.exception
    assert any(item.value == "AI Research Assistant" for item in app.subheader)
    assert any(item.label == "Generate Research Report" for item in app.button)
    assert any("GEMINI_API_KEY" in item.value for item in app.warning)


def test_sidebar_navigation_exposes_ml_prediction_engine(monkeypatch):
    monkeypatch.setattr(dashboard, "get_history", lambda ticker, period="2y": _test_history())
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)

    navigation = app.sidebar.radio[0]
    navigation.set_value("ML Prediction Engine").run(timeout=20)

    assert not app.exception
    assert any(item.value == "ML Prediction Engine" for item in app.subheader)
    assert any(item.label == "Train Model" for item in app.button)
    assert any(item.label == "Prediction horizon (trading sessions)" for item in app.selectbox)


def test_sidebar_navigation_exposes_ml_model_evaluation(monkeypatch):
    monkeypatch.setattr(dashboard, "get_history", lambda ticker, period="2y": _test_history())
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)

    navigation = app.sidebar.radio[0]
    assert "ML Model Evaluation" in navigation.options
    navigation.set_value("ML Model Evaluation").run(timeout=20)

    assert not app.exception
    assert any(item.value == "ML Model Evaluation" for item in app.subheader)
    assert any("No held-out evaluation is available" in item.value for item in app.info)


def test_sidebar_navigation_exposes_ml_performance_investigation(monkeypatch):
    monkeypatch.setattr(dashboard, "get_history", lambda ticker, period="2y": _test_history())
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)

    navigation = app.sidebar.radio[0]
    assert "ML Performance Investigation" in navigation.options
    navigation.set_value("ML Performance Investigation").run(timeout=20)

    assert not app.exception
    assert any(item.value == "ML Performance Investigation" for item in app.subheader)
    assert any("Train a model from ML Prediction Engine" in item.value for item in app.info)


def test_strategy_backtester_shows_visible_configuration_controls(monkeypatch):
    monkeypatch.setattr(dashboard, "get_history", lambda ticker, period="2y": _test_history())
    monkeypatch.setattr(backtesting_ui, "get_history", lambda ticker, period="2y": _test_history())
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)
    navigation = app.sidebar.radio[0]
    assert "Strategy Backtester" in navigation.options
    navigation.set_value("Strategy Backtester").run(timeout=20)

    assert not app.exception
    assert any(item.value == "Strategy Backtester" for item in app.header)
    assert any(item.label == "Stock" for item in app.selectbox)
    strategy = next(item for item in app.selectbox if item.label == "Strategy")
    assert strategy.options == [
        "Buy and Hold", "Moving Average Crossover", "RSI Strategy",
        "Momentum Strategy", "ML Probability Strategy",
    ]
    assert any(item.label == "Initial capital (INR)" for item in app.number_input)
    assert any(item.label == "Brokerage" for item in app.number_input)
    assert any(item.label == "Slippage" for item in app.number_input)
    assert any(item.label == "RSI entry threshold" for item in app.number_input)
    assert any(item.label == "Stop-loss %" for item in app.number_input)
    assert any(item.label == "Run all five strategies" for item in app.checkbox)
    assert any(item.label == "Run Backtest" for item in app.button)


def test_strategy_backtester_runs_all_strategy_selections(monkeypatch):
    monkeypatch.setattr(dashboard, "get_history", lambda ticker, period="2y": _test_history())
    monkeypatch.setattr(backtesting_ui, "get_history", lambda ticker, period="2y": _test_history())
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)
    app.sidebar.radio[0].set_value("Strategy Backtester").run(timeout=20)
    app.checkbox[0].set_value(True).run(timeout=20)
    next(item for item in app.button if item.label == "Run Backtest").click().run(timeout=20)

    assert not app.exception
    assert any(item.value == "Strategy comparison" for item in app.subheader)
