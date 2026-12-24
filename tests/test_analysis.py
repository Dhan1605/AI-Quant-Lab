import numpy as np
import pandas as pd

from app.analysis import compute_stock_summary, normalize_for_comparison, research_notes


def make_prices(rows: int = 260) -> pd.DataFrame:
    index = pd.date_range("2023-01-01", periods=rows, freq="B")
    close = pd.Series(np.linspace(100, 180, rows), index=index)
    frame = pd.DataFrame({"Close": close}, index=index)
    frame["RSI_14"] = 55.0
    frame["MACD"] = 2.0
    frame["MACD_signal"] = 1.5
    frame.attrs["last_data_timestamp"] = index[-1].isoformat()
    frame.attrs["retrieved_at_utc"] = "2024-01-01T00:00:00+00:00"
    return frame


def test_summary_contains_backward_looking_metrics():
    frame = make_prices()
    summary = compute_stock_summary(frame, "TEST.NS", "TEST")

    assert summary["Ticker"] == "TEST.NS"
    assert summary["Last close"] == 180.0
    assert summary["Period return %"] > 79
    assert summary["52-week high"] == 180.0
    assert summary["52-week low"] > 100
    assert summary["Annualized volatility %"] > 0
    assert summary["Trend"] in {"Strong upward alignment", "Upward bias", "Mixed / range-bound"}
    assert "MACD is above" in research_notes(summary)[-1]


def test_comparison_is_indexed_to_100():
    first = make_prices()
    second = make_prices()
    second["Close"] = second["Close"] * 2

    comparison = normalize_for_comparison([("First", first), ("Second", second)])
    assert comparison.iloc[0]["First"] == 100
    assert comparison.iloc[0]["Second"] == 100
    assert comparison.iloc[-1]["First"] == comparison.iloc[-1]["Second"]
