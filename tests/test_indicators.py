import numpy as np
import pandas as pd
import pytest

from app.indicators import add_indicators, add_macd, add_moving_averages, add_rsi


def make_prices(rows: int = 260) -> pd.DataFrame:
    index = pd.date_range("2023-01-01", periods=rows, freq="B")
    close = pd.Series(np.linspace(100, 180, rows) + np.sin(np.arange(rows)), index=index)
    return pd.DataFrame(
        {"Open": close - 1, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1000},
        index=index,
    )


def test_add_indicators_creates_expected_columns_and_does_not_mutate_input():
    prices = make_prices()
    enriched = add_indicators(prices)

    assert "SMA_20" not in prices.columns
    assert {"SMA_20", "SMA_50", "SMA_200", "RSI_14", "MACD", "MACD_signal", "MACD_hist"}.issubset(enriched.columns)
    assert enriched["SMA_20"].iloc[-1] > 0
    assert enriched["RSI_14"].dropna().between(0, 100).all()
    assert enriched["MACD_hist"].notna().sum() > 0


def test_rsi_is_bounded_for_flat_prices():
    prices = make_prices(40)
    prices["Close"] = 100.0
    rsi = add_rsi(prices)["RSI_14"].dropna()
    assert not rsi.empty
    assert (rsi == 50).all()


def test_invalid_indicator_parameters_raise():
    prices = make_prices()
    with pytest.raises(ValueError):
        add_moving_averages(prices, windows=(0,))
    with pytest.raises(ValueError):
        add_rsi(prices, period=0)
    with pytest.raises(ValueError):
        add_macd(prices, fast_period=26, slow_period=12)
