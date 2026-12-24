"""Technical indicators calculated only from retrieved historical prices."""

from typing import Iterable, Tuple

import numpy as np
import pandas as pd


def _validate_close(frame: pd.DataFrame) -> None:
    if "Close" not in frame.columns:
        raise ValueError("An OHLCV DataFrame with a Close column is required.")
    if frame.empty:
        raise ValueError("Cannot calculate indicators on an empty DataFrame.")


def add_moving_averages(
    frame: pd.DataFrame,
    windows: Iterable[int] = (20, 50, 200),
) -> pd.DataFrame:
    """Add simple moving averages without mutating the caller's DataFrame."""

    _validate_close(frame)
    result = frame.copy()
    for window in windows:
        if window <= 0:
            raise ValueError("Moving-average windows must be positive.")
        result[f"SMA_{window}"] = result["Close"].rolling(window=window, min_periods=window).mean()
    return result


def add_rsi(frame: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Add a Wilder-style RSI bounded between 0 and 100."""

    _validate_close(frame)
    if period <= 0:
        raise ValueError("RSI period must be positive.")
    result = frame.copy()
    delta = result["Close"].diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    average_gain = gains.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    average_loss = losses.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative_strength))
    flat = (average_gain == 0) & (average_loss == 0)
    rsi = rsi.mask(flat, 50).clip(lower=0, upper=100)
    result[f"RSI_{period}"] = rsi
    return result


def add_macd(
    frame: pd.DataFrame,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> pd.DataFrame:
    """Add MACD, signal, and histogram columns."""

    _validate_close(frame)
    if not (0 < fast_period < slow_period and signal_period > 0):
        raise ValueError("MACD periods must satisfy 0 < fast < slow and signal > 0.")
    result = frame.copy()
    fast = result["Close"].ewm(span=fast_period, adjust=False, min_periods=fast_period).mean()
    slow = result["Close"].ewm(span=slow_period, adjust=False, min_periods=slow_period).mean()
    macd = fast - slow
    signal = macd.ewm(span=signal_period, adjust=False, min_periods=signal_period).mean()
    result["MACD"] = macd
    result["MACD_signal"] = signal
    result["MACD_hist"] = macd - signal
    return result


def add_indicators(
    frame: pd.DataFrame,
    sma_windows: Tuple[int, ...] = (20, 50, 200),
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
) -> pd.DataFrame:
    """Add all Phase 1 indicators in one deterministic pipeline."""

    result = add_moving_averages(frame, windows=sma_windows)
    result = add_rsi(result, period=rsi_period)
    return add_macd(
        result,
        fast_period=macd_fast,
        slow_period=macd_slow,
        signal_period=macd_signal,
    )
