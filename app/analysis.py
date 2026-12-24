"""Research summaries derived from historical data and technical indicators."""

from typing import Iterable, List

import numpy as np
import pandas as pd

from app.config import TRADING_DAYS_PER_YEAR


def _last_value(frame: pd.DataFrame, column: str):
    series = frame[column].dropna() if column in frame.columns else pd.Series(dtype=float)
    return float(series.iloc[-1]) if not series.empty else np.nan


def _trend_label(close: float, sma20: float, sma50: float, sma200: float) -> str:
    if np.isnan(close) or np.isnan(sma20):
        return "Insufficient history"
    if not np.isnan(sma200) and close > sma20 > sma50 > sma200:
        return "Strong upward alignment"
    if close > sma20 and (np.isnan(sma50) or sma20 >= sma50):
        return "Upward bias"
    if not np.isnan(sma50) and close < sma20 < sma50:
        return "Downward bias"
    return "Mixed / range-bound"


def compute_stock_summary(frame: pd.DataFrame, ticker: str, name: str) -> dict:
    """Compute a compact, non-predictive summary from a price frame."""

    if frame.empty or "Close" not in frame.columns:
        raise ValueError("A non-empty price frame with a Close column is required.")

    close = frame["Close"].dropna()
    if close.empty:
        raise ValueError("No valid closing prices are available for the summary.")

    returns = close.pct_change().dropna()
    latest_close = float(close.iloc[-1])
    previous_close = float(close.iloc[-2]) if len(close) > 1 else np.nan
    daily_return = (latest_close / previous_close - 1) * 100 if previous_close else np.nan
    period_return = (latest_close / float(close.iloc[0]) - 1) * 100
    volatility = returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100 if len(returns) > 1 else np.nan
    trailing = close.tail(min(TRADING_DAYS_PER_YEAR, len(close)))
    five_day_return = (latest_close / float(close.iloc[-6]) - 1) * 100 if len(close) > 5 else np.nan
    twenty_day_return = (latest_close / float(close.iloc[-21]) - 1) * 100 if len(close) > 20 else np.nan
    sma20 = close.rolling(20, min_periods=20).mean().iloc[-1]
    sma50 = close.rolling(50, min_periods=50).mean().iloc[-1]
    sma200 = close.rolling(200, min_periods=200).mean().iloc[-1]
    volume = frame["Volume"].dropna() if "Volume" in frame.columns else pd.Series(dtype=float)
    latest_volume = float(volume.iloc[-1]) if not volume.empty else np.nan
    average_volume_20 = float(volume.tail(20).mean()) if not volume.empty else np.nan
    volume_ratio = latest_volume / average_volume_20 if average_volume_20 else np.nan
    rsi = _last_value(frame, "RSI_14")
    macd = _last_value(frame, "MACD")
    macd_signal = _last_value(frame, "MACD_signal")

    if np.isnan(rsi):
        momentum = "Insufficient history"
    elif rsi >= 70:
        momentum = "High relative momentum"
    elif rsi <= 30:
        momentum = "Low relative momentum"
    else:
        momentum = "Neutral momentum"

    return {
        "Ticker": ticker,
        "Name": name,
        "Last close": latest_close,
        "Daily return %": daily_return,
        "Period return %": period_return,
        "5-day return %": five_day_return,
        "20-day return %": twenty_day_return,
        "Annualized volatility %": volatility,
        "52-week high": float(trailing.max()),
        "52-week low": float(trailing.min()),
        "SMA 20": float(sma20) if not np.isnan(sma20) else np.nan,
        "SMA 50": float(sma50) if not np.isnan(sma50) else np.nan,
        "SMA 200": float(sma200) if not np.isnan(sma200) else np.nan,
        "Close vs SMA 20 %": (latest_close / float(sma20) - 1) * 100 if not np.isnan(sma20) else np.nan,
        "Close vs SMA 50 %": (latest_close / float(sma50) - 1) * 100 if not np.isnan(sma50) else np.nan,
        "Close vs SMA 200 %": (latest_close / float(sma200) - 1) * 100 if not np.isnan(sma200) else np.nan,
        "RSI 14": rsi,
        "MACD": macd,
        "MACD signal": macd_signal,
        "Latest volume": latest_volume,
        "Average volume 20": average_volume_20,
        "Volume ratio vs 20-day average": volume_ratio,
        "Trend": _trend_label(latest_close, sma20, sma50, sma200),
        "Momentum": momentum,
        "Observations": int(len(frame)),
        "Last data timestamp": frame.attrs.get("last_data_timestamp"),
        "Retrieved at UTC": frame.attrs.get("retrieved_at_utc"),
    }


def normalize_for_comparison(frames: Iterable[tuple]) -> pd.DataFrame:
    """Normalize each `(label, frame)` close series to 100 at its first value."""

    normalized = []
    for label, frame in frames:
        if "Close" not in frame.columns:
            continue
        close = frame["Close"].dropna()
        if close.empty or close.iloc[0] == 0:
            continue
        normalized.append((label, close / close.iloc[0] * 100))
    if not normalized:
        return pd.DataFrame()
    return pd.concat({label: series for label, series in normalized}, axis=1).sort_index()


def research_notes(summary: dict) -> List[str]:
    """Turn computed fields into plain-language, non-advisory research notes."""

    notes = [
        f"Trend state: {summary['Trend']}. This is a backward-looking moving-average comparison, not a forecast.",
        f"Momentum state: {summary['Momentum']} based on RSI(14). RSI is a diagnostic indicator, not a buy or sell signal.",
        f"Annualized historical volatility: {summary['Annualized volatility %']:.2f}% based on observed daily returns.",
    ]
    if not np.isnan(summary["MACD"]) and not np.isnan(summary["MACD signal"]):
        direction = "above" if summary["MACD"] >= summary["MACD signal"] else "below"
        notes.append(f"MACD is {direction} its signal line in the latest available observation.")
    return notes
