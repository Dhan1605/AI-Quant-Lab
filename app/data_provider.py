"""Historical market-data access through Yahoo Finance.

This module deliberately has one provider boundary. A future institutional data
source can replace this implementation without changing indicators or the UI.
"""

from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import streamlit as st
import yfinance as yf

from app.config import DATA_CACHE_TTL_SECONDS


REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


class DataProviderError(RuntimeError):
    """A user-facing error from the historical data provider."""


def _flatten_yfinance_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance's single- and multi-ticker column formats."""

    result = frame.copy()
    if not isinstance(result.columns, pd.MultiIndex):
        result.columns = [str(column).title() for column in result.columns]
        return result

    standard_names = set(REQUIRED_COLUMNS)
    flattened = []
    for column in result.columns:
        parts = [str(part) for part in column]
        matching_part = next(
            (part.title() for part in parts if part.title() in standard_names),
            parts[0].title(),
        )
        flattened.append(matching_part)
    result.columns = flattened
    return result


def _normalize_history(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return a clean OHLCV frame or raise a provider error."""

    if frame is None or frame.empty:
        raise DataProviderError(
            f"No historical data was returned for {ticker}. Check the symbol or try again later."
        )

    result = _flatten_yfinance_columns(frame)
    missing = [column for column in REQUIRED_COLUMNS if column not in result.columns]
    if missing:
        raise DataProviderError(
            f"Yahoo Finance returned an unexpected schema for {ticker}; missing {', '.join(missing)}."
        )

    result = result.loc[:, list(REQUIRED_COLUMNS)].copy()
    result.index = pd.to_datetime(result.index)
    if getattr(result.index, "tz", None) is not None:
        result.index = result.index.tz_localize(None)
    result.index.name = "Date"
    for column in REQUIRED_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    result = result[~result.index.duplicated(keep="last")]

    if result.empty:
        raise DataProviderError(f"Historical data for {ticker} contained no usable price rows.")
    return result


@st.cache_data(ttl=DATA_CACHE_TTL_SECONDS, show_spinner=False)
def _download_history(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Download and cache historical OHLCV data.

    `yfinance` is used only for historical research. It is not a live execution
    feed and this function never places an order.
    """

    try:
        raw = yf.download(
            tickers=ticker,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=False,
        )
    except Exception as exc:  # provider/network errors need a safe UI message
        raise DataProviderError(
            f"Could not retrieve {ticker} from Yahoo Finance: {exc}"
        ) from exc
    return _normalize_history(raw, ticker)


def get_history(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Get cached history and attach transparent provenance metadata."""

    if not ticker or not ticker.strip():
        raise DataProviderError("A ticker is required to retrieve historical data.")

    clean_ticker = ticker.strip().upper()
    frame = _download_history(clean_ticker, period=period, interval=interval).copy()
    frame.attrs["ticker"] = clean_ticker
    frame.attrs["provider"] = "Yahoo Finance via yfinance"
    frame.attrs["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    frame.attrs["last_data_timestamp"] = pd.Timestamp(frame.index[-1]).isoformat()
    frame.attrs["adjusted_prices"] = False
    return frame


def clear_history_cache() -> None:
    """Clear the Streamlit data cache after a user-requested refresh."""

    _download_history.clear()


@st.cache_data(ttl=DATA_CACHE_TTL_SECONDS, show_spinner=False)
def get_fundamentals(ticker: str) -> dict:
    """Retrieve a small, optional set of company facts from Yahoo Finance.

    Fundamentals are kept separate from OHLCV retrieval because they have a
    different schema and may be unavailable for a particular symbol. Missing
    values are returned as unavailable; no values are inferred or fabricated.
    """

    clean_ticker = ticker.strip().upper() if ticker else ""
    if not clean_ticker:
        return {"available": False, "data": {}, "error": "A ticker is required."}

    fields = (
        "longName",
        "sector",
        "industry",
        "marketCap",
        "trailingPE",
        "forwardPE",
        "priceToBook",
        "dividendYield",
        "returnOnEquity",
        "totalRevenue",
        "revenueGrowth",
        "profitMargins",
        "debtToEquity",
        "freeCashflow",
        "earningsGrowth",
    )
    try:
        info = yf.Ticker(clean_ticker).get_info()
        data = {field: info.get(field) for field in fields if info.get(field) is not None}
        return {
            "available": bool(data),
            "data": data,
            "provider": "Yahoo Finance via yfinance",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "error": None if data else "Yahoo Finance returned no company fundamentals.",
        }
    except Exception as exc:
        return {
            "available": False,
            "data": {},
            "provider": "Yahoo Finance via yfinance",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "error": f"Company fundamentals unavailable: {exc}",
        }


def format_timestamp(value: Optional[object]) -> str:
    """Format a timestamp consistently for the dashboard."""

    if value is None or value == "":
        return "Unavailable"
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        if timestamp.hour == 0 and timestamp.minute == 0 and timestamp.second == 0:
            return timestamp.strftime("%d %b %Y")
        timestamp = timestamp.tz_localize("UTC")
    return timestamp.tz_convert("Asia/Kolkata").strftime("%d %b %Y, %H:%M IST")
