"""Leakage-aware feature engineering for the Phase 3 prediction engine."""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from app.indicators import add_indicators


PRICE_FEATURES = [
    "daily_return", "return_5d", "return_10d", "return_20d",
    "momentum_5d", "momentum_20d",
]
TECHNICAL_FEATURES = [
    "RSI_14", "MACD", "MACD_signal", "MACD_hist", "SMA_20", "SMA_50",
    "SMA_200", "distance_sma_20", "distance_sma_50", "distance_sma_200",
    "bollinger_band_width",
]
VOLATILITY_FEATURES = ["volatility_5d", "volatility_10d", "volatility_20d"]
VOLUME_FEATURES = ["volume_pct_change", "relative_volume", "volume_sma_20"]
FEATURE_COLUMNS = PRICE_FEATURES + TECHNICAL_FEATURES + VOLATILITY_FEATURES + VOLUME_FEATURES


@dataclass(frozen=True)
class FeatureConfig:
    """Versioned feature and target configuration."""

    horizon: int = 5
    bollinger_window: int = 20
    target_definition: str = "1 if forward close-to-close return over horizon is positive, else 0"
    version: str = "phase3-v1"


class FeatureEngineeringError(ValueError):
    """Raised when a stock history cannot produce a valid ML dataset."""


def validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean OHLCV data without inventing missing market observations."""

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise FeatureEngineeringError(f"Missing required OHLCV columns: {', '.join(missing)}")
    if frame.empty:
        raise FeatureEngineeringError("No historical rows are available for feature engineering.")

    result = frame.loc[:, required].copy()
    result.index = pd.to_datetime(result.index)
    if getattr(result.index, "tz", None) is not None:
        result.index = result.index.tz_localize(None)
    result = result[~result.index.duplicated(keep="last")].sort_index()
    for column in required:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=required)
    valid_prices = (result[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
    valid_ranges = (
        (result["High"] >= result[["Open", "Close"]].max(axis=1))
        & (result["Low"] <= result[["Open", "Close"]].min(axis=1))
    )
    result = result.loc[valid_prices & valid_ranges & (result["Volume"] >= 0)]
    if result.empty:
        raise FeatureEngineeringError("No valid OHLCV rows remain after validation.")
    result.index.name = "Date"
    return result


def build_feature_frame(frame: pd.DataFrame, config: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
    """Build features using only current and historical rows."""

    if config.horizon <= 0:
        raise FeatureEngineeringError("Prediction horizon must be positive.")
    clean = validate_ohlcv(frame)
    enriched = add_indicators(clean)
    close = enriched["Close"]
    returns = close.pct_change()

    enriched["daily_return"] = returns
    enriched["return_5d"] = close.pct_change(5)
    enriched["return_10d"] = close.pct_change(10)
    enriched["return_20d"] = close.pct_change(20)
    enriched["momentum_5d"] = enriched["return_5d"]
    enriched["momentum_20d"] = enriched["return_20d"]
    for window in (5, 10, 20):
        enriched[f"volatility_{window}d"] = returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(252)

    rolling_mean = close.rolling(config.bollinger_window, min_periods=config.bollinger_window).mean()
    rolling_std = close.rolling(config.bollinger_window, min_periods=config.bollinger_window).std(ddof=1)
    enriched["bollinger_band_width"] = (4 * rolling_std) / rolling_mean.replace(0, np.nan)
    for window in (20, 50, 200):
        enriched[f"distance_sma_{window}"] = close / enriched[f"SMA_{window}"] - 1

    volume = enriched["Volume"]
    enriched["volume_pct_change"] = volume.pct_change()
    enriched["volume_sma_20"] = volume.rolling(20, min_periods=20).mean()
    enriched["relative_volume"] = volume / enriched["volume_sma_20"].replace(0, np.nan)

    future_return = close.shift(-config.horizon) / close - 1
    enriched["forward_return"] = future_return
    enriched["target"] = np.where(future_return.notna(), (future_return > 0).astype(int), np.nan)
    enriched["target"] = enriched["target"].astype("float")
    return enriched.replace([np.inf, -np.inf], np.nan)


def training_frame(feature_frame: pd.DataFrame) -> pd.DataFrame:
    """Return rows with complete current features and an observable target."""

    missing = [column for column in FEATURE_COLUMNS + ["target"] if column not in feature_frame.columns]
    if missing:
        raise FeatureEngineeringError(f"Feature frame is missing columns: {', '.join(missing)}")
    result = feature_frame.dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
    if result.empty:
        raise FeatureEngineeringError("Insufficient history after rolling-feature and target alignment.")
    result["target"] = result["target"].astype(int)
    return result


def latest_feature_row(feature_frame: pd.DataFrame) -> Tuple[pd.Timestamp, pd.DataFrame]:
    """Return the latest eligible feature row for a forward prediction."""

    eligible = feature_frame.dropna(subset=FEATURE_COLUMNS)
    if eligible.empty:
        raise FeatureEngineeringError("No eligible latest row is available for prediction.")
    latest = eligible.iloc[[-1]]
    return pd.Timestamp(latest.index[-1]), latest


def feature_groups() -> List[Tuple[str, List[str]]]:
    return [
        ("Price", PRICE_FEATURES),
        ("Technical", TECHNICAL_FEATURES),
        ("Volatility", VOLATILITY_FEATURES),
        ("Volume", VOLUME_FEATURES),
    ]
