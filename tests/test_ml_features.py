import numpy as np
import pandas as pd
import pytest

from app.ml_features import (
    FEATURE_COLUMNS,
    FeatureConfig,
    FeatureEngineeringError,
    build_feature_frame,
    training_frame,
    validate_ohlcv,
)


def make_prices(rows: int = 420) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    index = pd.date_range("2022-01-03", periods=rows, freq="B")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, rows)))
    close = pd.Series(close, index=index)
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1000, 5000, rows),
        },
        index=index,
    )


def test_feature_engineering_creates_required_features_and_forward_target():
    prices = make_prices()
    feature_frame = build_feature_frame(prices, FeatureConfig(horizon=5))

    assert set(FEATURE_COLUMNS).issubset(feature_frame.columns)
    assert feature_frame["target"].tail(5).isna().all()
    labeled = training_frame(feature_frame)
    assert labeled["target"].isin([0, 1]).all()
    assert labeled.index.max() < feature_frame.index.max()


def test_features_do_not_change_when_only_future_prices_change():
    prices = make_prices()
    changed = prices.copy()
    cutoff = prices.index[250]
    changed.loc[changed.index > cutoff, ["Open", "High", "Low", "Close"]] *= 1.5
    original_features = build_feature_frame(prices)
    changed_features = build_feature_frame(changed)

    before_cutoff = original_features.index < cutoff
    pd.testing.assert_frame_equal(
        original_features.loc[before_cutoff, FEATURE_COLUMNS],
        changed_features.loc[before_cutoff, FEATURE_COLUMNS],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_validation_sorts_deduplicates_and_rejects_bad_rows():
    prices = make_prices(30).iloc[::-1].copy()
    prices = pd.concat([prices, prices.iloc[[0]]])
    prices.iloc[1, prices.columns.get_loc("Close")] = -1
    cleaned = validate_ohlcv(prices)

    assert cleaned.index.is_monotonic_increasing
    assert not cleaned.index.duplicated().any()
    assert (cleaned["Close"] > 0).all()


def test_insufficient_history_is_explicit():
    with pytest.raises(FeatureEngineeringError, match="Insufficient history"):
        training_frame(build_feature_frame(make_prices(80)))
