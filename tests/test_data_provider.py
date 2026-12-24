import pandas as pd
import pytest

from app.data_provider import DataProviderError, _normalize_history


def test_normalize_history_orders_rows_and_removes_invalid_prices():
    index = pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"])
    frame = pd.DataFrame(
        {
            "Open": [103, 101, 102],
            "High": [104, 102, 103],
            "Low": [102, 100, 101],
            "Close": [103, 101, None],
            "Volume": [100, 100, 100],
        },
        index=index,
    )

    normalized = _normalize_history(frame, "TEST.NS")

    assert normalized.index.is_monotonic_increasing
    assert list(normalized.index.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-03"]
    assert list(normalized.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_normalize_history_rejects_missing_schema():
    frame = pd.DataFrame({"Close": [100]}, index=pd.to_datetime(["2024-01-01"]))
    with pytest.raises(DataProviderError, match="missing"):
        _normalize_history(frame, "TEST.NS")
