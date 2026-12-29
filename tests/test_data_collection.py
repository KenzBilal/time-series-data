"""
Tests for src.data_collection — candle parsing and CSV persistence.
All Upstox API calls are mocked.
"""
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path

import config
from src.data_collection import (
    candles_to_dataframe,
    fetch_stock_data,
    save_raw,
    load_raw,
    DataCollectionError,
    RAW_COLUMNS,
)


def _make_candles(n: int = 10) -> list:
    """Build synthetic candle arrays in newest-first Upstox format."""
    import numpy as np
    candles = []
    for i in range(n):
        ts = f"2026-10-{28-i:02d}T00:00:00+05:30"
        candles.append([ts, 100.0+i, 110.0+i, 90.0+i, 105.0+i, 100_000+i*1000, 0])
    return candles  # newest first


class TestCandlesToDataframe:
    def test_columns_match_raw_columns(self):
        candles = list(reversed(_make_candles(5)))  # oldest first
        df = candles_to_dataframe(candles)
        assert list(df.columns) == RAW_COLUMNS

    def test_sorted_oldest_first(self):
        candles = list(reversed(_make_candles(5)))
        df = candles_to_dataframe(candles)
        assert df["Date"].is_monotonic_increasing

    def test_no_duplicate_dates(self):
        candles = list(reversed(_make_candles(5)))
        # Duplicate first candle
        candles_dup = candles + [candles[0]]
        df = candles_to_dataframe(candles_dup)
        assert df["Date"].nunique() == len(df)

    def test_close_is_float(self):
        candles = list(reversed(_make_candles(3)))
        df = candles_to_dataframe(candles)
        assert df["Close"].dtype == float

    def test_preserves_ist_trading_date(self):
        # Upstox sends 00:00+05:30; converting via UTC would shift back 1 day.
        candles = [["2022-01-03T00:00:00+05:30", 100, 105, 99, 104, 1000, 0]]
        df = candles_to_dataframe(candles)
        assert df["Date"].iloc[0].strftime("%Y-%m-%d") == "2022-01-03"

    def test_raises_on_empty_input(self):
        with pytest.raises(DataCollectionError):
            candles_to_dataframe([])


class TestFetchStockData:
    def _mock_client(self, candles):
        mock = MagicMock()
        mock.fetch_candles_chunked.return_value = list(reversed(candles))
        return mock

    def test_raises_on_invalid_ticker(self):
        with pytest.raises(Exception, match="[Uu]nknown symbol|[Ii]nvalid"):
            fetch_stock_data("INVALID_TICKER_XYZ")

    def test_returns_dataframe_on_success(self):
        candles = _make_candles(20)
        with patch("src.data_collection.UpstoxClient") as MockClient:
            instance = MockClient.return_value
            instance.fetch_candles_chunked.return_value = list(reversed(candles))
            df = fetch_stock_data("RELIANCE")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 20

    def test_raises_collection_error_on_empty_response(self):
        with patch("src.data_collection.UpstoxClient") as MockClient:
            instance = MockClient.return_value
            instance.fetch_candles_chunked.return_value = []
            with pytest.raises(DataCollectionError, match="zero candles"):
                fetch_stock_data("RELIANCE")


class TestSaveLoadRaw:
    def test_save_and_load_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path)
        candles = list(reversed(_make_candles(10)))
        df = candles_to_dataframe(candles)
        save_raw(df, "RELIANCE")
        loaded = load_raw("RELIANCE")
        assert len(loaded) == len(df)
        assert list(loaded.columns) == RAW_COLUMNS

    def test_load_raises_if_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path)
        with pytest.raises(FileNotFoundError):
            load_raw("RELIANCE")
