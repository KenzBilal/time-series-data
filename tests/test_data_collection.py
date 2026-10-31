"""Tests for src.data_collection - Yahoo Finance download pipeline.

Unit tests are OFFLINE: yf.download is monkeypatched with realistic
yfinance-shaped frames so results are deterministic. One integration test
hits the real API and skips itself if the network is unavailable.

Run: pytest tests/test_data_collection.py -q
"""
from datetime import datetime

import pandas as pd
import pytest

import config
from src import data_collection as dc


def _fake_yf_frame(ticker="RELIANCE.NS", rows=40):
    """Build a DataFrame shaped exactly like yfinance output:
    Date-named index + (Price, Ticker) MultiIndex columns."""
    dates = pd.date_range(end=datetime.today().date(), periods=rows, freq="B")
    cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    data = {}
    for i, col in enumerate(cols[:5]):
        data[col] = [100.0 + i + j * 0.5 for j in range(rows)]
    data["Volume"] = [1_000_000 + j for j in range(rows)]
    frame = pd.DataFrame(data, index=dates)
    frame.index.name = "Date"
    frame.columns = pd.MultiIndex.from_product(
        [cols, [ticker]], names=["Price", "Ticker"]
    )
    return frame


class TestFetchStockData:
    def test_flattens_yfinance_columns(self, monkeypatch):
        """MultiIndex (Price, Ticker) columns must become flat OHLCV columns."""
        monkeypatch.setattr(dc.yf, "download", lambda *a, **k: _fake_yf_frame())
        df = dc.fetch_stock_data("RELIANCE.NS")
        assert list(df.columns) == [
            "Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"
        ]

    def test_returns_chronological_rows(self, monkeypatch):
        monkeypatch.setattr(dc.yf, "download", lambda *a, **k: _fake_yf_frame())
        df = dc.fetch_stock_data("RELIANCE.NS")
        assert df["Date"].is_monotonic_increasing

    def test_raises_on_empty_response(self, monkeypatch):
        """An empty API response must raise DataCollectionError, not pass on."""
        monkeypatch.setattr(dc.yf, "download", lambda *a, **k: pd.DataFrame())
        with pytest.raises(dc.DataCollectionError):
            dc.fetch_stock_data("RELIANCE.NS")

    def test_wraps_network_exception(self, monkeypatch):
        """Network/API exceptions must surface as DataCollectionError."""
        def boom(*a, **k):
            raise ConnectionError("yahoo unreachable")
        monkeypatch.setattr(dc.yf, "download", boom)
        with pytest.raises(dc.DataCollectionError, match="unreachable"):
            dc.fetch_stock_data("RELIANCE.NS")

    def test_rejects_unknown_ticker(self):
        from src.utils import InvalidTickerError
        with pytest.raises(InvalidTickerError):
            dc.fetch_stock_data("HACKED.NS")


class TestSaveLoadRaw:
    def test_save_raw_writes_csv(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path)
        raw = _fake_yf_frame().reset_index()
        raw.columns = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
        path = dc.save_raw(raw, "RELIANCE.NS")
        assert path.exists()
        assert path.name == "RELIANCE.NS.csv"
        assert len(pd.read_csv(path)) == len(raw)

    def test_load_raw_missing_file_raises(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path)
        with pytest.raises(FileNotFoundError):
            dc.load_raw("RELIANCE.NS")


class TestCollectAll:
    def test_partial_failure_does_not_crash(self, monkeypatch, tmp_path):
        """One dead ticker must not stop the others from being collected."""
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path)

        def fake_download(ticker, *a, **k):
            if ticker == "TCS.NS":
                raise ConnectionError("rate limited")
            return _fake_yf_frame(ticker=ticker)

        monkeypatch.setattr(dc.yf, "download", fake_download)
        summary = dc.collect_all(["RELIANCE.NS", "TCS.NS", "INFY.NS"])
        assert summary["RELIANCE.NS"]["status"] == "ok"
        assert summary["INFY.NS"]["status"] == "ok"
        assert summary["TCS.NS"]["status"] == "failed"
        assert "rate limited" in summary["TCS.NS"]["message"]

    def test_reports_record_counts(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path)
        monkeypatch.setattr(dc.yf, "download",
                            lambda t, *a, **k: _fake_yf_frame(ticker=t))
        summary = dc.collect_all(["RELIANCE.NS"])
        assert summary["RELIANCE.NS"]["rows"] == 40


@pytest.mark.integration
class TestLiveYahoo:
    def test_live_download_reliance(self):
        """REAL network test: 1 month of RELIANCE.NS daily data must arrive."""
        try:
            df = dc.fetch_stock_data("RELIANCE.NS", period="1mo")
        except dc.DataCollectionError as exc:
            pytest.skip(f"Yahoo Finance unreachable from this network: {exc}")
        assert len(df) > 5
        assert df["Close"].notna().all()
