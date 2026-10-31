"""Tests for src.preprocessing - cleaning + Prophet dataset preparation.

All tests are offline, built on small hand-made DataFrames that imitate the
raw CSV schema produced by data_collection.

Run: pytest tests/test_preprocessing.py -q
"""
import pandas as pd
import pytest

import config
from src import preprocessing as pp


def make_raw(rows=None):
    """A tiny but valid raw OHLCV frame (the schema data_collection saves)."""
    if rows is None:
        rows = [
            ("2026-01-05", 100, 105, 99, 104, 104, 1_000_000),
            ("2026-01-06", 104, 106, 102, 105, 105, 1_100_000),
            ("2026-01-07", 105, 108, 104, 107, 107, 1_200_000),
        ]
    df = pd.DataFrame(
        rows, columns=["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    )
    df["Date"] = pd.to_datetime(df["Date"])
    return df


class TestCleanOhlcv:
    def test_removes_duplicate_rows(self):
        raw = pd.concat([make_raw(), make_raw().iloc[[1]]], ignore_index=True)
        clean, report = pp.clean_ohlcv(raw)
        assert len(clean) == 3
        assert report["duplicates_removed"] == 1

    def test_drops_rows_with_missing_close(self):
        raw = make_raw()
        raw.loc[1, "Close"] = None
        clean, report = pp.clean_ohlcv(raw)
        assert clean["Close"].notna().all()
        assert len(clean) == 2
        assert report["missing_close_dropped"] == 1

    def test_sorts_chronologically(self):
        raw = make_raw().iloc[::-1].reset_index(drop=True)  # newest first
        clean, _ = pp.clean_ohlcv(raw)
        assert clean["Date"].is_monotonic_increasing

    def test_removes_non_positive_close(self):
        raw = make_raw()
        raw.loc[2, "Close"] = -5      # nonsense price
        raw.loc[0, "Close"] = 0       # zero price
        clean, report = pp.clean_ohlcv(raw)
        assert (clean["Close"] > 0).all()
        assert report["invalid_price_dropped"] == 2

    def test_converts_date_strings_to_datetime(self):
        raw = make_raw().assign(Date=lambda d: d["Date"].astype(str))
        clean, _ = pp.clean_ohlcv(raw)
        assert pd.api.types.is_datetime64_any_dtype(clean["Date"])

    def test_report_includes_original_and_clean_counts(self):
        clean, report = pp.clean_ohlcv(make_raw())
        assert report["rows_in"] == 3
        assert report["rows_out"] == 3


class TestValidateDataset:
    def test_rejects_too_short_series(self):
        with pytest.raises(pp.PreprocessingError, match="too short"):
            pp.validate_dataset(make_raw(), min_records=10)

    def test_accepts_sufficient_series(self):
        df = make_raw(
            [(f"2026-02-{i + 1:02d}", 100, 101, 99, 100, 100, 1000) for i in range(20)]
        )
        pp.validate_dataset(df, min_records=10)  # must not raise


class TestToProphet:
    def test_columns_are_exactly_ds_and_y(self):
        out = pp.to_prophet(make_raw())
        assert list(out.columns) == ["ds", "y"]

    def test_y_equals_close_price(self):
        raw = make_raw()
        out = pp.to_prophet(raw)
        assert out["y"].tolist() == raw["Close"].tolist()

    def test_ds_is_datetime(self):
        out = pp.to_prophet(make_raw())
        assert pd.api.types.is_datetime64_any_dtype(out["ds"])


class TestSaveLoadProcessed:
    def test_processed_and_prophet_roundtrip(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path)
        raw = make_raw()
        clean, _ = pp.clean_ohlcv(raw)
        p_path = pp.save_processed(clean, "RELIANCE.NS")
        f_path = pp.save_prophet(pp.to_prophet(clean), "RELIANCE.NS")
        assert p_path.exists() and f_path.exists()
        reloaded = pp.load_prophet("RELIANCE.NS")
        assert list(reloaded.columns) == ["ds", "y"]
        assert len(reloaded) == len(clean)

    def test_load_prophet_missing_raises(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path)
        with pytest.raises(FileNotFoundError):
            pp.load_prophet("TCS.NS")


class TestPreprocessStock:
    def test_end_to_end_uses_raw_csv(self, monkeypatch, tmp_path):
        """preprocess_stock() must read the raw CSV, clean it, write both
        processed CSVs, and return a report - full Objective 2 pipeline."""
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path / "raw")
        monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "proc")
        (tmp_path / "raw").mkdir()
        dates = pd.date_range("2026-01-01", periods=40, freq="B")
        raw = pd.DataFrame({
            "Date": dates,
            "Open": range(100, 140),
            "High": range(101, 141),
            "Low": range(99, 139),
            "Close": range(100, 140),
            "Adj Close": range(100, 140),
            "Volume": [1000] * 40,
        })
        raw.loc[5, "Close"] = None  # inject a defect to prove cleaning happens
        raw.to_csv(tmp_path / "raw" / "INFY.NS.csv", index=False)

        result = pp.preprocess_stock("INFY.NS")
        assert result["rows_out"] == 39
        assert (tmp_path / "proc" / "INFY.NS.csv").exists()
        assert (tmp_path / "proc" / "INFY.NS_prophet.csv").exists()

    def test_missing_raw_raises_clear_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path)
        with pytest.raises(FileNotFoundError, match="No raw data"):
            pp.preprocess_stock("INFY.NS")
