"""Tests for src.utils and project configuration.

Run: pytest tests/test_utils.py -q
"""
import json
import os

import pytest

import config
from src import utils


class TestEnsureDirs:
    @pytest.fixture(autouse=True)
    def _redirect_paths(self, tmp_path, monkeypatch):
        """Point every output constant at a temp folder for isolation."""
        monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path / "data" / "raw")
        monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "data" / "processed")
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "reports" / "figures")
        monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "reports" / "results")
        self.tmp = tmp_path

    def test_creates_all_project_directories(self):
        """ensure_dirs() must create every data/report directory on first run."""
        utils.ensure_dirs()
        for sub in ["data/raw", "data/processed", "models",
                    "reports/figures", "reports/results"]:
            assert (self.tmp / sub).is_dir(), f"missing {sub}"

    def test_is_idempotent(self):
        """Calling twice must not raise (safe to call at app start)."""
        utils.ensure_dirs()
        utils.ensure_dirs()  # second call must not fail


class TestValidateTicker:
    def test_accepts_known_ticker(self):
        assert utils.validate_ticker("RELIANCE.NS") == "RELIANCE.NS"

    def test_accepts_known_ticker_case_insensitive(self):
        assert utils.validate_ticker("reliance.ns") == "RELIANCE.NS"

    def test_rejects_unknown_ticker(self):
        with pytest.raises(utils.InvalidTickerError):
            utils.validate_ticker("NOTASTOCK.NS")

    def test_rejects_empty_ticker(self):
        with pytest.raises(utils.InvalidTickerError):
            utils.validate_ticker("")


class TestJsonHelpers:
    def test_save_and_load_json_roundtrip(self, tmp_path):
        path = tmp_path / "out" / "result.json"
        payload = {"mae": 12.5, "ticker": "TCS.NS"}
        utils.save_json(payload, path)
        assert path.exists()
        loaded = utils.load_json(path)
        assert loaded == payload

    def test_load_json_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            utils.load_json(tmp_path / "nope.json")


class TestConfig:
    def test_five_nse_stocks_defined(self):
        assert len(config.STOCKS) == 5
        assert "RELIANCE.NS" in config.STOCKS
        assert "TCS.NS" in config.STOCKS

    def test_default_period_is_five_years(self):
        assert config.DEFAULT_PERIOD == "5y"

    def test_horizons_include_7_30_60(self):
        for h in (7, 30, 60):
            assert h in config.FORECAST_HORIZONS
