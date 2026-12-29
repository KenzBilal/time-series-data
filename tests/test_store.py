"""Tests for src.store — SQLite persistence round-trips and column safety."""
import pytest

import config
from src import store


@pytest.fixture(autouse=True)
def _temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ANALYSES_DB", tmp_path / "analyses.db")
    monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    store.init_db()


def _sample_record(symbol="RELIANCE", verdict="BUY"):
    return {
        "symbol": symbol,
        "instrument_key": "NSE_EQ|INE002A01018",
        "name": "Reliance Industries",
        "verdict": verdict,
        "confidence": 70,
        "score": 0.70,
        "summary": "Bullish setup",
        "rationale": ["Line 1"],
        "indicators": {"close": 1300.5},
        "signals": [{"name": "trend", "value": 10.0, "signal": 1, "note": "up"}],
        "metrics": None,
        "forecast": None,
    }


def test_save_list_get_delete_roundtrip():
    row_id = store.save_analysis(_sample_record())
    assert store.count_analyses() == 1

    fetched = store.get_analysis(row_id)
    assert fetched is not None
    assert fetched["symbol"] == "RELIANCE"
    assert fetched["indicators"]["close"] == 1300.5
    assert fetched["rationale"] == ["Line 1"]

    items = store.list_analyses(limit=10)
    assert len(items) == 1 and items[0]["id"] == row_id

    assert store.delete_analysis(row_id) is True
    assert store.delete_analysis(row_id) is False
    assert store.count_analyses() == 0


def test_unknown_keys_are_ignored_safely():
    rec = _sample_record()
    rec["unexpected_col; DROP TABLE analyses;--"] = "boom"
    row_id = store.save_analysis(rec)
    assert store.get_analysis(row_id)["symbol"] == "RELIANCE"
