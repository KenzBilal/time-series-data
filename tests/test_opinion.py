"""Tests for src.opinion — technical indicators, RSI edge cases, and verdict logic."""
import numpy as np
import pandas as pd
import pytest

from src.opinion import compute_indicators, generate_opinion, opinion_to_dict


def _make_series(closes, base_vol=1_000_000):
    n = len(closes)
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    arr = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "Date": dates,
        "Open": arr - 0.5,
        "High": arr + 1.0,
        "Low": arr - 1.0,
        "Close": arr,
        "Volume": np.full(n, float(base_vol)),
    })


class TestIndicators:
    def test_flat_series_rsi_is_neutral_50(self):
        # Regression: flat prices used to produce RSI=100 (false overbought/SELL).
        df = _make_series([100.0] * 80)
        ind = compute_indicators(df)
        assert ind["RSI_14"].iloc[-1] == pytest.approx(50.0)

    def test_strictly_rising_series_rsi_is_100(self):
        df = _make_series([100.0 + i for i in range(80)])
        ind = compute_indicators(df)
        assert ind["RSI_14"].iloc[-1] == pytest.approx(100.0)


class TestGenerateOpinion:
    def test_rejects_short_series(self):
        df = _make_series([100.0 + i for i in range(30)])
        with pytest.raises(ValueError, match="50"):
            generate_opinion(df)

    def test_flat_series_gives_hold(self):
        df = _make_series([100.0] * 80)
        op = generate_opinion(df)
        assert op.verdict == "HOLD"
        assert op.indicators["rsi14"] == pytest.approx(50.0)

    def test_uptrend_with_bullish_forecast_adds_fifth_signal(self):
        closes = [100.0 + (i * 0.5) + (np.sin(i / 3.0) * 1.5) for i in range(100)]
        df = _make_series(closes)
        last = closes[-1]
        fc = {"dates": ["2025-06-01"], "predictions": [last * 1.05]}
        op = generate_opinion(df, forecast=fc)
        assert len(op.signals) == 5
        assert any(s["name"] == "forecast" and s["signal"] == 1 for s in op.signals)
        assert 1 <= op.confidence <= 99

    def test_opinion_to_dict_preserves_precision(self):
        df = _make_series([100.0 + i * 0.25 for i in range(80)])
        d = opinion_to_dict(generate_opinion(df))
        assert d["indicators"]["vol_ma20"] == 1_000_000
        assert d["verdict"] in ("BUY", "SELL", "HOLD")
