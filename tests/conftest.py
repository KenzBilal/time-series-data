"""
Shared pytest fixtures for the Time Series Data test suite.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make the project root importable without installing as a package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def sample_ohlcv_df():
    """Return a clean synthetic 200-row OHLCV DataFrame."""
    rng = np.random.default_rng(42)
    n = 200
    dates  = pd.date_range("2023-01-01", periods=n, freq="B")
    closes = 1000 + np.cumsum(rng.normal(0, 5, n))
    opens  = closes + rng.normal(0, 2, n)
    highs  = np.maximum(opens, closes) + rng.uniform(0, 5, n)
    lows   = np.minimum(opens, closes) - rng.uniform(0, 5, n)
    vols   = rng.integers(100_000, 1_000_000, n).astype(float)
    return pd.DataFrame({
        "Date":   dates,
        "Open":   opens,
        "High":   highs,
        "Low":    lows,
        "Close":  closes,
        "Volume": vols,
    })


@pytest.fixture
def sample_candles():
    """Return 20 raw Upstox candle arrays, newest-first (as API returns them)."""
    candles = []
    for i in range(20):
        ts = f"2026-10-{28-i:02d}T00:00:00+05:30"
        candles.append([ts, 100.0+i, 110.0+i, 90.0+i, 105.0+i, 100_000+i*1000, 0])
    return candles
