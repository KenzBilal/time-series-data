"""
Tests for src.preprocessing — LSTM data preparation pipeline.

Uses synthetic price data so no Upstox connection is required.
"""
import numpy as np
import pandas as pd
import pytest

import config
from src.preprocessing import (
    clean_ohlcv,
    validate_dataset,
    chronological_split,
    create_sequences,
    prepare_lstm_data,
    PreprocessingError,
)


def make_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Build a synthetic OHLCV DataFrame with `n` trading days."""
    rng = np.random.default_rng(seed)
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


class TestCleanOHLCV:
    def test_removes_duplicate_dates(self):
        df = make_df(50)
        # Inject a duplicate date
        dup = df.iloc[[0]].copy()
        df = pd.concat([df, dup], ignore_index=True)
        assert len(df) == 51
        cleaned, report = clean_ohlcv(df)
        assert report["dropped_dups"] == 1
        assert len(cleaned) == 50

    def test_removes_zero_close(self):
        df = make_df(50)
        df.loc[5, "Close"] = 0.0
        cleaned, report = clean_ohlcv(df)
        assert report["dropped_invalid"] >= 1
        assert (cleaned["Close"] > 0).all()

    def test_removes_negative_close(self):
        df = make_df(50)
        df.loc[10, "Close"] = -100.0
        cleaned, _ = clean_ohlcv(df)
        assert (cleaned["Close"] > 0).all()

    def test_removes_nan_close(self):
        df = make_df(50)
        df.loc[3, "Close"] = float("nan")
        cleaned, _ = clean_ohlcv(df)
        assert cleaned["Close"].isna().sum() == 0

    def test_sorts_chronologically(self):
        df = make_df(50)
        shuffled = df.sample(frac=1, random_state=99).reset_index(drop=True)
        cleaned, _ = clean_ohlcv(shuffled)
        dates = cleaned["Date"].reset_index(drop=True)
        assert (dates == dates.sort_values().reset_index(drop=True)).all()

    def test_report_counts_match(self):
        df = make_df(100)
        _, report = clean_ohlcv(df)
        assert report["input_rows"] == 100
        assert report["output_rows"] <= 100
        assert "dropped_dups" in report
        assert "dropped_invalid" in report


class TestValidateDataset:
    def test_passes_with_sufficient_rows(self):
        df = make_df(200)
        # Should not raise
        validate_dataset(df, min_records=61)

    def test_raises_on_too_few_rows(self):
        df = make_df(30)
        with pytest.raises(PreprocessingError, match="30 rows"):
            validate_dataset(df, min_records=61)


class TestChronologicalSplit:
    def test_split_sizes_correct(self):
        df = make_df(200)
        train, test = chronological_split(df, train_ratio=0.8)
        assert len(train) == 160
        assert len(test)  == 40

    def test_train_comes_before_test(self):
        df = make_df(200)
        train, test = chronological_split(df)
        assert train["Date"].max() < test["Date"].min()

    def test_no_overlap_between_splits(self):
        df = make_df(200)
        train, test = chronological_split(df)
        overlap = set(train.index) & set(range(len(train), len(train)+len(test)))
        assert len(overlap) == 0

    def test_combined_length_equals_original(self):
        df = make_df(200)
        train, test = chronological_split(df)
        assert len(train) + len(test) == len(df)


class TestCreateSequences:
    def test_output_shapes(self):
        data = np.arange(100, dtype=np.float32)
        X, y = create_sequences(data, lookback=10)
        assert X.shape == (90, 10, 1)
        assert y.shape == (90,)

    def test_sequence_content_correct(self):
        """X[i] should contain elements [i:i+lookback] and y[i] = data[i+lookback]."""
        data = np.arange(50, dtype=np.float32)
        lb   = 5
        X, y = create_sequences(data, lookback=lb)
        assert X[0, :, 0].tolist() == [0, 1, 2, 3, 4]
        assert y[0] == 5.0
        assert X[1, :, 0].tolist() == [1, 2, 3, 4, 5]
        assert y[1] == 6.0

    def test_raises_on_too_short_data(self):
        data = np.arange(5, dtype=np.float32)
        with pytest.raises(PreprocessingError):
            create_sequences(data, lookback=10)

    def test_x_is_3d(self):
        data = np.arange(80, dtype=np.float32)
        X, _ = create_sequences(data, lookback=20)
        assert X.ndim == 3


class TestPrepareLstmData:
    def test_returns_required_keys(self):
        df    = make_df(300)
        data  = prepare_lstm_data(df, lookback=60, train_ratio=0.8)
        required = {"X_train","y_train","X_test","y_test",
                    "scaler","train_df","test_df","n_train","n_test"}
        assert required.issubset(set(data.keys()))

    def test_x_shapes_are_3d(self):
        df   = make_df(300)
        data = prepare_lstm_data(df, lookback=60, train_ratio=0.8)
        assert data["X_train"].ndim == 3
        assert data["X_train"].shape[2] == 1

    def test_scaler_range_within_zero_one(self):
        df   = make_df(300)
        data = prepare_lstm_data(df, lookback=60, train_ratio=0.8)
        # Training data — all scaled values should be in [0,1]
        from sklearn.preprocessing import MinMaxScaler
        scaler = data["scaler"]
        train_close = data["train_df"]["Close"].values.reshape(-1,1)
        scaled = scaler.transform(train_close).flatten()
        assert scaled.min() >= 0.0
        assert scaled.max() <= 1.0 + 1e-6

    def test_raises_on_insufficient_data(self):
        df = make_df(30)
        with pytest.raises(PreprocessingError):
            prepare_lstm_data(df, lookback=60)
