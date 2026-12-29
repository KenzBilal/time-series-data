"""
Module 2 — DATA PREPROCESSING for Keras LSTM
=============================================
Objective 2: Clean, organise, and transform raw OHLCV data into sequences
suitable for training a Long Short-Term Memory neural network.

--- Pipeline Overview ---

Raw OHLCV DataFrame
        ↓
1. clean_ohlcv()
   • Remove duplicate dates
   • Drop rows where Close is NaN or ≤ 0
   • Sort chronologically (oldest first)
        ↓
2. chronological_split()
   • 80% train / 20% test split by row index (NEVER random)
   • Train = older data; Test = more recent unseen data
        ↓
3. MinMaxScaler.fit(train_close)
   • Scaler fitted ONLY on training prices (no peeking at test data)
   • Scales Close prices to [0, 1]
        ↓
4. create_sequences(scaled_data, lookback=60)
   • For each position i: X[i] = scaled[i : i+60], y[i] = scaled[i+60]
   • X shape: (N, 60, 1)   — N samples × 60 time steps × 1 feature
   • y shape: (N,)
        ↓
5. save_processed() / save_scaler()
   • Processed CSV  → data/processed/{ticker}.csv
   • Scaler pickle  → models/{ticker}_scaler.pkl

--- Why MinMaxScaler instead of StandardScaler? ---
MinMaxScaler maps values to [0, 1], which aligns with the output range of
the LSTM's sigmoid activation and prevents large-magnitude gradients.
StandardScaler (mean=0, std=1) can produce values outside [-1, 1], which
may slow convergence.

--- Why Chronological Split? ---
Stock prices are a time series. Using random split would allow training on
data from 2026 to predict data from 2023 — an impossible real-world task
that produces unrealistically good metrics (temporal leakage).

--- Why Sliding Windows of 60 Days? ---
60 trading sessions ≈ 3 calendar months. This gives the LSTM enough
historical context to capture short-term trends, momentum, and volatility
patterns without being so long that it slows training excessively.

--- Viva Questions ---
Q: What is data leakage and how does this module prevent it?
A: Data leakage occurs when information from the future influences model
   training, producing overly optimistic metrics. This module prevents it by:
   (1) Fitting the MinMaxScaler ONLY on training data.
   (2) Using chronological (not random) train-test split.

Q: What shape does the LSTM expect as input?
A: (batch_size, timesteps, features) = (batch_size, 60, 1)
   Keras 3D input: batch × time steps × features.
"""
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config
from src import instruments
from src.utils import ensure_dirs, validate_ticker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class PreprocessingError(ValueError):
    """Raised when data cannot be cleaned into a usable training set."""


# ---------------------------------------------------------------------------
# Step 1 — Clean raw OHLCV
# ---------------------------------------------------------------------------

def clean_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean a raw OHLCV DataFrame.

    Operations (in order):
        1. Ensure 'Date' column is datetime.
        2. Sort by Date (chronological).
        3. Drop duplicate dates (keep last).
        4. Drop rows with NaN or zero/negative Close.
        5. Reset integer index.

    Args:
        df: Raw DataFrame with at least ['Date', 'Close'] columns.

    Returns:
        Tuple of (cleaned_df, report_dict) where report_dict contains:
            input_rows, output_rows, dropped_dups, dropped_invalid
    """
    n_in = len(df)

    work = df.copy()
    work["Date"] = pd.to_datetime(work["Date"])
    work.sort_values("Date", inplace=True)

    # Remove duplicate dates
    n_before_dup = len(work)
    work.drop_duplicates(subset=["Date"], keep="last", inplace=True)
    dropped_dups = n_before_dup - len(work)

    # Remove invalid Close values
    n_before_inv = len(work)
    work = work.dropna(subset=["Close"])
    work = work[work["Close"] > 0]
    dropped_invalid = n_before_inv - len(work)

    work.reset_index(drop=True, inplace=True)

    report = {
        "input_rows":    n_in,
        "output_rows":   len(work),
        "dropped_dups":  dropped_dups,
        "dropped_invalid": dropped_invalid,
    }
    logger.info(
        "clean_ohlcv: %d → %d rows (dups=%d, invalid=%d)",
        n_in, len(work), dropped_dups, dropped_invalid,
    )
    return work, report


# ---------------------------------------------------------------------------
# Step 2 — Validate dataset size
# ---------------------------------------------------------------------------

def validate_dataset(
    df: pd.DataFrame,
    min_records: int = config.MIN_RECORDS,
) -> None:
    """
    Ensure the dataset has enough rows to create at least one LSTM sequence.

    Args:
        df:          Cleaned DataFrame.
        min_records: Minimum acceptable row count.

    Raises:
        PreprocessingError: If the dataset is too short.
    """
    needed = max(min_records, config.LSTM_LOOKBACK + 1)
    if len(df) < needed:
        raise PreprocessingError(
            f"Only {len(df)} rows after cleaning — need at least {needed} "
            f"(lookback={config.LSTM_LOOKBACK} + 1 target). "
            "Collect more data first."
        )


# ---------------------------------------------------------------------------
# Step 3 — Chronological train/test split
# ---------------------------------------------------------------------------

def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = config.TRAIN_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split *df* into training and test sets by row index (never shuffle).

    Args:
        df:          Sorted DataFrame.
        train_ratio: Fraction of rows assigned to training (default 0.8).

    Returns:
        (train_df, test_df) — both with reset indexes.

    Why NOT random split?
        We must never use future data to train on. Chronological split
        ensures the model only learns from the past to predict the future.
    """
    n_train = int(len(df) * train_ratio)
    train = df.iloc[:n_train].reset_index(drop=True)
    test  = df.iloc[n_train:].reset_index(drop=True)
    logger.info(
        "Chronological split: %d train / %d test (ratio=%.0f%%)",
        len(train), len(test), train_ratio * 100,
    )
    return train, test


# ---------------------------------------------------------------------------
# Step 4 — Sliding window sequence creation
# ---------------------------------------------------------------------------

def create_sequences(
    scaled_data: np.ndarray,
    lookback: int = config.LSTM_LOOKBACK,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate (X, y) sliding window pairs from a 1-D scaled array.

    For each valid position i:
        X[i] = scaled_data[i : i + lookback]   (shape: lookback × 1)
        y[i] = scaled_data[i + lookback]        (next-step target)

    Args:
        scaled_data: 1-D numpy array of scaled Close prices.
        lookback:    Window length (default 60 trading sessions).

    Returns:
        X: np.ndarray of shape (N, lookback, 1)
        y: np.ndarray of shape (N,)

    Raises:
        PreprocessingError: If scaled_data is too short.
    """
    if len(scaled_data) <= lookback:
        raise PreprocessingError(
            f"Scaled data has {len(scaled_data)} points — need > {lookback} "
            "to create at least one sequence."
        )

    X_list, y_list = [], []
    for i in range(len(scaled_data) - lookback):
        X_list.append(scaled_data[i : i + lookback])
        y_list.append(scaled_data[i + lookback])

    X = np.array(X_list, dtype=np.float32)  # (N, lookback)
    y = np.array(y_list, dtype=np.float32)  # (N,)
    X = X.reshape(X.shape[0], X.shape[1], 1) # (N, lookback, 1) — LSTM 3D input

    logger.info("Created %d sequences (lookback=%d)", len(X), lookback)
    return X, y


# ---------------------------------------------------------------------------
# Main pipeline — prepare everything for LSTM
# ---------------------------------------------------------------------------

def prepare_lstm_data(
    df: pd.DataFrame,
    lookback: int = config.LSTM_LOOKBACK,
    train_ratio: float = config.TRAIN_RATIO,
) -> dict:
    """
    Full preprocessing pipeline: clean → split → scale → sequence.

    Args:
        df:          Raw or cleaned OHLCV DataFrame.
        lookback:    Sliding window size.
        train_ratio: Fraction of data for training.

    Returns:
        dict with keys:
            X_train, y_train — training sequences
            X_test,  y_test  — test sequences
            scaler           — fitted MinMaxScaler
            train_df         — training DataFrame slice
            test_df          — test DataFrame slice
            n_train, n_test  — sequence counts
    """
    clean, _ = clean_ohlcv(df)
    validate_dataset(clean)

    train_df, test_df = chronological_split(clean, train_ratio)

    # Fit scaler on training Close prices ONLY — prevents data leakage
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_close = train_df["Close"].values.reshape(-1, 1)
    scaler.fit(train_close)

    # Scale both sets using the training-fitted scaler
    scaled_train = scaler.transform(train_close).flatten()
    scaled_test  = scaler.transform(
        test_df["Close"].values.reshape(-1, 1)
    ).flatten()

    # For test sequences we need the last `lookback` training points as seed
    scaled_full_for_test = np.concatenate([
        scaled_train[-lookback:],
        scaled_test,
    ])

    X_train, y_train = create_sequences(scaled_train, lookback)
    X_test,  y_test  = create_sequences(scaled_full_for_test, lookback)

    logger.info(
        "prepare_lstm_data: X_train=%s  X_test=%s",
        X_train.shape, X_test.shape,
    )

    return {
        "X_train":  X_train,
        "y_train":  y_train,
        "X_test":   X_test,
        "y_test":   y_test,
        "scaler":   scaler,
        "train_df": train_df,
        "test_df":  test_df,
        "n_train":  len(X_train),
        "n_test":   len(X_test),
    }


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_processed(df: pd.DataFrame, ticker: str) -> Path:
    """Save cleaned DataFrame to data/processed/{ticker}.csv."""
    ensure_dirs()
    path = config.DATA_PROCESSED_DIR / f"{ticker}.csv"
    df.to_csv(path, index=False)
    logger.info("Saved %d processed rows for %s → %s", len(df), ticker, path)
    return path


def load_processed(ticker: str) -> pd.DataFrame:
    """Load processed CSV for *ticker*. Raises FileNotFoundError if absent."""
    path = config.DATA_PROCESSED_DIR / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No processed data found for '{ticker}' at {path}. "
            "Run preprocessing first."
        )
    return pd.read_csv(path, parse_dates=["Date"])


def save_scaler(scaler: MinMaxScaler, ticker: str) -> Path:
    """Atomically persist fitted MinMaxScaler to models/{ticker}_scaler.pkl."""
    ensure_dirs()
    path = config.MODELS_DIR / f"{ticker}_scaler.pkl"
    tmp_path = config.MODELS_DIR / f".{ticker}_scaler.tmp.pkl"
    try:
        joblib.dump(scaler, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    logger.info("Saved scaler for %s → %s", ticker, path)
    return path


def load_scaler(ticker: str) -> MinMaxScaler:
    """Load and return the fitted MinMaxScaler for *ticker*."""
    path = config.MODELS_DIR / f"{ticker}_scaler.pkl"
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"No valid scaler found for '{ticker}' at {path}. Train the model first."
        )
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Convenience wrapper for single-stock preprocessing
# ---------------------------------------------------------------------------

def preprocess_stock(ticker: str) -> dict:
    """
    Load raw CSV for *ticker*, clean it, save processed CSV.

    Args:
        ticker: e.g. 'RELIANCE'.

    Returns:
        Preprocessing report dict.

    Raises:
        FileNotFoundError: Raw data not found.
        PreprocessingError: Data too small after cleaning.
    """
    from src.data_collection import load_raw  # lazy import to avoid circular
    raw = load_raw(ticker)
    clean, report = clean_ohlcv(raw)
    validate_dataset(clean)
    save_processed(clean, ticker)
    return report


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    tickers = instruments.default_symbols()
    print(f"{'TICKER':<14} {'IN':<6} {'OUT':<6} {'DUPS':<6} {'INVALID'}")
    print("-" * 50)
    for tk in tickers:
        try:
            report = preprocess_stock(tk)
            print(
                f"{tk:<14} {report['input_rows']:<6} {report['output_rows']:<6} "
                f"{report['dropped_dups']:<6} {report['dropped_invalid']}"
            )
        except FileNotFoundError as exc:
            print(f"{tk:<14} MISSING RAW DATA — {exc}")
    sys.exit(0)
