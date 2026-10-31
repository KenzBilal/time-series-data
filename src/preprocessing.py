"""
Module 2 - DATA PREPROCESSING
=============================
Cleans the raw OHLCV data and prepares the exact two-column dataset that
Facebook Prophet requires:

    ds  = trading date      (Prophet's mandatory time column name)
    y   = closing price     (Prophet's mandatory target column name)

Why clean at all? Real market data contains defects: duplicated rows from
API retries, missing values on halted trading days, and occasionally
zero/negative prices from bad ticks. Prophet cannot tolerate NaN in `y`,
and duplicates would bias the model - so every defect is removed HERE and
counted in a report, never silently ignored.

Pipeline role:  data/raw/<TICKER>.csv  ->  clean + validate  ->  data/processed/

Inputs : raw CSV (Date, Open, High, Low, Close, Adj Close, Volume)
Outputs: data/processed/<TICKER>.csv           (clean OHLCV)
         data/processed/<TICKER>_prophet.csv   (ds, y)  <- used by forecasting
         a cleaning report dict (rows in/out, defects removed)
"""
import logging
from pathlib import Path

import pandas as pd

import config
from src.data_collection import load_raw
from src.utils import ensure_dirs, validate_ticker

logger = logging.getLogger(__name__)


class PreprocessingError(ValueError):
    """Raised when a dataset cannot be cleaned into a valid modelling set."""


def detect_missing(df: pd.DataFrame) -> dict[str, int]:
    """Count missing values per column, e.g. {'Close': 2, 'Volume': 0}."""
    return {col: int(df[col].isna().sum()) for col in df.columns}


def clean_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean_df, report). The clean frame is guaranteed to be:

    - free of duplicate rows
    - chronologically sorted (oldest first)
    - free of rows with a missing or non-positive Close price
      (a stock price of 0 or less is a data error, never a real trade)
    - Date column converted to datetime
    """
    report: dict = {"rows_in": len(df)}
    work = df.copy()

    # 1. Date -> real datetime so Prophet and pandas can order time.
    work["Date"] = pd.to_datetime(work["Date"])

    # 2. Exact duplicate rows (API retries can repeat a day).
    before = len(work)
    work.drop_duplicates(inplace=True)
    report["duplicates_removed"] = before - len(work)

    # 3. Chronological order - time series must never be shuffled.
    work.sort_values("Date", inplace=True)

    # 4. Rows whose Close is missing cannot be modelled or charted.
    missing_close = work["Close"].isna()
    report["missing_close_dropped"] = int(missing_close.sum())
    work = work[~missing_close]

    # 5. Non-positive prices are invalid market data.
    invalid = work["Close"] <= 0
    report["invalid_price_dropped"] = int(invalid.sum())
    work = work[~invalid]

    # 6. Collapse any duplicate DATES (same day twice -> keep the last).
    before = len(work)
    work.drop_duplicates(subset=["Date"], keep="last", inplace=True)
    report["duplicate_dates_removed"] = before - len(work)

    work.reset_index(drop=True, inplace=True)
    report["rows_out"] = len(work)
    report["missing_by_column"] = detect_missing(work)
    return work, report


def validate_dataset(df: pd.DataFrame, min_records: int = config.MIN_RECORDS) -> None:
    """Refuse to model a series that is too short or lacks a price column."""
    if "Close" not in df.columns:
        raise PreprocessingError("Dataset has no 'Close' column.")
    if len(df) < min_records:
        raise PreprocessingError(
            f"Dataset too short to model: {len(df)} rows < {min_records} required. "
            "Download a longer history before forecasting."
        )


def to_prophet(df: pd.DataFrame) -> pd.DataFrame:
    """Build the (ds, y) frame Prophet demands: ds=date, y=close price."""
    out = pd.DataFrame({
        "ds": pd.to_datetime(df["Date"]),
        "y": df["Close"].astype(float),
    })
    return out.sort_values("ds").reset_index(drop=True)


def save_processed(df: pd.DataFrame, ticker: str) -> Path:
    """Save the cleaned OHLCV frame to data/processed/<TICKER>.csv."""
    ticker = validate_ticker(ticker)
    ensure_dirs()
    path = config.DATA_PROCESSED_DIR / f"{ticker}.csv"
    df.to_csv(path, index=False)
    return path


def save_prophet(df: pd.DataFrame, ticker: str) -> Path:
    """Save the Prophet-format (ds, y) frame."""
    ticker = validate_ticker(ticker)
    ensure_dirs()
    path = config.DATA_PROCESSED_DIR / f"{ticker}_prophet.csv"
    df.to_csv(path, index=False)
    return path


def load_prophet(ticker: str) -> pd.DataFrame:
    """Load a saved (ds, y) dataset, parsing dates back to datetime."""
    ticker = validate_ticker(ticker)
    path = config.DATA_PROCESSED_DIR / f"{ticker}_prophet.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No processed Prophet data for {ticker} ({path}). "
            "Run preprocessing first."
        )
    return pd.read_csv(path, parse_dates=["ds"])


def preprocess_stock(ticker: str, min_records: int = config.MIN_RECORDS) -> dict:
    """Full Objective-2 pipeline for one stock.

    Reads the raw CSV, cleans it, validates it, writes BOTH processed CSVs
    and returns a dictionary report for logs / the web dashboard.

    Raises:
        FileNotFoundError: no raw CSV exists for the ticker.
        PreprocessingError: cleaned data still unusable (e.g. too short).
    """
    ticker = validate_ticker(ticker)
    raw = load_raw(ticker)                       # FileNotFoundError if absent
    clean, report = clean_ohlcv(raw)
    validate_dataset(clean, min_records=min_records)

    processed_path = save_processed(clean, ticker)
    prophet_path = save_prophet(to_prophet(clean), ticker)

    report.update({
        "ticker": ticker,
        "processed_path": str(processed_path),
        "prophet_path": str(prophet_path),
    })
    logger.info(
        "%s: %d -> %d rows (dups=%d, missing close=%d, invalid=%d)",
        ticker, report["rows_in"], report["rows_out"],
        report["duplicates_removed"], report["missing_close_dropped"],
        report["invalid_price_dropped"],
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for tk in config.STOCKS:
        try:
            r = preprocess_stock(tk)
            print(f"{tk:<14} {r['rows_in']:>5} -> {r['rows_out']:>5} rows | "
                  f"dups={r['duplicates_removed']} missing_close={r['missing_close_dropped']} "
                  f"invalid={r['invalid_price_dropped']}")
        except Exception as exc:
            print(f"{tk:<14} FAILED: {exc}")
