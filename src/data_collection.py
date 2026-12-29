"""
Module 1 — DATA COLLECTION via Upstox API V3
=============================================
Objective 1: Collect historical OHLCV stock data through the official
Upstox API V3 and persist it locally as CSV files.

This module:
  - Resolves ticker symbols to Upstox instrument keys (from config.py)
  - Uses UpstoxClient to authenticate and fetch daily OHLCV candles
  - Converts raw candle arrays to a normalised pandas DataFrame
  - Saves data to data/raw/{ticker}.csv
  - Loads previously saved data when working offline

Column schema (RAW_COLUMNS):
    Date   — trading date (datetime64, tz-naive)
    Open   — session opening price  (INR)
    High   — session high           (INR)
    Low    — session low            (INR)
    Close  — session closing price  (INR) ← LSTM target
    Volume — shares traded

Why Upstox API?
    Upstox provides an official, authenticated REST API for NSE/BSE
    historical data with clear SLAs and rate limits. Unlike unofficial
    scraping libraries, it gives us structured, validated OHLCV data
    with a proper authentication layer.

Why sort chronologically?
    LSTM models learn temporal dependencies. The model must see data in
    the order it occurred in real time. Shuffling destroys the causal
    structure between consecutive trading sessions.

Viva Q: What does OHLCV stand for?
    Open: Price at which trading begins for the session.
    High: Highest price reached during the session.
    Low:  Lowest price reached during the session.
    Close: Final price at market close — our LSTM target.
    Volume: Total number of shares traded in the session.
"""
import logging
from datetime import date
from pathlib import Path

import pandas as pd

import config
from src import instruments
from src.upstox_client import UpstoxAuthError, UpstoxAPIError, UpstoxClient
from src.utils import ensure_dirs, validate_ticker, InvalidTickerError

logger = logging.getLogger(__name__)

RAW_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class DataCollectionError(RuntimeError):
    """Raised when Upstox data cannot be fetched or is empty/invalid."""


# ---------------------------------------------------------------------------
# Candle → DataFrame conversion
# ---------------------------------------------------------------------------

def candles_to_dataframe(candles: list) -> pd.DataFrame:
    """
    Convert raw Upstox candle arrays to a clean, typed DataFrame.

    Upstox V3 candle format (each element is a list):
        [timestamp_ISO, open, high, low, close, volume, oi]

    Processing steps:
        1. Extract the 7 fields into a DataFrame.
        2. Parse the ISO timestamp → datetime → date-only (tz-naive).
        3. Cast OHLCV columns to float/int.
        4. Sort chronologically (oldest row first).
        5. Drop any duplicate dates (keep last).
        6. Reset index to 0,1,2,...

    Args:
        candles: List of candle arrays from UpstoxClient (already oldest-first).

    Returns:
        DataFrame with columns RAW_COLUMNS, Date as datetime64[ns].

    Raises:
        DataCollectionError: If candles is empty.
    """
    if not candles:
        raise DataCollectionError("No candles to convert — empty list received.")

    records = []
    for c in candles:
        # c = [timestamp, open, high, low, close, volume, oi]
        ts_raw, open_, high, low, close, volume, *_ = c
        # Parse ISO timestamp in IST (Upstox marks daily bars at 00:00+05:30).
        # Converting to UTC first would shift every trading date back by 1 day!
        try:
            ts = pd.to_datetime(ts_raw)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
        except Exception:
            ts = pd.to_datetime(str(ts_raw)[:10])
        records.append({
            "Date":   ts,
            "Open":   float(open_),
            "High":   float(high),
            "Low":    float(low),
            "Close":  float(close),
            "Volume": float(volume),
        })

    df = pd.DataFrame(records, columns=RAW_COLUMNS)
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()  # strip time component
    df.sort_values("Date", inplace=True)
    df.drop_duplicates(subset=["Date"], keep="last", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ---------------------------------------------------------------------------
# Primary data fetch function
# ---------------------------------------------------------------------------

def fetch_stock_data(
    ticker: str,
    from_date: str | None = None,
    to_date: str | None = None,
    access_token: str | None = None,
) -> pd.DataFrame:
    """
    Download historical daily OHLCV data for *ticker* from Upstox API V3.

    Args:
        ticker:       e.g. 'RELIANCE'. Must exist in the NSE instrument universe.
        from_date:    Start date 'YYYY-MM-DD'. Defaults to config.DEFAULT_FROM_DATE.
        to_date:      End date   'YYYY-MM-DD'. Defaults to today.
        access_token: Upstox bearer token. Falls back to config.UPSTOX_ACCESS_TOKEN.

    Returns:
        DataFrame with columns RAW_COLUMNS, sorted oldest-to-newest.

    Raises:
        InvalidTickerError:   Ticker not in supported universe.
        DataCollectionError:  Auth failure, API error, or empty response.
    """
    ticker    = validate_ticker(ticker)
    from_date = from_date or config.DEFAULT_FROM_DATE
    to_date   = to_date   or str(date.today())

    instrument_key = instruments.instrument_key(ticker)

    ensure_dirs()
    client = UpstoxClient(access_token=access_token)

    try:
        candles = client.fetch_candles_chunked(instrument_key, from_date, to_date)
    except UpstoxAuthError as exc:
        raise DataCollectionError(str(exc)) from exc
    except UpstoxAPIError as exc:
        raise DataCollectionError(str(exc)) from exc

    if not candles:
        raise DataCollectionError(
            f"Upstox returned zero candles for '{ticker}' "
            f"({from_date} → {to_date}). "
            "The instrument may be unavailable or the date range is invalid."
        )

    df = candles_to_dataframe(candles)
    logger.info(
        "Fetched %d daily candles for %s (%s → %s)",
        len(df), ticker, from_date, to_date,
    )
    return df


# ---------------------------------------------------------------------------
# CSV persistence
# ---------------------------------------------------------------------------

def save_raw(df: pd.DataFrame, ticker: str) -> Path:
    """
    Save raw OHLCV DataFrame to data/raw/{ticker}.csv.

    Args:
        df:     DataFrame with RAW_COLUMNS.
        ticker: Ticker symbol (used in the filename).

    Returns:
        Path to the saved file.
    """
    ensure_dirs()
    path = config.DATA_RAW_DIR / f"{ticker}.csv"
    df.to_csv(path, index=False)
    logger.info("Saved %d raw records for %s → %s", len(df), ticker, path)
    return path


def load_raw(ticker: str) -> pd.DataFrame:
    """
    Load a previously downloaded raw CSV for *ticker*.

    Args:
        ticker: Ticker symbol.

    Returns:
        DataFrame with RAW_COLUMNS. Date column parsed as datetime.

    Raises:
        FileNotFoundError: If the CSV does not exist — call collect first.
    """
    path = config.DATA_RAW_DIR / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No raw data file found for '{ticker}' at {path}. "
            "Run data collection first."
        )
    df = pd.read_csv(path, parse_dates=["Date"])
    logger.debug("Loaded %d rows from %s", len(df), path)
    return df


# ---------------------------------------------------------------------------
# Batch collection
# ---------------------------------------------------------------------------

def collect_all(
    tickers: list | None = None,
    from_date: str | None = None,
    access_token: str | None = None,
) -> dict:
    """
    Download and save data for all (or specified) tickers.

    Args:
        tickers:      List of ticker symbols. Defaults to the featured universe symbols.
        from_date:    Data start date (optional).
        access_token: Upstox bearer token (optional).

    Returns:
        dict mapping each ticker to a status record:
          {'status': 'ok',     'rows': N, 'path': str}  — on success
          {'status': 'failed', 'message': str}           — on failure
    """
    tickers = tickers or instruments.default_symbols()
    summary: dict = {}

    for ticker in tickers:
        logger.info("Collecting %s …", ticker)
        try:
            df   = fetch_stock_data(ticker, from_date=from_date, access_token=access_token)
            path = save_raw(df, ticker)
            summary[ticker] = {
                "status": "ok",
                "rows":   len(df),
                "path":   str(path),
            }
        except (DataCollectionError, InvalidTickerError) as exc:
            logger.error("Failed to collect %s: %s", ticker, exc)
            summary[ticker] = {"status": "failed", "message": str(exc)}

    return summary


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    result = collect_all()
    print()
    print(f"{'TICKER':<14} {'STATUS':<8} {'RECORDS':<9} DETAIL")
    print("-" * 70)
    for tk, info in result.items():
        if info["status"] == "ok":
            print(f"{tk:<14} {'OK':<8} {info['rows']:<9} {info['path']}")
        else:
            print(f"{tk:<14} {'FAILED':<8} {'-':<9} {info['message']}")
    sys.exit(0 if all(v["status"] == "ok" for v in result.values()) else 1)
