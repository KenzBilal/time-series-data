"""
Module 1 - DATA COLLECTION
==========================
Downloads historical stock market data (OHLCV) from Yahoo Finance through
the **unofficial** `yfinance` library and stores it as raw CSV files.

Why yfinance? It is the simplest free Python gateway to Yahoo Finance's
historical price API. IMPORTANT: yfinance is NOT an official Yahoo API - it
scrapes Yahoo's public endpoints, so it can break or be rate-limited (HTTP
429) without notice. That is why every network call here is wrapped in
error handling and every failure is reported, never hidden.

Pipeline role:  Yahoo Finance  ->  data/raw/<TICKER>.csv  ->  preprocessing

Inputs : ticker symbol (e.g. "RELIANCE.NS"), period string (e.g. "5y")
Outputs: tidy DataFrame with columns
         [Date, Open, High, Low, Close, Adj Close, Volume], oldest first,
         or CSV files on disk via save_raw().
"""
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

import config
from src.utils import ensure_dirs, validate_ticker

logger = logging.getLogger(__name__)

# Canonical column order for every raw dataset in this project.
RAW_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]


class DataCollectionError(RuntimeError):
    """Raised when Yahoo Finance returns nothing usable (network, rate limit,
    delisted ticker, ...). Always carries a human-readable reason."""


def _normalise_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Convert raw yfinance output into the project's flat CSV schema.

    Newer yfinance versions return MULTI-INDEX columns, e.g.
        (Price='Close', Ticker='RELIANCE.NS')
    We keep only the Price level so downstream modules always see plain
    names: Open, High, Low, Close, Adj Close, Volume.
    """
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_stock_data(
    ticker: str,
    period: str = config.DEFAULT_PERIOD,
    start: str | None = None,
    end: str | None = None,
    interval: str = config.DEFAULT_INTERVAL,
) -> pd.DataFrame:
    """Download historical daily bars for *ticker* from Yahoo Finance.

    Args:
        ticker:   Yahoo symbol, e.g. "RELIANCE.NS" (.NS = NSE, India).
        period:   yfinance look-back window ("1mo", "1y", "5y", "max").
        start/end: optional explicit YYYY-MM-DD dates (override period).
        interval: bar size; "1d" = daily.

    Returns:
        DataFrame with columns RAW_COLUMNS, sorted oldest-to-newest.

    Raises:
        InvalidTickerError: ticker not in the configured stock universe.
        DataCollectionError: empty response or network/API failure.
    """
    ticker = validate_ticker(ticker)          # reject typos before any request
    ensure_dirs()

    try:
        # auto_adjust=False keeps an explicit "Adj Close" column, which the
        # project brief requires; Close stays unadjusted.
        raw = yf.download(
            ticker,
            period=period,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:  # network down, DNS, HTTP 429, parsing bug, ...
        raise DataCollectionError(
            f"Yahoo Finance request failed for {ticker}: {exc}"
        ) from exc

    if raw is None or raw.empty:
        raise DataCollectionError(
            f"Yahoo Finance returned no data for {ticker} "
            f"(period={period}, start={start}, end={end}). "
            "The ticker may be delisted, misspelled, or Yahoo may be rate-limiting."
        )

    df = _normalise_columns(raw, ticker).reset_index()

    # yfinance names the index "Date" for daily data; be defensive anyway.
    if df.columns[0] != "Date":
        df.rename(columns={df.columns[0]: "Date"}, inplace=True)

    # Ensure all expected columns exist; add missing ones as NaN so
    # preprocessing can report them instead of the schema exploding later.
    for col in RAW_COLUMNS:
        if col not in df.columns:
            logger.warning("%s: column %s missing from API response", ticker, col)
            df[col] = pd.NA

    df = df[RAW_COLUMNS].copy()
    # Yahoo may return tz-aware or tz-naive dates depending on region/version;
    # normalise to tz-naive datetimes so CSVs and comparisons stay simple.
    dates = pd.to_datetime(df["Date"])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    df["Date"] = dates
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def save_raw(df: pd.DataFrame, ticker: str) -> Path:
    """Persist a raw dataset to data/raw/<TICKER>.csv and return the path.

    The file name is derived ONLY from the validated ticker symbol, so this
    function can never overwrite an unrelated file.
    """
    ticker = validate_ticker(ticker)
    ensure_dirs()
    path = config.DATA_RAW_DIR / f"{ticker}.csv"
    df.to_csv(path, index=False)
    logger.info("Saved %d raw records for %s -> %s", len(df), ticker, path)
    return path


def load_raw(ticker: str) -> pd.DataFrame:
    """Load a previously saved raw CSV back into a DataFrame."""
    ticker = validate_ticker(ticker)
    path = config.DATA_RAW_DIR / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No raw data for {ticker}. Run data collection first ({path})."
        )
    df = pd.read_csv(path, parse_dates=["Date"])
    return df


def collect_all(
    tickers: list[str] | None = None, period: str = config.DEFAULT_PERIOD
) -> dict[str, dict]:
    """Download and save every configured stock; never crash on one failure.

    Returns a summary dict per ticker:
        {"status": "ok", "rows": N, "path": "..."} on success
        {"status": "failed", "message": "..."}      on failure
    """
    tickers = tickers or list(config.STOCKS)
    summary: dict[str, dict] = {}
    for ticker in tickers:
        try:
            df = fetch_stock_data(ticker, period=period)
            if len(df) < config.MIN_RECORDS:
                raise DataCollectionError(
                    f"only {len(df)} rows (< {config.MIN_RECORDS}); too short to model"
                )
            path = save_raw(df, ticker)
            summary[ticker] = {"status": "ok", "rows": len(df), "path": str(path)}
        except Exception as exc:
            logger.error("Collection failed for %s: %s", ticker, exc)
            summary[ticker] = {"status": "failed", "message": str(exc)}
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    result = collect_all()
    print(f"\n{'TICKER':<14} {'STATUS':<8} {'RECORDS':<9} DETAIL")
    for tk, info in result.items():
        if info["status"] == "ok":
            print(f"{tk:<14} {'OK':<8} {info['rows']:<9} {info['path']}")
        else:
            print(f"{tk:<14} {'FAILED':<8} {'-':<9} {info['message']}")
