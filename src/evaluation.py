"""
Module 5 - MODEL EVALUATION
===========================
Measures how well Prophet predicts prices it has NEVER seen, and compares
it against a naive baseline so "the model works" is a proven claim, not a
feeling.

METHODOLOGY - why the split is chronological:
    Time series cannot be split RANDOMLY. If the model trains on December
    and is tested on March, it has already seen the future. We therefore
    train on the FIRST train_ratio of history and test on the LAST
    remainder - the model only ever sees the past.

THE METRICS (lower is better for all three):
    MAE   - Mean Absolute Error. "On a typical day my prediction is off by
            X rupees." Same unit as the price, easiest to interpret.
    RMSE  - Root Mean Squared Error. Like MAE but punishes big misses
            harder (errors are squared first). RMSE >= MAE always; a large
            gap between them means a few catastrophic predictions.
    MAPE  - Mean Absolute Percentage Error. "Off by X% on average."
            Scale-free, so you can compare RELIANCE (~1200 INR) with
            HDFCBANK (~800 INR) fairly. Days with actual price 0 cannot
            form a percentage and are excluded.

THE BASELINE - last-price-carry-forward:
    Predict tomorrow's price = today's price. Boring, but embarrassingly
    hard to beat on short horizons. If Prophet cannot beat it, Prophet is
    not adding value - and we say so in the results.

HOLIDAY ALIGNMENT: predictions are inner-joined with actual test dates, so
a predicted NSE holiday (see forecasting module) is excluded from scoring
instead of being falsely counted as an error.

Inputs : data/processed/<TICKER>_prophet.csv (ds, y)
Outputs: reports/results/<TICKER>_evaluation.json + dict for the dashboard
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.forecasting import forecast_for_ticker, future_only
from src.preprocessing import load_prophet
from src.utils import ensure_dirs, save_json, validate_ticker

logger = logging.getLogger(__name__)


class EvaluationError(RuntimeError):
    """Raised when a model cannot be evaluated on held-out data."""


# --------------------------------------------------------------------------
# Metric implementations (explicit formulas - no black boxes)
# --------------------------------------------------------------------------
def mae(actual, pred) -> float:
    """Mean Absolute Error: average |actual - predicted|, in price units."""
    a, p = _as_arrays(actual, pred)
    return float(np.mean(np.abs(a - p)))


def rmse(actual, pred) -> float:
    """Root Mean Squared Error: sqrt of mean squared error, price units."""
    a, p = _as_arrays(actual, pred)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(actual, pred) -> float:
    """Mean Absolute Percentage Error, in percent.

    Observations with actual == 0 are skipped (division would be undefined).
    """
    a, p = _as_arrays(actual, pred)
    mask = a != 0
    if not mask.any():
        raise EvaluationError("MAPE undefined: every actual value is zero.")
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100.0)


def _as_arrays(actual, pred) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(list(actual), dtype=float)
    p = np.asarray(list(pred), dtype=float)
    if a.shape != p.shape:
        raise EvaluationError(
            f"actual/predicted length mismatch: {a.shape} vs {p.shape}"
        )
    if a.size == 0:
        raise EvaluationError("Cannot evaluate empty prediction sets.")
    return a, p


def evaluate_predictions(actual, pred) -> dict[str, float]:
    """Compute all three metrics, rounded to 4 decimals for reporting."""
    return {
        "MAE": round(mae(actual, pred), 4),
        "RMSE": round(rmse(actual, pred), 4),
        "MAPE": round(mape(actual, pred), 4),
    }


# --------------------------------------------------------------------------
# Split + baseline
# --------------------------------------------------------------------------
def chronological_split(df: pd.DataFrame, train_ratio: float = config.TRAIN_RATIO):
    """Split (ds, y) history into (train, test) keeping strict time order.

    The first train_ratio of rows trains; the rest is held out for testing.
    """
    if not 0 < train_ratio < 1:
        raise EvaluationError(
            f"train_ratio must be between 0 and 1, got {train_ratio}"
        )
    df = df.sort_values("ds").reset_index(drop=True)
    split_at = int(len(df) * train_ratio)
    return df.iloc[:split_at].copy(), df.iloc[split_at:].copy()


def naive_baseline(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Carry the last observed training price forward for every test day."""
    last_close = float(train["Close"].iloc[-1]) if "Close" in train else float(train["y"].iloc[-1])
    return pd.Series([last_close] * len(test), name="baseline_pred")


# --------------------------------------------------------------------------
# Full evaluation for one stock
# --------------------------------------------------------------------------
def evaluate_stock(
    ticker: str,
    train_ratio: float = config.TRAIN_RATIO,
    periods: int | None = None,
    settings: dict | None = None,
) -> dict:
    """Train Prophet on the training window only, forecast the test window,
    score it against actual prices, and compare with the naive baseline.

    Returns:
        {"prophet_metrics", "baseline_metrics", "prophet_beats_baseline",
         "n_train", "n_test", "evaluated_dates", "comparison", "results_path"}
    """
    ticker = validate_ticker(ticker)
    df = load_prophet(ticker)                       # [ds, y]
    train, test = chronological_split(df, train_ratio)

    # Train EXCLUSIVELY on the past: test rows never reach Prophet.fit().
    horizon = periods or len(test)
    result = forecast_for_ticker(
        ticker, periods=horizon, settings=settings, df_prophet=train,
        persist=False,     # never overwrite the production (full-history) model
    )
    predictions = future_only(result["forecast"])[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    # Inner join: score only dates that are both predicted and actually traded.
    comparison = test.merge(predictions, on="ds", how="inner")
    if comparison.empty:
        raise EvaluationError(
            f"{ticker}: no overlapping dates between the {horizon}-day forecast "
            "and the held-out test window - cannot score the model."
        )

    actual = comparison["y"].tolist()
    predicted = comparison["yhat"].tolist()
    prophet_metrics = evaluate_predictions(actual, predicted)

    # Baseline: today's price = tomorrow's price, scored on the SAME dates.
    last_train_price = float(train["y"].iloc[-1])
    baseline_metrics = evaluate_predictions(
        actual, [last_train_price] * len(comparison)
    )

    comparison["baseline"] = last_train_price
    beats = {
        m: prophet_metrics[m] < baseline_metrics[m] for m in prophet_metrics
    }

    ensure_dirs()
    results_path = config.RESULTS_DIR / f"{ticker}_evaluation.json"
    payload = {
        "ticker": ticker,
        "train_ratio": train_ratio,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_scored_days": int(len(comparison)),
        "prophet_metrics": prophet_metrics,
        "baseline_metrics": baseline_metrics,
        "prophet_beats_baseline": beats,
        "last_train_price": round(last_train_price, 2),
        "evaluated_dates": [str(d.date()) for d in comparison["ds"]],
    }
    save_json(payload, results_path)
    logger.info(
        "%s evaluation: Prophet MAE=%.2f RMSE=%.2f MAPE=%.2f%% | baseline MAPE=%.2f%%",
        ticker, prophet_metrics["MAE"], prophet_metrics["RMSE"],
        prophet_metrics["MAPE"], baseline_metrics["MAPE"],
    )
    return {**payload, "comparison": comparison, "results_path": results_path}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for tk in config.STOCKS:
        try:
            r = evaluate_stock(tk)
            pm, bm = r["prophet_metrics"], r["baseline_metrics"]
            verdict = "PROPHET WINS" if r["prophet_beats_baseline"]["MAPE"] else "BASELINE WINS"
            print(f"{tk:<14} days={r['n_scored_days']:>3} | "
                  f"Prophet  MAE={pm['MAE']:>8.2f} RMSE={pm['RMSE']:>8.2f} MAPE={pm['MAPE']:>6.2f}% | "
                  f"Baseline MAE={bm['MAE']:>8.2f} MAPE={bm['MAPE']:>6.2f}% | {verdict}")
        except Exception as exc:
            print(f"{tk:<14} FAILED: {exc}")
