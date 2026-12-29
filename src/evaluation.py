"""
Module 5 — MODEL EVALUATION
============================
Objective 5: Evaluate the LSTM forecasting model using standard regression
metrics and compare its performance against a naive baseline.

--- Metrics Used (lower is always better) ---

MAE — Mean Absolute Error
    MAE = mean(|actual_i − predicted_i|)
    Interpretation: "On average, the prediction is off by ₹X."
    Unit: same as the target variable (Indian Rupees).
    Advantage: easy to interpret, not sensitive to outliers.

RMSE — Root Mean Squared Error
    RMSE = sqrt(mean((actual_i − predicted_i)²))
    Interpretation: Similar to MAE but PENALISES large errors more.
    RMSE ≥ MAE always. If RMSE >> MAE, there are occasional large errors.
    Advantage: differentiable; widely used in finance.

MAPE — Mean Absolute Percentage Error
    MAPE = mean(|actual_i − predicted_i| / actual_i) × 100
    Interpretation: "Predictions are off by X% on average."
    Unit: percentage (scale-free — can compare different stocks).
    Limitation: undefined when actual_i = 0 (handled by skipping zeros).

--- Naive Baseline ---
The last-observation carry-forward baseline predicts:
    predicted_t = actual_{t-1}
i.e. "tomorrow's price equals today's price."

This is surprisingly hard to beat on short horizons. If the LSTM's RMSE
is not significantly lower than the baseline's RMSE, it provides little
added value. The comparison demonstrates the model's genuine contribution.

--- Viva Questions ---
Q: Why use multiple metrics instead of just one?
A: Each metric captures a different aspect of error:
   MAE gives average error magnitude; RMSE reveals large error sensitivity;
   MAPE allows cross-stock comparison. Relying on one metric can be misleading.

Q: What is the naive baseline and why is it important?
A: The naive baseline predicts no change (last value repeated). It represents
   the simplest possible forecast. A model that cannot outperform this baseline
   has failed to extract useful temporal patterns.

Q: What is a good MAPE for stock price forecasting?
A: There is no universal threshold. In practice, MAPE < 5% is considered
   good for short-term forecasts. However, results depend heavily on stock
   volatility, data volume, and the forecast horizon.
"""
import json
import logging
from pathlib import Path

import numpy as np

import config
from src.utils import ensure_dirs, validate_ticker, save_json
from src import instruments

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------

def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean Absolute Error.

    Args:
        actual:    Array of true values.
        predicted: Array of predicted values.

    Returns:
        MAE as a float, rounded to 4 decimal places.
    """
    actual    = np.asarray(actual,    dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    return float(round(np.mean(np.abs(actual - predicted)), 4))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Root Mean Squared Error.

    Args:
        actual:    Array of true values.
        predicted: Array of predicted values.

    Returns:
        RMSE as a float, rounded to 4 decimal places.
    """
    actual    = np.asarray(actual,    dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    return float(round(np.sqrt(np.mean((actual - predicted) ** 2)), 4))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean Absolute Percentage Error.

    Zero actual values are excluded to avoid division-by-zero.

    Args:
        actual:    Array of true values.
        predicted: Array of predicted values.

    Returns:
        MAPE as a float (percentage), rounded to 4 decimal places.
        Returns 0.0 if all actual values are zero (edge case).
    """
    actual    = np.asarray(actual,    dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    mask = actual != 0
    if not mask.any():
        return 0.0
    return float(round(
        np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100,
        4,
    ))


# ---------------------------------------------------------------------------
# Evaluation bundle
# ---------------------------------------------------------------------------

def evaluate_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    """
    Compute MAE, RMSE, and MAPE for a set of predictions.

    Args:
        actual:    1-D array of true prices (INR).
        predicted: 1-D array of predicted prices (INR).

    Returns:
        dict with keys: mae, rmse, mape
    """
    return {
        "mae":  mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
    }


# ---------------------------------------------------------------------------
# Naive baseline
# ---------------------------------------------------------------------------

def naive_baseline_predictions(
    train_close_series: np.ndarray,
    test_close_series: np.ndarray,
) -> np.ndarray:
    """
    Generate naive last-observation baseline predictions for the test set.

    Prediction rule: predicted_t = actual_{t-1}
    Seed: last training price (for the very first test prediction).

    Args:
        train_close_series: Close prices from the training period.
        test_close_series:  Close prices from the test period.

    Returns:
        np.ndarray of predicted prices, same length as test_close_series.
    """
    seed  = float(train_close_series[-1])
    preds = [seed] + list(test_close_series[:-1])
    return np.array(preds, dtype=np.float64)


# ---------------------------------------------------------------------------
# Full per-ticker evaluation
# ---------------------------------------------------------------------------

def evaluate_stock(
    ticker: str,
    access_token: str | None = None,
    auto_train: bool = False,
) -> dict:
    """
    End-to-end evaluation for *ticker*:
        1. Load processed data.
        2. Load trained LSTM model (or train if *auto_train=True*).
        3. Predict on test set using the persisted scaler when available.
        4. Compute LSTM metrics and naive baseline metrics.
        5. Save JSON results.

    Args:
        ticker:       e.g. 'RELIANCE'.
        access_token: Not used here (data already on disk). Kept for API consistency.
        auto_train:   When True, train a model if none exists yet.

    Returns:
        dict with keys:
            ticker, company, n_train, n_test,
            lstm  → {mae, rmse, mape},
            baseline → {mae, rmse, mape},
            test_dates, actual_prices, lstm_predictions, baseline_predictions
    """
    from src.preprocessing import load_processed, prepare_lstm_data, load_scaler
    from src.lstm_model import (
        build_model, train_model, load_model, model_exists,
    )

    ticker = validate_ticker(ticker)
    ensure_dirs()

    # Load and prepare data
    df_processed = load_processed(ticker)
    data = prepare_lstm_data(df_processed)
    scaler = data["scaler"]

    # Load existing model (never silently train during a GET request)
    if model_exists(ticker):
        logger.info("Loading existing model for %s", ticker)
        model = load_model(ticker)
        try:
            scaler = load_scaler(ticker)
        except FileNotFoundError:
            logger.warning("Persisted scaler missing for %s; using freshly fitted scaler.", ticker)
    elif auto_train:
        logger.info("No saved model found — training now for %s", ticker)
        model = build_model()
        train_model(model, data["X_train"], data["y_train"])
    else:
        raise FileNotFoundError(
            f"No trained model found for '{ticker}'. Train the model first."
        )

    # Re-scale test sequences with the exact scaler used by the loaded model
    train_close = data["train_df"]["Close"].values.reshape(-1, 1)
    test_close = data["test_df"]["Close"].values.reshape(-1, 1)
    scaled_train = scaler.transform(train_close).flatten()
    scaled_test = scaler.transform(test_close).flatten()
    from src.preprocessing import create_sequences
    import numpy as _np
    X_test, y_test = create_sequences(
        _np.concatenate([scaled_train[-config.LSTM_LOOKBACK:], scaled_test]),
        config.LSTM_LOOKBACK,
    )

    # Predict on test sequences
    pred_scaled = model.predict(X_test, verbose=0).flatten()
    pred_inr    = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    actual_inr  = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    test_df = data["test_df"]
    test_dates = test_df["Date"].dt.strftime("%Y-%m-%d").tolist()
    n = len(actual_inr)
    if len(test_dates) > n:
        test_dates = test_dates[-n:]

    # Naive baseline: last train value extended
    train_df   = data["train_df"]
    baseline   = naive_baseline_predictions(
        train_df["Close"].values,
        actual_inr,
    )

    lstm_metrics     = evaluate_predictions(actual_inr, pred_inr)
    baseline_metrics = evaluate_predictions(actual_inr, baseline)

    result = {
        "ticker":       ticker,
        "company":      instruments.name_of(ticker),
        "n_train":      data["n_train"],
        "n_test":       data["n_test"],
        "lstm":         lstm_metrics,
        "baseline":     baseline_metrics,
        "test_dates":          test_dates,
        "actual_prices":       [round(float(v), 2) for v in actual_inr],
        "lstm_predictions":    [round(float(v), 2) for v in pred_inr],
        "baseline_predictions":[round(float(v), 2) for v in baseline],
    }

    # Persist
    out_path = config.RESULTS_DIR / f"{ticker}_evaluation.json"
    save_json(result, out_path)
    logger.info(
        "Evaluation for %s: LSTM MAE=%.2f RMSE=%.2f MAPE=%.2f%% | "
        "Baseline MAE=%.2f RMSE=%.2f MAPE=%.2f%%",
        ticker,
        lstm_metrics["mae"], lstm_metrics["rmse"], lstm_metrics["mape"],
        baseline_metrics["mae"], baseline_metrics["rmse"], baseline_metrics["mape"],
    )
    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    tickers = instruments.default_symbols()
    for tk in tickers:
        try:
            res = evaluate_stock(tk, auto_train=True)
            print(
                f"\n{tk} ({res['company']})\n"
                f"  LSTM:     MAE={res['lstm']['mae']:.2f}  "
                f"RMSE={res['lstm']['rmse']:.2f}  "
                f"MAPE={res['lstm']['mape']:.2f}%\n"
                f"  Baseline: MAE={res['baseline']['mae']:.2f}  "
                f"RMSE={res['baseline']['rmse']:.2f}  "
                f"MAPE={res['baseline']['mape']:.2f}%"
            )
        except Exception as exc:
            print(f"{tk}: FAILED — {exc}")
    sys.exit(0)
