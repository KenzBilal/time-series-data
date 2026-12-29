"""
Module 4 — KERAS LSTM TIME SERIES FORECASTING MODEL
====================================================
Objective 4: Implement, train, and deploy a Keras LSTM neural network
to forecast future NSE stock closing prices.

--- What is an LSTM? ---
Long Short-Term Memory (LSTM) is a specialised Recurrent Neural Network (RNN)
architecture designed to learn long-range temporal dependencies.

Vanilla RNNs suffer from the "vanishing gradient problem" — gradients shrink
exponentially as they propagate backward through time, preventing the network
from learning patterns spanning many time steps.

LSTMs solve this with four gating mechanisms sharing the same memory (cell state):

    Forget Gate  : σ(W_f · [h_t-1, x_t] + b_f)
                   Decides WHAT fraction of old memory to discard.

    Input Gate   : σ(W_i · [h_t-1, x_t] + b_i)
                   Decides WHAT new information to write to memory.

    Cell Update  : tanh(W_c · [h_t-1, x_t] + b_c)
                   Candidate new memory to potentially write.

    Output Gate  : σ(W_o · [h_t-1, x_t] + b_o)
                   Decides WHAT part of memory to expose as output h_t.

The cell state c_t flows through time with only multiplicative interactions
(no weight matrices applied directly), preserving gradients over long sequences.

--- Model Architecture ---

    Input  → (batch, 60, 1)                     60 days of scaled Close
    LSTM   → 64 units, return_sequences=True     learns temporal features
    Dropout→ 0.2                                 prevents overfitting
    LSTM   → 32 units, return_sequences=False    condenses temporal features
    Dropout→ 0.2
    Dense  → 16 units, activation='relu'         non-linear combination
    Dense  → 1 unit                              predicted scaled Close

Compiled with Adam optimiser and MSE loss.

--- Why Two LSTM Layers? ---
The first LSTM (return_sequences=True) passes its entire hidden state
sequence to the second LSTM. This allows the second layer to learn
higher-level temporal abstractions on top of the first layer's features.

--- Recursive Multi-Step Forecasting ---
To predict N days into the future:
    Seed:    last 60 known scaled Close prices
    Step 1:  predict next day   → append to window, drop oldest
    Step 2:  predict the next   → append, drop oldest
    ...repeat N times

Limitation: prediction errors accumulate with each recursive step.
The 60-day forecast is less reliable than the 7-day forecast.

--- Viva Questions ---
Q: What is the vanishing gradient problem in RNNs?
A: During Backpropagation Through Time (BPTT), gradients are multiplied by
   weight matrices at every time step. For long sequences, this causes
   gradients to shrink exponentially (vanish), preventing earlier time steps
   from contributing to learning. LSTM's gating mechanism maintains stable
   gradients by allowing the cell state to pass through time unchanged.

Q: What does return_sequences=True mean?
A: When True, the LSTM outputs a hidden state for EVERY input time step
   (shape: batch × timesteps × units). When False, it outputs only the
   FINAL hidden state (batch × units). We use True for the first layer
   so the second LSTM can receive a sequence, and False for the second.

Q: What is EarlyStopping?
A: A Keras callback that monitors a metric (val_loss) and stops training
   when it stops improving for 'patience' consecutive epochs. restore_best_weights=True
   rolls back to the epoch with the best val_loss.

Q: What is Dropout?
A: Randomly zeroes a fraction of neuron outputs during each training step.
   This prevents the network from memorising specific training samples
   (overfitting) by forcing redundant representations to be learned.

Q: What is the Adam optimiser?
A: Adaptive Moment Estimation. Adapts learning rates for each parameter
   using estimates of first moment (mean) and second moment (variance) of
   gradients. It combines the benefits of AdaGrad and RMSProp.
"""
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from src.utils import ensure_dirs

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class LSTMModelError(RuntimeError):
    """Raised when LSTM build, training, or prediction fails."""


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_model(
    lookback: int = config.LSTM_LOOKBACK,
    features: int = 1,
):
    """
    Build and compile the Keras LSTM model.

    TensorFlow is imported lazily (inside this function) so that modules
    that only need preprocessing don't pay the TF startup cost.

    Architecture:
        LSTM(64, return_sequences=True) → Dropout(0.2)
        LSTM(32)                        → Dropout(0.2)
        Dense(16, relu) → Dense(1)

    Args:
        lookback:  Input sequence length (default 60).
        features:  Number of input features (default 1 — univariate Close).

    Returns:
        Compiled keras.Sequential model.
    """
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise LSTMModelError(
            "TensorFlow is not installed. Run: uv pip install tensorflow"
        ) from exc

    model = keras.Sequential([
        layers.Input(shape=(lookback, features), name="input"),
        layers.LSTM(64, return_sequences=True, name="lstm_1"),
        layers.Dropout(0.2, name="dropout_1"),
        layers.LSTM(32, return_sequences=False, name="lstm_2"),
        layers.Dropout(0.2, name="dropout_2"),
        layers.Dense(16, activation="relu", name="dense_1"),
        layers.Dense(1, name="output"),
    ], name="lstm_stock_forecaster")

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"],
    )
    logger.info(
        "Built LSTM model: %d parameters",
        model.count_params(),
    )
    return model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = config.LSTM_EPOCHS,
    batch_size: int = config.LSTM_BATCH_SIZE,
    validation_split: float = config.LSTM_VALIDATION_SPLIT,
    patience: int = config.LSTM_PATIENCE,
) -> dict:
    """
    Train the LSTM model on the prepared sequences.

    Training strategy:
        - Adam optimiser with MSE loss
        - 10% of training data used for validation
        - EarlyStopping monitors val_loss with 10-epoch patience
        - Best weights are restored automatically

    Args:
        model:            Compiled Keras model from build_model().
        X_train:          Training sequences (N, lookback, 1).
        y_train:          Training targets  (N,).
        epochs:           Maximum training epochs.
        batch_size:       Mini-batch size.
        validation_split: Fraction of X_train used for validation.
        patience:         EarlyStopping patience epochs.

    Returns:
        dict with keys:
            model    — trained model (same object, mutated in-place)
            history  — dict of loss arrays keyed by metric name
            epochs_run  — number of epochs actually run
            best_val_loss — best validation loss achieved
    """
    try:
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError as exc:
        raise LSTMModelError("TensorFlow import failed.") from exc

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        )
    ]

    logger.info(
        "Training LSTM: X_train=%s, epochs=%d, batch=%d, val_split=%.0f%%",
        X_train.shape, epochs, batch_size, validation_split * 100,
    )

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1,
        shuffle=False,   # NEVER shuffle time-series sequences
    )

    epochs_run = len(history.history["loss"])
    best_val_loss = min(history.history.get("val_loss", [float("inf")]))

    logger.info(
        "Training complete: %d epochs, best val_loss=%.6f",
        epochs_run, best_val_loss,
    )

    return {
        "model":         model,
        "history":       {k: [float(v) for v in vals]
                          for k, vals in history.history.items()},
        "epochs_run":    epochs_run,
        "best_val_loss": float(best_val_loss),
    }


# ---------------------------------------------------------------------------
# Future forecasting (recursive multi-step)
# ---------------------------------------------------------------------------

def generate_future_forecast(
    model,
    scaler,
    last_window: np.ndarray,
    periods: int,
    last_date: pd.Timestamp,
) -> dict:
    """
    Recursively forecast *periods* future trading sessions.

    Recursive strategy (also called "direct multi-step with feedback"):
        - Seed the LSTM with the last *lookback* known scaled Close prices.
        - Predict one step → append prediction → drop oldest → repeat.
        - Inverse-transform the scaled predictions back to INR.

    Limitation:
        Each prediction is based partly on previous predictions, so errors
        accumulate. The 60-day forecast carries much more uncertainty than
        the 7-day forecast.

    Args:
        model:       Trained Keras LSTM model.
        scaler:      Fitted MinMaxScaler for inverse-transforming predictions.
        last_window: np.ndarray of shape (lookback, 1) — last known scaled values.
        periods:     Number of future trading days to forecast.
        last_date:   The most recent known date (pd.Timestamp).

    Returns:
        dict with keys:
            dates        — list of date strings 'YYYY-MM-DD' (business days)
            predictions  — list of floats in INR (inverse-scaled)
    """
    window = last_window.copy().flatten()   # shape (lookback,)
    predictions_scaled = []

    for _ in range(periods):
        x = window.reshape(1, len(window), 1)   # (1, lookback, 1)
        pred_scaled = model.predict(x, verbose=0)[0, 0]
        predictions_scaled.append(float(pred_scaled))
        # Slide window: drop oldest, append prediction
        window = np.append(window[1:], pred_scaled)

    # Inverse-transform to actual INR prices
    predictions_inr = scaler.inverse_transform(
        np.array(predictions_scaled).reshape(-1, 1)
    ).flatten().tolist()

    # Generate business-day dates starting the day after last_date
    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1),
        periods=periods,
    )
    date_strings = [d.strftime("%Y-%m-%d") for d in future_dates]

    return {
        "dates":       date_strings,
        "predictions": [round(p, 2) for p in predictions_inr],
    }


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def save_model(model, ticker: str) -> Path:
    """Atomically save the Keras model to models/{ticker}_lstm.keras."""
    ensure_dirs()
    path = config.MODELS_DIR / f"{ticker}_lstm.keras"
    tmp_path = config.MODELS_DIR / f".{ticker}_lstm.tmp.keras"
    try:
        model.save(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    logger.info("Saved LSTM model for %s → %s", ticker, path)
    return path


def load_model(ticker: str):
    """
    Load and return the saved Keras model for *ticker*.

    Raises:
        FileNotFoundError: If the model file does not exist.
        LSTMModelError:    If the file is empty/corrupted or TensorFlow cannot load it.
    """
    path = config.MODELS_DIR / f"{ticker}_lstm.keras"
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found for '{ticker}' at {path}. "
            "Train the model first via /api/train."
        )
    if path.stat().st_size == 0:
        raise LSTMModelError(
            f"Saved model file for '{ticker}' is empty (0 bytes). "
            "Retrain the model via /api/train."
        )
    try:
        from tensorflow import keras
        model = keras.models.load_model(path)
        logger.info("Loaded LSTM model for %s from %s", ticker, path)
        return model
    except Exception as exc:
        raise LSTMModelError(f"Failed to load model for {ticker}: {exc}") from exc


def model_exists(ticker: str) -> bool:
    """Return True if a non-empty trained model file exists for *ticker*."""
    path = config.MODELS_DIR / f"{ticker}_lstm.keras"
    return path.exists() and path.stat().st_size > 0


# ---------------------------------------------------------------------------
# End-to-end training pipeline
# ---------------------------------------------------------------------------

def run_full_training(
    ticker: str,
    df_processed: pd.DataFrame | None = None,
) -> dict:
    """
    Complete Objective-4 pipeline for one ticker:
        Load processed data → Build LSTM → Train → Evaluate on test set →
        Save model + scaler → Save training history JSON.

    Args:
        ticker:       e.g. 'RELIANCE'.
        df_processed: Optional pre-loaded DataFrame (skips disk load if provided).

    Returns:
        dict with keys:
            ticker, n_train, n_test, epochs_run, best_val_loss,
            test_mae, test_rmse, test_mape,
            model_path, scaler_path, history_path, history
    """
    from src.preprocessing import (
        load_processed, prepare_lstm_data, save_scaler,
    )
    from src.evaluation import evaluate_predictions
    from src.utils import save_json

    # Load processed data
    if df_processed is None:
        df_processed = load_processed(ticker)

    data = prepare_lstm_data(df_processed)

    # Build and train
    model = build_model(lookback=config.LSTM_LOOKBACK)
    train_result = train_model(
        model,
        data["X_train"],
        data["y_train"],
    )
    model = train_result["model"]

    # Evaluate on held-out test sequences
    pred_scaled = model.predict(data["X_test"], verbose=0).flatten()
    scaler = data["scaler"]
    pred_inr   = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    actual_inr = scaler.inverse_transform(
        data["y_test"].reshape(-1, 1)
    ).flatten()

    metrics = evaluate_predictions(actual_inr, pred_inr)

    # Persist model + scaler
    model_path  = save_model(model, ticker)
    scaler_path = save_scaler(scaler, ticker)

    # Save training history
    ensure_dirs()
    history_path = config.RESULTS_DIR / f"{ticker}_training_history.json"
    history_data = {
        "ticker":       ticker,
        "epochs_run":   train_result["epochs_run"],
        "best_val_loss":train_result["best_val_loss"],
        "history":      train_result["history"],
        "test_metrics": metrics,
    }
    save_json(history_data, history_path)

    result = {
        "ticker":        ticker,
        "n_train":       data["n_train"],
        "n_test":        data["n_test"],
        "epochs_run":    train_result["epochs_run"],
        "best_val_loss": train_result["best_val_loss"],
        "test_mae":      metrics["mae"],
        "test_rmse":     metrics["rmse"],
        "test_mape":     metrics["mape"],
        "model_path":    str(model_path),
        "scaler_path":   str(scaler_path),
        "history_path":  str(history_path),
        "history":       train_result["history"],
    }
    logger.info(
        "Training complete for %s: MAE=%.2f RMSE=%.2f MAPE=%.2f%%",
        ticker, metrics["mae"], metrics["rmse"], metrics["mape"],
    )
    return result
