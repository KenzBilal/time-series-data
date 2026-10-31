"""
Module 4 - TIME SERIES FORECASTING (Facebook Prophet)
=====================================================
Trains Prophet on the cleaned (ds, y) history and predicts future closing
prices with uncertainty intervals.

How Prophet works in one paragraph: it fits three components additively -
y(t) = trend(t) + seasonality(t) + holiday(t) + noise. The TREND is a
piecewise-linear (or logistic) curve that can change slope at "changepoints";
SEASONALITY captures repeating weekly/yearly cycles with Fourier series;
and Prophet returns not one line but THREE: yhat (most likely), yhat_lower
and yhat_upper (uncertainty interval, default 95%).

TRADING CALENDAR - read this before trusting any forecast date:
    Stock markets are closed on weekends AND on exchange holidays
    (Diwali, Republic Day, ...). This module generates future dates with a
    BUSINESS-DAY calendar (pandas freq="B"), which correctly removes every
    Saturday and Sunday. It CANNOT know about NSE exchange holidays, so a
    few predicted dates will fall on days when the market is actually shut.
    Those predictions are harmless (the market simply has no print that day)
    but they must not be presented as prices on trading days. A production
    system would inject the official NSE holiday list into Prophet's
    `make_future_dataframe(..., include_history=True)` via a custom
    BusinessDay calendar.

Inputs : data/processed/<TICKER>_prophet.csv  (ds, y)
Outputs: trained model  -> models/<TICKER>.joblib
         forecast table -> reports/results/<TICKER>_forecast_<N>d.csv
         in-memory DataFrame with ds, yhat, yhat_lower, yhat_upper, trend, y
"""
import logging
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
from prophet import Prophet

import config
from src.exploratory_analysis import GREEN, _styled
from src.preprocessing import load_prophet
from src.utils import ensure_dirs, validate_ticker

logger = logging.getLogger(__name__)

# Columns that mark a row as PREDICTION rather than observation.
FORECAST_COLUMNS = ["ds", "yhat", "yhat_lower", "yhat_upper", "trend"]


class ForecastingError(RuntimeError):
    """Raised when Prophet cannot be trained or a forecast cannot be made."""


def train_model(
    df_prophet: pd.DataFrame, settings: dict | None = None
) -> Prophet:
    """Fit Prophet on a (ds, y) frame and return the trained model.

    Args:
        df_prophet: history with exactly the columns ds, y.
        settings:   overrides for config.PROPHET_SETTINGS (e.g. turn yearly
                    seasonality off when history is shorter than 2 years).

    Raises:
        ForecastingError: history shorter than config.MIN_RECORDS, or a
                          Prophet fit failure.
    """
    if len(df_prophet) < config.MIN_RECORDS:
        raise ForecastingError(
            f"History too short to train Prophet: {len(df_prophet)} rows "
            f"< {config.MIN_RECORDS} required."
        )
    params = {**config.PROPHET_SETTINGS, **(settings or {})}
    try:
        model = Prophet(**params)
        model.fit(df_prophet[["ds", "y"]])
    except Exception as exc:
        raise ForecastingError(f"Prophet training failed: {exc}") from exc
    return model


def future_dataframe(
    df_prophet: pd.DataFrame, periods: int, freq: str = "B"
) -> pd.DataFrame:
    """History dates + *periods* FUTURE dates on the given calendar.

    Default freq="B" = business days: weekend dates are never generated
    because markets do not trade on them. See the trading-calendar note in
    the module docstring for the exchange-holiday limitation.
    """
    if periods < 1:
        raise ForecastingError(f"periods must be >= 1, got {periods}")
    last = df_prophet["ds"].max()
    future_dates = pd.date_range(start=last + pd.Timedelta(days=1),
                                 periods=periods, freq=freq)
    return pd.concat(
        [df_prophet[["ds"]].copy(), pd.DataFrame({"ds": future_dates})],
        ignore_index=True,
    )


def generate_forecast(
    model: Prophet, df_prophet: pd.DataFrame, periods: int, freq: str = "B"
) -> pd.DataFrame:
    """Predict history + future and return the combined forecast table.

    Rows where `y` is NOT NaN are back-fitted history; rows where `y` IS NaN
    are the actual future predictions - this is how the dashboard visually
    separates observation from forecast.
    """
    future = future_dataframe(df_prophet, periods, freq=freq)
    forecast = model.predict(future)
    # Keep the real observed price alongside predictions for evaluation.
    forecast = forecast.merge(df_prophet[["ds", "y"]], on="ds", how="left")
    forecast.sort_values("ds", inplace=True)
    forecast.reset_index(drop=True, inplace=True)
    return forecast


def future_only(forecast: pd.DataFrame) -> pd.DataFrame:
    """Slice the forecast table down to the genuine future predictions."""
    return forecast[forecast["y"].isna()].copy()


def save_model(model: Prophet, ticker: str) -> Path:
    """Persist a trained Prophet model with joblib to models/<TICKER>.joblib."""
    ticker = validate_ticker(ticker)
    ensure_dirs()
    path = config.MODELS_DIR / f"{ticker}.joblib"
    joblib.dump(model, path)
    logger.info("Saved Prophet model -> %s", path)
    return path


def load_model(ticker: str) -> Prophet:
    """Load a previously trained model (avoids retraining on every request)."""
    ticker = validate_ticker(ticker)
    path = config.MODELS_DIR / f"{ticker}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"No saved model for {ticker} ({path}). Train one first."
        )
    return joblib.load(path)


def forecast_for_ticker(
    ticker: str,
    periods: int = 30,
    settings: dict | None = None,
    df_prophet: pd.DataFrame | None = None,
    persist: bool = True,
) -> dict:
    """End-to-end Objective-4 pipeline for one stock.

    Loads processed history, trains Prophet, forecasts *periods* business
    days ahead, saves the model + forecast CSV, and returns everything the
    caller (CLI or Flask) needs. Training from scratch each call is
    deliberate "retraining": new data -> new model.

    Args:
        persist: write the trained model + forecast CSV to disk. Evaluation
                 passes False so a train-only model never overwrites the
                 production model trained on the full history.

    Returns:
        {"forecast": DataFrame, "future": DataFrame, "model": Prophet,
         "model_path": Path, "forecast_path": Path, "periods": int}
    """
    ticker = validate_ticker(ticker)
    if df_prophet is None:
        df_prophet = load_prophet(ticker)      # FileNotFoundError if absent

    model = train_model(df_prophet, settings=settings)
    forecast = generate_forecast(model, df_prophet, periods)

    ensure_dirs()
    model_path = config.MODELS_DIR / f"{ticker}.joblib"
    forecast_path = config.RESULTS_DIR / f"{ticker}_forecast_{periods}d.csv"
    if persist:
        model_path = save_model(model, ticker)
        forecast.to_csv(forecast_path, index=False)

    logger.info(
        "%s: forecast %d business days, last yhat=%.2f",
        ticker, periods, float(future_only(forecast)["yhat"].iloc[-1]),
    )
    return {
        "forecast": forecast,
        "future": future_only(forecast),
        "model": model,
        "model_path": model_path,
        "forecast_path": forecast_path,
        "periods": periods,
    }


def forecast_figure(forecast: pd.DataFrame, ticker: str):
    """Plotly chart: history (solid) vs forecast (dashed) with the 95%
    uncertainty band yhat_lower..yhat_upper shaded."""
    hist = forecast[forecast["y"].notna()]
    fut = future_only(forecast)

    fig = _styled(
        f"{ticker} - Prophet Forecast "
        f"({len(fut)} business days ahead, 95% uncertainty band)"
    )
    fig.add_trace(go.Scatter(
        x=hist["ds"], y=hist["y"], mode="lines",
        line=dict(color=GREEN, width=1.6), name="Historical close",
    ))
    fig.add_trace(go.Scatter(
        x=fut["ds"], y=fut["yhat"], mode="lines+markers",
        line=dict(color="#42a5f5", width=2, dash="dash"),
        name="Forecast (yhat)",
    ))
    fig.add_trace(go.Scatter(
        x=pd.concat([fut["ds"], fut["ds"][::-1]]),
        y=pd.concat([fut["yhat_upper"], fut["yhat_lower"][::-1]]),
        fill="toself", fillcolor="rgba(66,165,245,0.18)",
        line=dict(color="rgba(0,0,0,0)"), name="95% uncertainty interval",
    ))
    return fig


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for tk in config.STOCKS:
        try:
            res = forecast_for_ticker(tk, periods=30)
            last = res["future"].iloc[-1]
            print(f"{tk:<14} 30d ahead: yhat={last['yhat']:.2f} "
                  f"[{last['yhat_lower']:.2f} .. {last['yhat_upper']:.2f}] "
                  f"model={res['model_path'].name}")
        except Exception as exc:
            print(f"{tk:<14} FAILED: {exc}")
