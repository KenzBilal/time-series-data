"""
Flask web application - Stock Market Time Series Forecasting dashboard
=====================================================================
The deployment layer of the project (Objective 5). It wires the REAL
pipeline (collection -> preprocessing -> Prophet -> evaluation) to an HTTP
interface: the user picks a stock and a horizon, the server trains Prophet
on genuine Yahoo Finance history, and the browser renders interactive
Plotly charts of history, forecast, uncertainty bands, and evaluation.

No dummy predictions exist anywhere in this file - every number served by
/api/analyze was computed by src.forecasting and src.evaluation at request
time (then cached in memory so Prophet is not retrained on every page view).

Routes:
    GET  /                     landing page
    GET  /dashboard            the interactive dashboard
    GET  /api/stocks           list of supported NSE stocks (JSON)
    GET  /api/analyze?ticker=&days=   full analysis payload (JSON)

Run:  python app.py   (then open http://127.0.0.1:5000)
"""
import logging

import pandas as pd
from flask import Flask, jsonify, render_template, request

import config
from src import evaluation, exploratory_analysis, forecasting, preprocessing
from src.data_collection import DataCollectionError, fetch_stock_data, save_raw
from src.utils import InvalidTickerError, ensure_dirs, validate_ticker

logging.basicConfig(level=logging.INFO,
                    format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
ensure_dirs()

# --------------------------------------------------------------------------
# In-memory analysis cache: Prophet needs ~1-2 s per stock, which is fine
# once, but not on every browser refresh. Keyed by (ticker, horizon).
# --------------------------------------------------------------------------
_CACHE: dict = {}
HISTORY_POINTS = 180          # chart window: last 180 trading days shown
MAX_HORIZON = 365             # refuse absurd horizons (days)


def clear_cache() -> None:
    """Drop every cached analysis (used by tests and by 'Refresh data')."""
    _CACHE.clear()


def ensure_stock_data(ticker: str) -> str:
    """Guarantee processed (ds, y) data exists for *ticker*.

    Resolution order - cheapest source first:
        1. already-processed CSV  -> "processed"
        2. raw CSV on disk        -> run preprocessing      -> "raw"
        3. nothing on disk        -> download from Yahoo    -> "yahoo"

    Returns:
        Which source ultimately provided the data.

    Raises:
        DataCollectionError: Yahoo failed or returned nothing usable.
        PreprocessingError: data exists but is unusable (too short).
    """
    processed_ok = (config.DATA_PROCESSED_DIR / f"{ticker}_prophet.csv").exists()
    if processed_ok:
        return "processed"

    raw_ok = (config.DATA_RAW_DIR / f"{ticker}.csv").exists()
    if not raw_ok:
        # Objective 1 in action: fetch FRESH genuine data from Yahoo Finance.
        df = fetch_stock_data(ticker, period=config.DEFAULT_PERIOD)
        save_raw(df, ticker)

    preprocessing.preprocess_stock(ticker)     # Objective 2
    return "raw" if raw_ok else "yahoo"


def analyze_stock(ticker: str, days: int) -> dict:
    """Run the complete pipeline for one stock and return the API payload.

    Steps (each maps to one project objective):
        ensure_stock_data  -> Objectives 1+2 (collect + preprocess)
        descriptive_stats  -> Objective 3    (EDA)
        forecast_for_ticker-> Objective 4    (Prophet, retrained on all data)
        evaluate_stock     -> Objective 5    (MAE/RMSE/MAPE vs naive baseline)

    Returns a JSON-serialisable dict; the payload clearly separates
    HISTORICAL OBSERVATIONS from FUTURE FORECASTS.
    """
    key = (ticker, days)
    if key in _CACHE:
        return _CACHE[key]

    source = ensure_stock_data(ticker)
    prophet_df = preprocessing.load_prophet(ticker)

    # --- Objective 3: descriptive statistics of the traded history --------
    clean = pd.read_csv(config.DATA_PROCESSED_DIR / f"{ticker}.csv",
                        parse_dates=["Date"])
    stats = exploratory_analysis.descriptive_stats(clean)

    # --- Objective 4: retrain Prophet on ALL current data, forecast ahead --
    fc = forecasting.forecast_for_ticker(ticker, periods=days,
                                         df_prophet=prophet_df, persist=True)
    forecast_df = fc["forecast"]
    future = forecasting.future_only(forecast_df)

    # --- Objective 5: honest evaluation on a chronological hold-out -------
    ev = evaluation.evaluate_stock(ticker)

    # --- Assemble payload --------------------------------------------------
    history = [
        {"ds": str(row.ds.date()), "y": round(float(row.y), 2)}
        for row in prophet_df.tail(HISTORY_POINTS).itertuples()
    ]
    forecast_rows = [
        {"ds": str(row.ds.date()),
         "yhat": round(float(row.yhat), 2),
         "yhat_lower": round(float(row.yhat_lower), 2),
         "yhat_upper": round(float(row.yhat_upper), 2)}
        for row in future.itertuples()
    ]

    last_close = float(prophet_df["y"].iloc[-1])
    last_row = future.iloc[-1]
    prediction = {
        "horizon_days": days,
        "last_close": round(last_close, 2),
        "last_yhat": round(float(last_row["yhat"]), 2),
        "last_yhat_lower": round(float(last_row["yhat_lower"]), 2),
        "last_yhat_upper": round(float(last_row["yhat_upper"]), 2),
        "first_date": str(future["ds"].iloc[0].date()),
        "last_date": str(future["ds"].iloc[-1].date()),
        "change_pct": round((float(last_row["yhat"]) / last_close - 1) * 100, 2),
        "direction": "up" if float(last_row["yhat"]) >= last_close else "down",
    }

    comparison = [
        {"ds": str(row.ds.date()),
         "actual": round(float(row.y), 2),
         "predicted": round(float(row.yhat), 2),
         "baseline": round(float(row.baseline), 2)}
        for row in ev["comparison"].itertuples()
    ]

    payload = {
        "ticker": ticker,
        "company": config.STOCKS[ticker],
        "data_source": source,
        "history": history,
        "forecast": forecast_rows,
        "prediction": prediction,
        "stats": stats,
        "comparison": comparison,
        "metrics": {
            "prophet": ev["prophet_metrics"],
            "baseline": ev["baseline_metrics"],
            "prophet_beats_baseline": ev["prophet_beats_baseline"],
            "n_train": ev["n_train"],
            "n_test": ev["n_test"],
            "n_scored_days": ev["n_scored_days"],
        },
        "disclaimer": (
            "Educational project. Forecasts are statistical extrapolations of "
            "past prices, NOT investment advice. Markets can move on news, "
            "policy and sentiment that no price-history model can see."
        ),
    }
    _CACHE[key] = payload
    return payload


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    """Landing page: project intro + the five NSE stocks."""
    stocks = [{"symbol": s, "name": n} for s, n in config.STOCKS.items()]
    return render_template("index.html", stocks=stocks)


@app.route("/dashboard")
def dashboard():
    """Interactive dashboard; ?ticker= pre-selects a stock."""
    stocks = [{"symbol": s, "name": n} for s, n in config.STOCKS.items()]
    preselect = request.args.get("ticker", "")
    if preselect:
        try:
            preselect = validate_ticker(preselect)
        except InvalidTickerError:
            preselect = ""
    return render_template("dashboard.html", stocks=stocks,
                           preselect=preselect, horizons=config.FORECAST_HORIZONS)


@app.route("/api/stocks")
def api_stocks():
    """JSON list of supported stocks for the dropdown."""
    return jsonify({
        "stocks": [{"symbol": s, "name": n} for s, n in config.STOCKS.items()],
        "horizons": config.FORECAST_HORIZONS,
    })


@app.route("/api/analyze")
def api_analyze():
    """Run the full pipeline for ?ticker=...&days=... and return JSON.

    Error contract (the JS frontend branches on these):
        400 - bad ticker / bad or out-of-range horizon  -> {"error": ...}
        502 - Yahoo Finance or pipeline failure         -> {"error": ...}
        200 - success                                   -> full payload
    """
    ticker_raw = request.args.get("ticker", "")
    days_raw = request.args.get("days", "30")

    try:
        ticker = validate_ticker(ticker_raw)
    except InvalidTickerError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        days = int(days_raw)
    except (TypeError, ValueError):
        return jsonify({"error": f"days must be an integer, got {days_raw!r}"}), 400
    if not 1 <= days <= MAX_HORIZON:
        return jsonify({"error": f"days must be between 1 and {MAX_HORIZON}"}), 400

    try:
        payload = analyze_stock(ticker, days)
    except DataCollectionError as exc:
        logger.error("Data failure for %s: %s", ticker, exc)
        return jsonify({"error": str(exc)}), 502
    except FileNotFoundError as exc:
        logger.error("Missing data for %s: %s", ticker, exc)
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:
        logger.exception("Analysis failed for %s", ticker)
        return jsonify({"error": f"Analysis failed: {exc}"}), 500

    return jsonify(payload)


@app.errorhandler(404)
def page_not_found(_err):
    """Friendly dark-themed 404 for browser pages; JSON for API paths."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "Unknown API endpoint"}), 404
    return render_template("error.html", code=404,
                           message="Page not found."), 404


@app.errorhandler(500)
def internal_error(_err):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error"}), 500
    return render_template("error.html", code=500,
                           message="Something broke on the server."), 500


if __name__ == "__main__":
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT,
            debug=config.FLASK_DEBUG)
