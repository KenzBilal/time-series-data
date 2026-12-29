"""
Flask Web Application — Time Series Data Dashboard
===================================================
Serves the complete NSE stock analysis & LSTM forecasting pipeline through
a dark-themed, user-friendly web interface.

Routes:
    GET    /                          Landing page
    GET    /dashboard                 Main 3-tab dashboard (Opinion | Time Series | History)
    GET    /auth/login                Redirect to Upstox OAuth (with CSRF state)
    GET    /auth/callback             Validate state + exchange OAuth code -> store token
    GET    /auth/logout               Clear session token
    GET    /auth/status               JSON: authentication status
    GET    /api/stocks                JSON: featured stocks + horizons
    GET    /api/search                JSON: search 2,248 NSE equities
    GET    /api/data-status           JSON: per-ticker data/model/close status
    POST   /api/collect               Download Upstox data for ticker + preprocess
    POST   /api/train                 Train LSTM model for ticker
    GET    /api/forecast              Recursive LSTM forecast (+ recent history)
    GET    /api/eda                   Plotly JSON charts (close/ohlcv/ma/returns/eval/loss)
    GET    /api/evaluate              Cached or on-demand metrics (never auto-trains)
    GET    /api/opinion               BUY/SELL/HOLD verdict persisted to SQLite
    GET    /api/history               Stored analyses, newest first
    GET    /api/analysis/<id>         Fetch one stored analysis
    DELETE /api/analysis/<id>         Delete one stored analysis
"""
import hmac
import json
import logging
import secrets
from datetime import datetime

import pandas as pd
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

import config
from src import instruments, opinion, store
from src.data_collection import DataCollectionError, fetch_stock_data, save_raw
from src.evaluation import evaluate_stock
from src.exploratory_analysis import (
    actual_vs_predicted_figure,
    closing_price_figure,
    daily_returns_figure,
    moving_averages_figure,
    ohlcv_figure,
    training_loss_figure,
)
from src.lstm_model import (
    LSTMModelError,
    generate_future_forecast,
    load_model,
    model_exists,
    run_full_training,
)
from src.preprocessing import load_processed, load_scaler, preprocess_stock
from src.upstox_client import (
    UpstoxAuthError,
    exchange_code_for_token,
    get_authorization_url,
)
from src.utils import InvalidTickerError, ensure_dirs, load_json, validate_ticker

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = config.FLASK_SECRET_KEY
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

ensure_dirs()
store.init_db()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_token() -> str | None:
    """Resolve the active Upstox access token (session -> env -> None)."""
    return session.get("access_token") or config.UPSTOX_ACCESS_TOKEN or None


def _featured_stocks() -> list[dict]:
    return [
        {"ticker": t, "company": instruments.name_of(t)}
        for t in instruments.default_symbols()
    ]


def _error(message: str, status: int = 400) -> tuple:
    return jsonify({"success": False, "error": message}), status


def _ok(payload: dict) -> tuple:
    return jsonify({"success": True, **payload}), 200


def _json_body() -> tuple[dict | None, tuple | None]:
    """Parse JSON body safely; return (body, None) or (None, error_response)."""
    if request.content_length and request.content_length > 0:
        body = request.get_json(silent=True)
        if body is None or not isinstance(body, dict):
            return None, _error("Invalid JSON request body.", 400)
        return body, None
    return {}, None


def _load_eval_payload(ticker: str) -> dict | None:
    """Load Gen-2 evaluation JSON if present and shaped properly."""
    result_path = config.RESULTS_DIR / f"{ticker}_evaluation.json"
    if not result_path.exists():
        return None
    try:
        cached = load_json(result_path)
        if isinstance(cached, dict) and "lstm" in cached and "baseline" in cached:
            return cached
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Landing page — project overview and featured stock cards."""
    return render_template(
        "index.html",
        stocks=_featured_stocks(),
        authenticated=bool(_get_token()),
    )


@app.route("/dashboard")
def dashboard():
    """Main 3-tab dashboard."""
    default_sym = instruments.default_symbols()[0]
    raw_ticker = (request.args.get("ticker") or default_sym).strip().upper()
    ticker = raw_ticker if instruments.resolve(raw_ticker) else default_sym
    return render_template(
        "dashboard.html",
        stocks=_featured_stocks(),
        selected_ticker=ticker,
        selected_name=instruments.name_of(ticker),
        horizons=config.FORECAST_HORIZONS,
        authenticated=bool(_get_token()),
    )


# ---------------------------------------------------------------------------
# OAuth routes (CSRF-protected)
# ---------------------------------------------------------------------------

@app.route("/auth/login")
def auth_login():
    """Redirect browser to Upstox OAuth 2.0 authorization page."""
    if not config.UPSTOX_API_KEY:
        return render_template(
            "index.html",
            stocks=_featured_stocks(),
            authenticated=bool(_get_token()),
            error=(
                "UPSTOX_API_KEY is not configured. "
                "Add it to your .env file and restart the app."
            ),
        ), 400
    state = secrets.token_urlsafe(32)
    session["oauth_state"] = state
    url = get_authorization_url(state=state)
    logger.info("Redirecting to Upstox OAuth login page.")
    return redirect(url)


@app.route("/auth/callback")
def auth_callback():
    """OAuth 2.0 callback: verify CSRF state and exchange auth code for token."""
    code = request.args.get("code")
    error = request.args.get("error")
    returned_state = request.args.get("state", "")
    expected_state = session.pop("oauth_state", "")

    if error:
        logger.warning("OAuth callback received error: %s", error)
        return redirect(url_for("dashboard") + "?auth_error=1")

    if not expected_state or not hmac.compare_digest(returned_state, expected_state):
        logger.warning("OAuth callback rejected: missing or mismatched state parameter.")
        return redirect(url_for("dashboard") + "?auth_error=csrf")

    if not code:
        return redirect(url_for("dashboard") + "?auth_error=2")

    try:
        token = exchange_code_for_token(code)
        session["access_token"] = token
        logger.info("User authenticated via OAuth — token stored in session.")
        return redirect(url_for("dashboard") + "?auth_success=1")
    except UpstoxAuthError as exc:
        logger.error("OAuth token exchange failed: %s", exc)
        return redirect(url_for("dashboard") + "?auth_error=3")


@app.route("/auth/logout")
def auth_logout():
    """Clear the stored access token from the session."""
    session.pop("access_token", None)
    session.pop("oauth_state", None)
    logger.info("User logged out — session token cleared.")
    return redirect(url_for("index"))


@app.route("/auth/status")
def auth_status():
    """JSON: whether a token is configured."""
    has_session_token = bool(session.get("access_token"))
    has_env_token = bool(config.UPSTOX_ACCESS_TOKEN)
    return jsonify({
        "authenticated": has_session_token or has_env_token,
        "has_session_token": has_session_token,
        "has_env_token": has_env_token,
        "api_key_set": bool(config.UPSTOX_API_KEY),
        "redirect_uri": config.UPSTOX_REDIRECT_URI,
    })


# ---------------------------------------------------------------------------
# API — stocks & status
# ---------------------------------------------------------------------------

@app.route("/api/stocks")
def api_stocks():
    """Return featured stocks and forecast horizon options."""
    return _ok({
        "stocks": _featured_stocks(),
        "horizons": config.FORECAST_HORIZONS,
    })


@app.route("/api/data-status")
def api_data_status():
    """Return data, model, evaluation, and last-close availability for a ticker."""
    ticker = request.args.get("ticker", "RELIANCE")
    try:
        ticker = validate_ticker(ticker)
    except InvalidTickerError as exc:
        return _error(str(exc))

    raw_path = config.DATA_RAW_DIR / f"{ticker}.csv"
    proc_path = config.DATA_PROCESSED_DIR / f"{ticker}.csv"
    history_path = config.RESULTS_DIR / f"{ticker}_training_history.json"

    has_raw_data = raw_path.exists()
    has_proc_data = proc_path.exists()
    has_model = model_exists(ticker)
    has_history = history_path.exists() and history_path.stat().st_size > 0
    has_eval = _load_eval_payload(ticker) is not None

    rows = 0
    last_date = None
    last_close = None

    if has_proc_data:
        try:
            df = pd.read_csv(proc_path, parse_dates=["Date"])
            rows = len(df)
            if rows:
                last_date = df["Date"].iloc[-1].strftime("%Y-%m-%d")
                last_close = round(float(df["Close"].iloc[-1]), 2)
        except Exception:
            pass

    return jsonify({
        "success": True,
        "ticker": ticker,
        "company": instruments.name_of(ticker),
        "has_raw_data": has_raw_data,
        "has_proc_data": has_proc_data,
        "has_model": has_model,
        "has_history": has_history,
        "has_eval": has_eval,
        "rows": rows,
        "last_date": last_date,
        "last_close": last_close,
    })


# ---------------------------------------------------------------------------
# API — data collection
# ---------------------------------------------------------------------------

@app.route("/api/collect", methods=["POST"])
def api_collect():
    """Fetch historical OHLCV data from Upstox API, save raw CSV, and preprocess."""
    body, err = _json_body()
    if err:
        return err

    ticker = body.get("ticker", "RELIANCE")
    from_date = body.get("from_date", config.DEFAULT_FROM_DATE)
    to_date = body.get("to_date", None)
    token = _get_token()

    try:
        ticker = validate_ticker(ticker)
    except InvalidTickerError as exc:
        return _error(str(exc))

    try:
        df = fetch_stock_data(ticker, from_date, to_date, access_token=token)
        path = save_raw(df, ticker)
        preprocess_stock(ticker)
        return _ok({
            "ticker": ticker,
            "company": instruments.name_of(ticker),
            "rows": len(df),
            "path": str(path),
            "last_close": round(float(df["Close"].iloc[-1]), 2),
            "date_range": {
                "from": str(df["Date"].iloc[0].date()),
                "to": str(df["Date"].iloc[-1].date()),
            },
        })
    except DataCollectionError as exc:
        logger.error("Data collection failed for %s: %s", ticker, exc)
        return _error(str(exc), 502)
    except Exception as exc:
        logger.exception("Unexpected error collecting %s", ticker)
        return _error(f"Unexpected error: {exc}", 500)


# ---------------------------------------------------------------------------
# API — LSTM training
# ---------------------------------------------------------------------------

@app.route("/api/train", methods=["POST"])
def api_train():
    """Train the Keras LSTM model for a ticker and refresh its evaluation file."""
    body, err = _json_body()
    if err:
        return err

    ticker = body.get("ticker", "RELIANCE")
    try:
        ticker = validate_ticker(ticker)
    except InvalidTickerError as exc:
        return _error(str(exc))

    proc_path = config.DATA_PROCESSED_DIR / f"{ticker}.csv"
    if not proc_path.exists():
        return _error(
            f"No processed data found for '{ticker}'. Run Collect Data first.",
            409,
        )

    try:
        result = run_full_training(ticker)
        # Keep evaluation JSON in sync with the newly trained model
        try:
            evaluate_stock(ticker, auto_train=False)
        except Exception as eval_exc:
            logger.warning("Post-train evaluation skipped for %s: %s", ticker, eval_exc)
        return _ok(result)
    except LSTMModelError as exc:
        logger.error("LSTM training failed for %s: %s", ticker, exc)
        return _error(str(exc), 500)
    except Exception as exc:
        logger.exception("Unexpected error training %s", ticker)
        return _error(f"Training failed: {exc}", 500)


# ---------------------------------------------------------------------------
# API — LSTM forecast
# ---------------------------------------------------------------------------

@app.route("/api/forecast")
def api_forecast():
    """Generate a recursive LSTM future price forecast using the persisted scaler."""
    ticker = request.args.get("ticker", "RELIANCE")
    raw_days = request.args.get("days", "30")
    try:
        days = int(raw_days)
    except (TypeError, ValueError):
        return _error(f"Invalid 'days' value: {raw_days!r}. Expected an integer.", 400)
    if days < 1:
        return _error(f"'days' must be >= 1, got {days}.", 400)

    try:
        ticker = validate_ticker(ticker)
    except InvalidTickerError as exc:
        return _error(str(exc))

    if days not in config.FORECAST_HORIZONS:
        days = min(config.FORECAST_HORIZONS, key=lambda d: abs(d - days))

    try:
        df_proc = load_processed(ticker)
    except FileNotFoundError:
        return _error(f"No data found for '{ticker}'. Click Collect Data first.", 409)

    if len(df_proc) < config.LSTM_LOOKBACK:
        return _error(
            f"{ticker} has only {len(df_proc)} rows; need at least {config.LSTM_LOOKBACK}.",
            409,
        )

    if not model_exists(ticker):
        return _error(
            f"No trained LSTM model found for '{ticker}'. Click Train LSTM first.",
            409,
        )

    try:
        model = load_model(ticker)
        scaler = load_scaler(ticker)
    except FileNotFoundError as exc:
        return _error(str(exc), 409)
    except LSTMModelError as exc:
        return _error(str(exc), 500)

    # IMPORTANT: always scale the input seed with the exact persisted scaler
    last_window = scaler.transform(
        df_proc["Close"].values[-config.LSTM_LOOKBACK:].reshape(-1, 1)
    )
    last_date = pd.Timestamp(df_proc["Date"].iloc[-1])
    last_close = float(df_proc["Close"].iloc[-1])

    try:
        forecast = generate_future_forecast(
            model, scaler, last_window, days, last_date
        )
    except Exception as exc:
        return _error(f"Forecast generation failed: {exc}", 500)

    final_pred = forecast["predictions"][-1]
    change_pct = round((final_pred - last_close) / last_close * 100, 2)
    direction = "up" if change_pct >= 0 else "down"

    # Provide trailing 120 sessions so the chart shows real context before the forecast
    tail = df_proc.tail(120)
    history = [
        {"date": d.strftime("%Y-%m-%d"), "close": round(float(c), 2)}
        for d, c in zip(pd.to_datetime(tail["Date"]), tail["Close"])
    ]

    return jsonify({
        "success": True,
        "ticker": ticker,
        "company": instruments.name_of(ticker),
        "days": days,
        "last_known_date": last_date.strftime("%Y-%m-%d"),
        "last_known_close": round(last_close, 2),
        "history": history,
        "forecast": [
            {"date": d, "predicted_close": p}
            for d, p in zip(forecast["dates"], forecast["predictions"])
        ],
        "change_pct": change_pct,
        "direction": direction,
        "disclaimer": (
            "LSTM forecasts are based on historical patterns only. "
            "They do not account for news, earnings, or macroeconomic events. "
            "Not financial advice."
        ),
    })


# ---------------------------------------------------------------------------
# API — EDA & evaluation charts
# ---------------------------------------------------------------------------

@app.route("/api/eda")
def api_eda():
    """
    Return Plotly JSON for any dashboard chart tab.

    Supported chart values:
        close | ohlcv | ma (alias: moving_avg) | returns | eval | loss
    """
    ticker = request.args.get("ticker", "RELIANCE")
    chart = (request.args.get("chart") or "close").strip().lower()

    try:
        ticker = validate_ticker(ticker)
    except InvalidTickerError as exc:
        return _error(str(exc))

    valid_charts = {"close", "ohlcv", "ma", "moving_avg", "returns", "eval", "loss"}
    if chart not in valid_charts:
        return _error(
            f"Unknown chart '{chart}'. Expected one of: {sorted(valid_charts)}.",
            400,
        )

    if chart == "eval":
        ev = _load_eval_payload(ticker)
        if ev is None:
            return _error(
                f"No evaluation results for '{ticker}' yet. Click Train LSTM first.",
                409,
            )
        fig = actual_vs_predicted_figure(
            ev["test_dates"],
            ev["actual_prices"],
            ev["lstm_predictions"],
            ev["baseline_predictions"],
            ticker,
        )
        return _ok({"chart": json.loads(fig.to_json())})

    if chart == "loss":
        history_path = config.RESULTS_DIR / f"{ticker}_training_history.json"
        if not history_path.exists() or history_path.stat().st_size == 0:
            return _error(
                f"No training history for '{ticker}' yet. Click Train LSTM first.",
                409,
            )
        try:
            hist_doc = load_json(history_path)
            fig = training_loss_figure(hist_doc["history"], ticker)
            return _ok({"chart": json.loads(fig.to_json())})
        except Exception as exc:
            return _error(f"Could not render training loss chart: {exc}", 500)

    try:
        df = load_processed(ticker)
    except FileNotFoundError:
        return _error(f"No data for '{ticker}'. Click Collect Data first.", 409)

    chart_map = {
        "close": lambda: closing_price_figure(df, ticker),
        "ohlcv": lambda: ohlcv_figure(df, ticker),
        "ma": lambda: moving_averages_figure(df, ticker),
        "moving_avg": lambda: moving_averages_figure(df, ticker),
        "returns": lambda: daily_returns_figure(df, ticker),
    }

    try:
        fig = chart_map[chart]()
        return _ok({"chart": json.loads(fig.to_json())})
    except Exception as exc:
        return _error(f"Chart generation failed: {exc}", 500)


# ---------------------------------------------------------------------------
# API — evaluation metrics
# ---------------------------------------------------------------------------

@app.route("/api/evaluate")
def api_evaluate():
    """Return evaluation metrics (LSTM vs naive baseline). Never auto-trains on GET."""
    ticker = request.args.get("ticker", "RELIANCE")
    try:
        ticker = validate_ticker(ticker)
    except InvalidTickerError as exc:
        return _error(str(exc))

    cached = _load_eval_payload(ticker)
    if cached is not None:
        return _ok(cached)

    try:
        result = evaluate_stock(ticker, auto_train=False)
        return _ok(result)
    except FileNotFoundError as exc:
        return _error(str(exc), 409)
    except LSTMModelError as exc:
        return _error(str(exc), 500)
    except Exception as exc:
        return _error(f"Evaluation failed: {exc}", 500)


# ---------------------------------------------------------------------------
# API — search, opinion, and stored history
# ---------------------------------------------------------------------------

@app.route("/api/search")
def api_search():
    """Substring search over the 2,248-stock NSE universe."""
    query = request.args.get("q", "")
    try:
        limit = int(request.args.get("limit", 20))
    except (TypeError, ValueError):
        limit = 20
    limit = max(1, min(limit, 50))
    return _ok({"results": instruments.search(query, limit=limit)})


@app.route("/api/opinion")
def api_opinion():
    """Analyze a stock and return a BUY/SELL/HOLD verdict, persisted to SQLite."""
    symbol = request.args.get("symbol") or request.args.get("ticker", "")
    try:
        row = instruments.resolve(validate_ticker(symbol))
    except InvalidTickerError as exc:
        return _error(str(exc), 400)

    want_forecast = request.args.get("forecast", "0").lower() in ("1", "true")
    save_flag = request.args.get("save", "1").lower() not in ("0", "false")

    try:
        df_proc = load_processed(row["s"])
    except FileNotFoundError:
        return _error(f"No data for {row['s']}. Run Collect first.", 409)
    except Exception as exc:
        return _error(f"Could not load data for {row['s']}: {exc}", 500)

    if len(df_proc) < config.LSTM_LOOKBACK:
        return _error(
            f"{row['s']} has only {len(df_proc)} rows; at least "
            f"{config.LSTM_LOOKBACK} are needed to analyze it.",
            409,
        )

    forecast = None
    model_trained = False
    forecast_horizon = config.FORECAST_HORIZONS[0]
    if want_forecast and model_exists(row["s"]):
        try:
            model = load_model(row["s"])
            scaler = load_scaler(row["s"])
            last_window = scaler.transform(
                df_proc["Close"].values[-config.LSTM_LOOKBACK:].reshape(-1, 1)
            )
            forecast = generate_future_forecast(
                model,
                scaler,
                last_window,
                forecast_horizon,
                pd.Timestamp(df_proc["Date"].iloc[-1]),
            )
            model_trained = True
        except Exception as exc:
            logger.warning("Forecast unavailable for %s: %s", row["s"], exc)

    try:
        op = opinion.generate_opinion(df_proc, forecast=forecast)
    except ValueError as exc:
        return _error(str(exc), 409)

    op_dict = opinion.opinion_to_dict(op)
    stored_id = None
    if save_flag:
        stored_id = store.save_analysis({
            "symbol": row["s"],
            "instrument_key": row["k"],
            "name": row["n"],
            "verdict": op_dict["verdict"],
            "confidence": op_dict["confidence"],
            "score": op_dict["score"],
            "summary": op_dict["summary"],
            "rationale": op_dict["rationale"],
            "indicators": op_dict["indicators"],
            "signals": op_dict["signals"],
            "metrics": None,
            "forecast": forecast,
        })

    return _ok({
        "symbol": row["s"],
        "name": row["n"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "opinion": op_dict,
        "stored_id": stored_id,
        "model_trained": model_trained,
        "forecast_horizon": forecast_horizon if model_trained else None,
    })


@app.route("/api/history")
def api_history():
    """Stored analyses, newest first."""
    try:
        limit = int(request.args.get("limit", 50))
    except (TypeError, ValueError):
        limit = 50
    return _ok({
        "analyses": store.list_analyses(max(1, min(limit, 200))),
        "count": store.count_analyses(),
    })


@app.route("/api/analysis/<int:analysis_id>")
def api_analysis(analysis_id: int):
    """One stored analysis by id."""
    row = store.get_analysis(analysis_id)
    if row is None:
        return _error(f"No analysis with id {analysis_id}.", 404)
    return _ok({"analysis": row})


@app.route("/api/analysis/<int:analysis_id>", methods=["DELETE"])
def api_delete_analysis(analysis_id: int):
    """Delete one stored analysis by id."""
    deleted = store.delete_analysis(analysis_id)
    if not deleted:
        return _error(f"No analysis with id {analysis_id}.", 404)
    return _ok({"deleted_id": analysis_id})


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(exc):
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": "Route not found"}), 404
    return render_template(
        "error.html",
        code=404,
        message="The page you are looking for does not exist.",
        authenticated=bool(_get_token()),
    ), 404


@app.errorhandler(500)
def server_error(exc):
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": "Internal server error"}), 500
    return render_template(
        "error.html",
        code=500,
        message="Something went wrong on the server. Please try again.",
        authenticated=bool(_get_token()),
    ), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info(
        "Starting Time Series Data on http://%s:%s",
        config.FLASK_HOST, config.FLASK_PORT,
    )
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )
