# Time Series Data — Keras LSTM + Upstox API V3

> **University Academic Project** · Python 3.12 · TensorFlow / Keras · Flask · SQLite · Upstox API V3

An end-to-end Indian stock (NSE) time-series analysis and forecasting dashboard covering **2,248 NSE equities**. It collects historical OHLCV candles from the official **Upstox API V3**, cleans and prepares sliding windows without data leakage, trains a **stacked Keras LSTM**, evaluates predictions honestly against a naive baseline (**MAE, RMSE, MAPE**), and generates a plain-English **BUY / SELL / HOLD** opinion persisted to SQLite.

---

## Features

- **Search 2,248 NSE equities** with instant typeahead, keyboard navigation, and quick-pick chips (`RELIANCE`, `TCS`, `INFY`, `HDFCBANK`, `ICICIBANK`, `SBIN`, `ITC`, `LT`, `BAJFINANCE`, `WIPRO`).
- **Opinion tab:** Weighted technical score over MA20/MA50 trend, price position, RSI-14 (Wilder), MACD histogram, and optional 7-day LSTM forecast. Saved automatically to SQLite (`data/analyses.db`).
- **Time Series tab:** Step-by-step `1. Collect Data` → `2. Train LSTM` → `3. Forecast` (7 / 30 / 60 sessions) with live status pills (`Data` & `Model`).
- **6 interactive Plotly charts:** Close, Candlestick + Volume (`ohlcv`), Moving Averages (`ma`), Daily Returns (`returns`), Actual vs Predicted vs Baseline (`eval`), and Training/Validation Loss (`loss`).
- **History tab:** Reload or delete any stored analysis.
- **Security:** CSRF-protected OAuth 2.0 `state` validation, `HttpOnly` + `SameSite=Lax` cookies, safe JSON parsing, `FLASK_DEBUG=0` default, and SQL column whitelisting.
- **Atomic persistence:** `.keras` models, scalers, and JSON reports are written atomically to prevent 0-byte corruption.

---

## Quick Start

### 1. Enter the project
```bash
cd time-series-data
```

### 2. Create virtual environment & install dependencies
```bash
uv venv .venv          # or: python3 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 3. Configure credentials
```bash
cp .env.example .env
# Edit .env with your UPSTOX_API_KEY, UPSTOX_API_SECRET, and optional UPSTOX_ACCESS_TOKEN
```

- **Option A (dev):** Paste a fresh daily token into `UPSTOX_ACCESS_TOKEN`.
- **Option B (OAuth 2.0):** Leave `UPSTOX_ACCESS_TOKEN` blank and click **Connect Upstox** (`/auth/login`).

### 4. Run the web app
```bash
python app.py
# Open http://127.0.0.1:5000
```

### 5. Run the test suite
```bash
.venv/bin/pytest -q
```

All tests run offline with mocked API calls.

---

## Project Structure

```text
time-series-data/
├── app.py                          # Flask web app + REST API
├── config.py                       # Central config & env overrides
├── requirements.txt
├── .env.example
├── src/
│   ├── upstox_client.py            # OAuth 2.0 + Upstox API V3 client
│   ├── instruments.py              # 2,248-stock NSE search & lookup
│   ├── data_collection.py          # OHLCV download (IST-safe) + CSV persistence
│   ├── preprocessing.py            # Cleaning, chronological split, MinMaxScaler, windows
│   ├── exploratory_analysis.py     # Plotly dark-theme chart builders
│   ├── lstm_model.py               # Stacked Keras LSTM + atomic save/load
│   ├── evaluation.py               # MAE / RMSE / MAPE + naive baseline comparison
│   ├── opinion.py                  # Technical indicators -> BUY / SELL / HOLD verdict
│   ├── store.py                    # SQLite persistence (WAL mode)
│   └── utils.py                    # Validation, directories, atomic JSON I/O
├── templates/                      # base.html, index.html, dashboard.html, error.html
├── static/                         # css/style.css, js/dashboard.js
├── notebooks/                      # 01 collection .. 05 evaluation
├── data/                           # instruments.json, raw/, processed/, analyses.db
├── models/                         # Saved .keras models + _scaler.pkl files
├── reports/                        # PROJECT_REPORT.md, figures/, results/
└── tests/                          # Offline pytest unit & route tests
```

---

## LSTM Architecture & Pipeline

```text
Input   (batch, 60, 1)        <- 60 trading sessions of scaled Close price
LSTM    64 units (seq=True)
Dropout 0.2
LSTM    32 units (seq=False)
Dropout 0.2
Dense   16 units (ReLU)
Dense    1 unit               <- predicted next scaled Close
```

- **Loss / Optimizer:** MSE / Adam with `EarlyStopping(patience=10, restore_best_weights=True)`.
- **Split:** Strict chronological 80/20 split (`shuffle=False`). `MinMaxScaler` fit on training split only.
- **Forecasting:** Recursive multi-step forecast (7 / 30 / 60 business days) always scaled with the exact persisted scaler.

---

## Key API Endpoints

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/stocks` | Featured stocks + forecast horizons |
| `GET` | `/api/search?q=REL` | Search 2,248 NSE equities |
| `GET` | `/api/data-status?ticker=RELIANCE` | Row count, last close/date, model/eval readiness |
| `POST` | `/api/collect` | Download & preprocess daily OHLCV candles from Upstox |
| `POST` | `/api/train` | Train LSTM and refresh evaluation metrics |
| `GET` | `/api/forecast?ticker=RELIANCE&days=30` | Recursive forecast + trailing 120-day history |
| `GET` | `/api/eda?ticker=RELIANCE&chart=ma` | Charts: `close`, `ohlcv`, `ma`, `returns`, `eval`, `loss` |
| `GET` | `/api/evaluate?ticker=RELIANCE` | LSTM vs naive baseline metrics (never auto-trains) |
| `GET` | `/api/opinion?symbol=RELIANCE&forecast=1` | BUY / SELL / HOLD verdict saved to SQLite |
| `GET` | `/api/history` | Stored opinions, newest first |
| `GET`/`DELETE` | `/api/analysis/<id>` | Load or delete one saved analysis |

---

## Key Fixes Applied

- **IST timezone fix:** Upstox returns IST midnight (`+05:30`); timestamps are now converted to `Asia/Kolkata` before normalizing instead of shifting every trading date back by 1 day via UTC.
- **Atomic writes & 0-byte guard:** `model_exists()` and `load_model()` reject empty files; models, scalers, and JSON reports save atomically.
- **Scaler consistency:** `/api/forecast` and `evaluate_stock()` always use the persisted scaler paired with the loaded model.
- **Chart tab wiring:** `ma`, `eval`, `loss`, and `ohlcv` tabs work end-to-end with deep-merged Plotly layouts preserving `₹` prefixes and axis labels.
- **Flat-market RSI fix:** Flat series now compute RSI = `50.0` (neutral) instead of `100.0` (overbought).
- **OAuth CSRF protection:** Per-session random `state` token verified with `hmac.compare_digest()`.

---

## Disclaimer

> Forecasts and opinions rely solely on historical price patterns and technical indicators. They do not account for news, earnings, macroeconomic events, or market shocks. **Academic project only — not financial advice.**
