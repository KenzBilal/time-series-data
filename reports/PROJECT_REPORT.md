# Project Report — Time Series Data (Upstox API V3 + Keras LSTM + Flask)

> Academic project report reflecting the current **Gen-2** architecture (Upstox API V3,
> Keras LSTM, technical-indicator Opinion Engine, SQLite history, and Flask dashboard).
> Every metric below comes directly from files in `reports/results/` — nothing is invented.

---

## 1. Abstract

This project implements an end-to-end Indian equity (NSE) time-series analysis,
forecasting, and opinion web application covering **2,248 NSE equities** (`data/instruments.json`).
Daily OHLCV candles are collected from the official **Upstox API V3** with OAuth 2.0
authentication, cleaned and converted to 60-day sliding windows with a leakage-free
chronological 80/20 split (`MinMaxScaler` fit on training data only), and modeled using a
stacked **Keras LSTM** (`64 -> 32 -> 16 -> 1`). Predictions are evaluated with **MAE, RMSE,
and MAPE** against a naive last-observation baseline. Alongside forecasting, a deterministic
multi-signal **Opinion Engine** computes `MA20`, `MA50`, `RSI-14` (Wilder), `MACD`, and
`ATR-14` (plus an optional 7-day LSTM forecast) to produce a `BUY / SELL / HOLD` verdict
stored in **SQLite**. The entire pipeline is served via a dark-themed Flask dashboard with
interactive Plotly.js charts.

**Keywords:** Time series, LSTM, Upstox API V3, Flask, SQLite, NSE, technical indicators, MAE, RMSE, MAPE.

---

## 2. System Architecture

```text
Browser (HTML / CSS / JS + Plotly.js)
    │  REST JSON API + OAuth 2.0
    ▼
Flask App (app.py) — CSRF-protected OAuth, input validation, error contracts
    │
    ├── src/instruments.py          2,248-stock NSE search & symbol lookup
    ├── src/upstox_client.py        OAuth 2.0 + Upstox API V3 chunked client
    ├── src/data_collection.py      IST-safe OHLCV parsing & raw CSV persistence
    ├── src/preprocessing.py        Cleaning, chronological split, MinMaxScaler, windows
    ├── src/exploratory_analysis.py Plotly dark-theme figure builders
    ├── src/lstm_model.py           Stacked Keras LSTM + atomic save/load
    ├── src/evaluation.py           MAE/RMSE/MAPE vs naive baseline
    ├── src/opinion.py              Weighted BUY/SELL/HOLD engine
    ├── src/store.py                SQLite WAL persistence (data/analyses.db)
    └── src/utils.py                Directory setup, validation, atomic JSON I/O
```

---

## 3. Methodology

1. **Data Collection:** Upstox API V3 daily candles (`/v3/historical-candle`) in 5-year chunks.
   Timestamps are converted in **`Asia/Kolkata` (IST)** before normalization so daily bars
   stay on their true NSE trading session date.
2. **Preprocessing:** Deduplicate dates, drop non-positive/missing closes, sort chronologically,
   split 80/20 without shuffling, fit `MinMaxScaler(0, 1)` on the training split only, and
   create 60-step sequences `(N, 60, 1)`.
3. **Model:**
   - `LSTM(64, return_sequences=True)` → `Dropout(0.2)`
   - `LSTM(32)` → `Dropout(0.2)`
   - `Dense(16, activation="relu")` → `Dense(1)`
   - Optimizer: Adam · Loss: MSE · `EarlyStopping(patience=10, restore_best_weights=True)`
4. **Forecasting:** Recursive multi-step forecast (7, 30, or 60 business days) always scaled
   with the exact persisted scaler paired with the trained model.
5. **Opinion Engine:** Weighted signals over `trend` (MA20 vs MA50), `price` (Close vs MA20),
   `rsi` (Wilder 14-day, neutral 50 on flat series), `macd` histogram, and optional 7-day
   `forecast`. Thresholds: `score >= +0.30` → `BUY`, `score <= -0.30` → `SELL`, else `HOLD`.
6. **Persistence & Security:** Atomic writes for `.keras`, `.pkl`, and `.json` files;
   SQLite WAL mode with column whitelisting; CSRF-protected OAuth `state` parameter using
   `hmac.compare_digest()`; `HttpOnly` + `SameSite=Lax` session cookies.

---

## 4. Measured Model Results (post-IST-recollect snapshot, 2022-01-03 → 2026-12-28)

From `reports/results/*_training_history.json` (`RELIANCE`, `HDFCBANK`, `INFY`, `TCS` trained on pre-recollect split; `ICICIBANK` freshly trained on IST-recollected split `n_train=928`, `n_test=248`):

| Ticker | Epochs Run | Best Val Loss | Test MAE (₹) | Test RMSE (₹) | Test MAPE (%) | Status |
|---|---:|---:|---:|---:|---:|---|
| `RELIANCE` | 50 | `0.001473` | 22.57 | 29.37 | 1.69% | Valid |
| `HDFCBANK` | 28 | `0.000995` | 16.97 | 22.31 | 2.16% | Valid |
| `INFY` | 40 | `0.002429` | 78.26 | 95.13 | 6.89% | Valid |
| `TCS` | 50 | `0.001333` | 351.51 | 398.49 | 15.22% | Valid (high error) |
| `ICICIBANK` | 22 | `0.000575` | 50.76 | 66.32 | 3.52% | Valid (retrained) |

From `reports/results/*_evaluation.json` (1-step-ahead hold-out on IST-recollected CSVs, `n_train=928`, `n_test=248`):

| Ticker | LSTM MAE (₹) | LSTM RMSE (₹) | LSTM MAPE (%) | Baseline MAE (₹) | Baseline RMSE (₹) | Baseline MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|
| `RELIANCE` | 23.59 | 30.15 | 1.78% | 14.77 | 20.78 | 1.11% |
| `HDFCBANK` | 17.22 | 22.44 | 2.19% | 9.11 | 12.13 | 1.15% |
| `ICICIBANK` | 50.76 | 66.32 | 3.52% | 15.05 | 20.08 | 1.08% |
| `INFY` | 82.96 | 98.06 | 7.34% | 18.86 | 25.40 | 1.57% |
| `TCS` | 369.38 | 404.67 | 15.91% | 35.79 | 49.31 | 1.46% |

**Interpretation:** On daily raw closing price levels, a univariate LSTM commonly lags by one
session and underperforms the naive last-observation baseline. Showing both numbers side by
side keeps the evaluation honest. All 5 featured tickers now have valid `.keras` models,
paired `_scaler.pkl` files, and refreshed `*_evaluation.json` reports on IST-aligned
Upstox V3 candles (only genuine special Sunday NSE sessions remain: `2023-11-12` Diwali
Muhurat, `2026-02-01` Union Budget, and `2026-11-08` Diwali Muhurat).

---

## 5. Limitations & Future Scope

- Univariate Close-only LSTM input; future versions should model log-returns with OHLCV,
  RSI, ATR, and index features (e.g., NIFTY 50).
- Exchange holidays are not encoded in `pd.bdate_range` forecast dates.
- Single 80/20 hold-out instead of walk-forward rolling cross-validation.
- Technical-indicator weights and `±0.30` thresholds are heuristic (not backtested).
- Not financial advice; academic demonstration only.
