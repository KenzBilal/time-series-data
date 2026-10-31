# Stock Market Time Series Forecasting and Prediction Using Facebook Prophet with Flask Deployment

An academic data-science project that downloads **genuine historical stock data** for five
NSE-listed companies, cleans it, explores it, forecasts future prices with **Facebook
Prophet**, evaluates the forecasts honestly against a naive baseline, and deploys everything
as a **dark-themed interactive Flask dashboard**.

> **Disclaimer:** This is an educational project. Forecasts are statistical extrapolations of
> past prices — they are **not investment advice**, and no accuracy is guaranteed. Stock
> markets move on news, policy, and sentiment that no price-history model can observe.

---

## 1. Problem Statement

The stock market is highly dynamic and volatile, influenced by market trends, economic
conditions, investor behaviour, and historical price movements. Predicting future stock
prices is challenging due to continuous fluctuations and uncertainties in financial markets.
Analysing historical stock market data can help identify patterns, trends, and seasonal
variations that may support better forecasting.

This project develops an automated stock market time series forecasting system that
collects historical stock data through financial APIs, preprocesses and analyses the
collected data, and uses the Facebook Prophet model to forecast future stock prices. The
system evaluates prediction accuracy using MAE, RMSE, and MAPE, and deploys the trained
model through a Flask web interface where users select stocks, explore historical trends,
generate future predictions, and visualise forecasting results.

## 2. Objectives

1. **Data Collection** — collect historical stock prices and trading dates using financial
   market APIs (Yahoo Finance via `yfinance`).
2. **Data Preprocessing** — handle missing values, duplicates, and inconsistencies; produce
   a Prophet-ready `ds / y` dataset.
3. **Exploratory Data Analysis** — identify trends, fluctuations, and seasonal patterns
   through statistics and charts (price, open-vs-close, volume, moving averages, returns).
4. **Time Series Forecasting** — implement Prophet to predict future price trends over
   7 / 30 / 60 business-day horizons with uncertainty intervals.
5. **Model Evaluation and Deployment** — score forecasts with MAE, RMSE, MAPE against a
   chronological hold-out and a naive baseline, then serve everything via Flask.

## 3. Technologies Used

| Layer | Technology |
|---|---|
| Language | Python 3.12 (virtual environment `.venv`) |
| Data source | Yahoo Finance through **yfinance** (⚠ *unofficial* library) |
| Manipulation | pandas, NumPy |
| Forecasting | Facebook Prophet (`prophet` 1.5) |
| Evaluation | scikit-learn-compatible metrics (implemented explicitly in `src/evaluation.py`) |
| Visualisation | Plotly (interactive charts), Matplotlib (via Prophet internals) |
| Web | Flask 3 + HTML5 / CSS3 / JavaScript + Bootstrap 5 |
| Persistence | CSV (data, forecasts), joblib (trained models), JSON (metrics) |
| Testing | pytest |

## 4. System Architecture

```
                ┌────────────────────────────────────────────────────┐
                │                  Flask (app.py)                     │
                │   /  /dashboard   /api/stocks   /api/analyze        │
                └───────────────┬────────────────────────────────────┘
                                │  ticker + horizon
        ┌───────────────────────▼────────────────────────┐
        │              src.pipeline modules               │
        │                                                  │
  Yahoo │  1. data_collection ──► data/raw/*.csv          │
  Finance│  2. preprocessing  ──► data/processed/*_prophet │
        │  3. exploratory_analysis ► reports/figures       │
        │  4. forecasting    ──► models/*.joblib + forecast│
        │  5. evaluation     ──► reports/results/*.json    │
        └───────────────────────┬────────────────────────┘
                                │ JSON payload (history / forecast /
                                │  metrics / stats — clearly separated)
                        Browser │ Plotly.js renders charts
```

Data flows one way; the browser never computes predictions — it only renders what the
server's real pipeline produced.

## 5. Directory Structure

```
stock-market-forecast/
├── app.py                  # Flask application (routes + analysis API)
├── config.py               # all settings: stocks, horizons, split ratio, paths
├── requirements.txt        # pinned-minimum dependencies
├── pytest.ini              # pytest configuration + markers
├── conftest.py             # makes project root importable for tests
├── data/
│   ├── raw/                # CSVs straight from yfinance (git-ignored)
│   └── processed/          # cleaned + Prophet (ds,y) CSVs (git-ignored)
├── models/                 # trained Prophet models, joblib (git-ignored)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_prophet_forecasting.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── data_collection.py  # Objective 1
│   ├── preprocessing.py    # Objective 2
│   ├── exploratory_analysis.py  # Objective 3
│   ├── forecasting.py      # Objective 4
│   ├── evaluation.py       # Objective 5
│   └── utils.py            # shared helpers
├── templates/              # base.html, index.html, dashboard.html, error.html
├── static/                 # css/style.css, js/dashboard.js, images/
├── reports/
│   ├── figures/            # interactive EDA + forecast charts (HTML)
│   ├── results/            # evaluation metrics + stats (JSON), forecasts (CSV)
│   └── PROJECT_REPORT.md   # full academic report outline
└── tests/                  # 87 unit + integration tests (pytest)
```

## 6. Installation (Arch Linux)

```bash
# 1. Base tools (Arch)
sudo pacman -S python git

# 2. uv (fast Python environment manager) — installed to ~/.local/bin
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"      # or add to ~/.zshrc

# 3. Clone / enter the project
cd ~/Projects/web/stock-market-forecast

# 4. Create a Python 3.12 virtual environment (uv downloads CPython 3.12 for you)
uv venv --python 3.12 .venv

# 5. Install dependencies into it
uv pip install --python .venv/bin/python -r requirements.txt
#    (plain pip works too:  source .venv/bin/activate && pip install -r requirements.txt)
```

Optional: `cp .env.example .env` to change the Flask host/port/debug flag. The app runs
fine with **no** `.env` at all.

## 7. Running the Pipeline (step by step)

Every stage is an independent module you can run alone. Data for all five stocks is
downloaded **once**, then reused offline by all later stages.

```bash
# activate the environment (each new terminal)
cd ~/Projects/web/stock-market-forecast
source .venv/bin/activate

# Objective 1 — download 5y of daily data for all 5 NSE stocks -> data/raw/
python -m src.data_collection

# Objective 2 — clean, validate, build Prophet (ds,y) datasets -> data/processed/
python -m src.preprocessing

# Objective 3 — EDA charts (HTML) + descriptive statistics (JSON) -> reports/
python -m src.exploratory_analysis

# Objective 4 — train Prophet on ALL data, 30-day forecast, save model
python -m src.forecasting            # edit periods= in __main__ for other horizons

# Objective 5 — chronological 80/20 evaluation vs naive baseline -> reports/results/
python -m src.evaluation

# Run the complete test suite (87 tests; integration tests hit the real API)
pytest -q
```

## 8. Running the Jupyter Notebooks

```bash
uv pip install --python .venv/bin/python jupyterlab   # once
jupyter lab notebooks/                                # from the project root
```

Each notebook re-uses the same `src/` modules as the CLI and the web app, so all three
interfaces always produce identical numbers.

## 9. Launching the Flask Dashboard

```bash
source .venv/bin/activate
python app.py
# open http://127.0.0.1:5000
```

Then: **Dashboard → pick a stock → pick 7/30/60 business days → Analyze**. The first
analysis of a stock takes ~2–5 s (real download + real Prophet training); results are then
cached in memory until the server restarts.

## 10. Screenshots

> Run `python app.py`, open http://127.0.0.1:5000, and capture:
>
> 1. **Homepage** — hero + stock cards + pipeline explainer
> 2. **Dashboard (empty state)** — dropdown + horizon selector
> 3. **Dashboard (loading)** — spinner while Prophet trains
> 4. **Dashboard (results)** — forecast chart with 95% band + metric cards
> 5. **Evaluation panel** — actual vs predicted vs baseline + metrics table
> 6. **Error state** — disconnect Wi-Fi and click Analyze to capture the error banner
>
> Paste the images here, e.g. `![Dashboard](static/images/dashboard.png)`.

## 11. Real Measured Results (5 years of NSE data, 80/20 chronological split)

*Numbers below were produced by `python -m src.evaluation` on the genuine downloaded
dataset (1236 trading days per stock; train 988 / test 248; 235 days scored after aligning
predictions with actual trading days). They are NOT invented — re-run the command to
reproduce them on fresh data.*

| Stock | Prophet MAE (₹) | Prophet RMSE (₹) | Prophet MAPE | Baseline MAPE | Winner |
|---|---|---|---|---|---|
| RELIANCE.NS | 192.38 | 226.78 | 14.51 % | 10.56 % | baseline |
| TCS.NS | 251.84 | 286.07 | **9.86 %** | 23.45 % | **Prophet** |
| INFY.NS | 78.42 | 92.99 | **5.99 %** | 22.99 % | **Prophet** |
| HDFCBANK.NS | 250.74 | 290.97 | 32.54 % | 22.39 % | baseline |
| ICICIBANK.NS | 125.45 | 152.57 | 9.47 % | 3.76 % | baseline |

**Interpretation:** over a ~1-year hold-out, Prophet clearly beats the naive baseline on
trending stocks (TCS, INFY — MAPE drops from ~23 % to ~6–10 %), but loses on choppy,
range-bound ones where "tomorrow = today" is hard to beat. Reporting this honestly — and
including the baseline at all — is the difference between a defensible project and a
marketing slide.

## 12. Limitations

- **yfinance is unofficial.** It scrapes Yahoo's public endpoints; Yahoo may rate-limit
  (HTTP 429) or change the page structure without notice.
- **Weekends are excluded, holidays are not.** Future dates use a business-day calendar
  (`freq="B"`), so Saturdays/Sundays never get predictions — but the official NSE holiday
  list (Diwali, Republic Day, …) is not loaded, so a few predicted dates fall on days the
  market is shut. A production system would inject the NSE calendar into Prophet.
- **Price-only model.** Prophet sees the closing-price history and nothing else: no
  earnings, no RBI policy, no news sentiment, no global cues. Sudden, news-driven moves are
  fundamentally unpredictable from price history alone.
- **Long horizons are weak.** A 248-day hold-out (used in evaluation) is brutally hard;
  error grows with the horizon, which is visible in the widening uncertainty band.
- **Single-market, single-currency.** Only NSE equities in INR, daily bars only.
- **No persistence of user state.** The analysis cache lives in server memory; restarting
  Flask clears it (by design — simplicity over infrastructure).

## 13. Future Enhancements

- Inject the official NSE trading calendar (custom `pandas` `BusinessDay` with holidays).
- Add regressors: USD/INR, Brent crude, NIFTY 50 index, earnings dates.
- Try SARIMAX and LSTM as Prophet comparisons with the same evaluation harness.
- Walk-forward (rolling-origin) backtesting instead of a single split.
- Persist models in SQLite/Parquet + background retraining on a schedule.
- Deploy (Render/Railway) with rate-limit handling and request de-duplication.

## 14. Testing

```bash
pytest -q                    # everything (87 tests)
pytest -q -m "not integration"   # offline only (no network needed)
pytest tests/test_evaluation.py -q  # a single module
```

The suite covers: API download + failure paths, invalid tickers, empty datasets, cleaning
(duplicates / missing / invalid prices / ordering), Prophet training and business-day
date generation, metric formulas against hand-computed values, chronological split
integrity, baseline behaviour, Flask routes, API error contracts, and a real end-to-end
HTTP→Prophet integration test.

## 15. Data Ethics & Honesty Rules Followed

- Every number in this repository comes from the real Yahoo Finance API or is computed from
  it — no fabricated prices, forecasts, or accuracy scores.
- Training/testing is strictly chronological; the model never sees the future.
- Historical observations and future predictions are always drawn (and stored) separately.
- Model output is presented as an estimate with an uncertainty band — never as advice.
