# Project Report — Stock Market Time Series Forecasting and Prediction Using Facebook Prophet with Flask Deployment

> This document is the report skeleton **pre-filled with the real content and real numbers
> produced by this repository's pipeline**. Anything marked *(add your screenshot/table)*
> is a place for your own figures. Every metric shown was measured by running
> `python -m src.evaluation` on 5 years of genuine Yahoo Finance data — nothing is invented.

---

## 1. Abstract

Stock price prediction is a classic time-series problem complicated by noise, regime
changes, and external shocks. This project builds an end-to-end forecasting system for five
NSE-listed equities (RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK): 1,236 trading days of daily
OHLCV data per stock are collected from Yahoo Finance through the unofficial `yfinance`
library, cleaned (deduplication, missing-value and invalid-price removal, chronological
ordering), explored statistically, and modelled with Facebook Prophet to produce 7-, 30- and
60-business-day-ahead forecasts with 95 % uncertainty intervals. Models are evaluated on a
strictly chronological 80/20 hold-out using MAE, RMSE and MAPE, and compared against a
naive last-price baseline. On the ~1-year test window, Prophet reduced MAPE from ~23 % to
5.99 % (Infosys) and 9.86 % (TCS) — clear wins — while the naive baseline remained better
on three choppy stocks, confirming that Prophet helps most on trending series. The full
pipeline is deployed as a responsive, dark-themed Flask dashboard with interactive Plotly
charts, serving real computed predictions through a JSON API.

**Keywords:** Prophet, time series, stock forecasting, Flask, yfinance, MAPE, uncertainty
interval, NSE.

## 2. Introduction

Financial time series are non-stationary, noisy, and influenced by countless exogenous
factors. Classical forecasting methods assume stable seasonal patterns that equity prices
rarely obey. Facebook Prophet (Taylor & Letham, 2018) was designed for business time series
with strong seasonal components and frequent regime changes; it decomposes a series into
trend + seasonality + holidays and fits them with robust automatic changepoint detection,
making it a practical candidate for daily stock-price series with a clear weekday trading
rhythm.

This project treats stock forecasting as an engineering exercise in *honest* modelling:
real data only, leakage-free evaluation, a mandatory naive baseline, and uncertainty shown
rather than hidden.

## 3. Problem Statement

The stock market is highly dynamic and volatile, influenced by market trends, economic
conditions, investor behaviour, and historical price movements. Predicting future stock
prices is challenging due to continuous fluctuations and uncertainties in financial
markets. Analysing historical stock market data can help identify patterns, trends, and
seasonal variations that may support better forecasting.

This project aims to develop an automated stock market time series forecasting system that
collects historical stock data through financial APIs, preprocesses and analyses the
collected data, and uses the Facebook Prophet model to forecast future stock prices. The
system evaluates prediction accuracy using MAE, RMSE, and MAPE, and deploys the trained
model using Flask to provide stock predictions through a user-friendly web interface.

## 4. Objectives

1. **Data Collection** — historical prices + trading dates via financial APIs.
2. **Data Preprocessing** — missing values, duplicates, inconsistencies handled.
3. **Exploratory Data Analysis** — trends, fluctuations, seasonal patterns via statistics
   and visualisation.
4. **Time Series Forecasting** — Prophet models future price trends.
5. **Model Evaluation and Deployment** — MAE/RMSE/MAPE evaluation + Flask web interface.

## 5. Literature Review

- **Taylor & Letham (2018), "Forecasting at Scale"** — introduces Prophet: an additive
  model `y(t) = g(t) + s(t) + h(t) + εt` with piecewise-linear/logistic trend, Fourier
  seasonality, and holiday regressors, fitted by Stan (MAP estimation for speed). Designed
  for business forecasts with weekly/yearly seasonality and automatic changepoints —
  a natural fit for daily equity closes.
- **Hyndman & Athanasopoulos (2021), *Forecasting: Principles and Practice*** — establishes
  why random train/test splits leak the future in time series and why naive forecasts
  (last value, seasonal naive) are the correct baseline: "if you can't beat naive, your
  model adds nothing."
- **Makridakis et al. (2018), M-Competitions** — empirical evidence that simple methods
  often outperform complex ones on noisy financial series, motivating our baseline-first
  evaluation design.
- **yfinance documentation / community** — acknowledges the library is an *unofficial*
  Yahoo Finance interface; motivates the project's defensive error handling around data
  acquisition.
- **Scikit-learn metrics documentation** — MAE/RMSE/MAPE definitions applied here to
  out-of-sample forecasts.

*Gap addressed:* many student projects report Prophet accuracy on random splits without a
baseline. This project evaluates chronologically **and** against a naive baseline, and
publishes losses as well as wins.

## 6. System Requirements

| Category | Requirement |
|---|---|
| OS | Linux (developed & tested on Arch Linux), any OS with Python works |
| Python | 3.12 (venv `.venv`) |
| RAM | ≥ 4 GB (Prophet training on ~1.2 k rows uses ≈ 300 MB) |
| Disk | ≈ 1 GB (Python deps + Prophet's CmdStan backend) |
| Network | Required only for the first data download and live API testing; all later stages run offline on saved CSVs |
| Browser | Any modern browser (Plotly.js + Bootstrap 5 via CDN) |

Software: Python 3.12, yfinance, pandas, NumPy, prophet, scikit-learn, matplotlib, plotly,
flask, joblib, python-dotenv, pytest.

## 7. Proposed Methodology

1. **Collect** 5 years of daily OHLCV data for each ticker (`src/data_collection.py`).
   Failures are captured per ticker; nothing is fabricated.
2. **Clean** (`src/preprocessing.py`): parse dates → drop exact duplicates → sort
   chronologically → drop rows with missing or non-positive closes → collapse duplicate
   dates → validate length (≥ 30 rows) → emit Prophet format `(ds, y)`.
3. **Explore** (`src/exploratory_analysis.py`): descriptive statistics + five interactive
   charts (closing price, open-vs-close, volume, MA20/MA50, daily % returns).
4. **Forecast** (`src/forecasting.py`): Prophet with weekly + yearly additive seasonality,
   95 % interval; future dates generated on a **business-day** calendar so weekends are
   never predicted; models persisted with joblib.
5. **Evaluate** (`src/evaluation.py`): chronological 80/20 split; Prophet trains on the
   first 80 % only; forecasts for the last 20 % are inner-joined with actual trading days
   (this removes predicted exchange holidays from scoring); MAE/RMSE/MAPE computed for
   Prophet **and** for a naive last-close baseline on identical dates.
6. **Deploy** (`app.py`): Flask routes + `/api/analyze` JSON endpoint; Bootstrap 5 dark UI;
   Plotly.js charts; loading and error states.

## 8. System Architecture

Three tiers, one direction of data flow:

```
Browser (HTML/CSS/JS + Plotly.js)
   │  GET /api/analyze?ticker=RELIANCE.NS&days=30
   ▼
Flask application (app.py)  — validation, caching, error contracts (400/502/200)
   │  calls
   ▼
Pipeline library (src/)  — collection → preprocessing → EDA → Prophet → evaluation
   │  reads/writes
   ▼
Storage — data/raw, data/processed (CSV), models (joblib), reports (JSON/HTML)
```

Key design decisions: the browser never computes forecasts; Prophet is retrained per
analysis request (so new data is always reflected) and results are cached in memory per
`(ticker, horizon)`; evaluation models are never persisted, so they cannot overwrite the
production full-history model.

## 9. Implementation

Module-by-module summary (full docstrings in the code):

| Module | Key functions | In → Out |
|---|---|---|
| `data_collection` | `fetch_stock_data`, `save_raw`, `collect_all` | ticker+period → raw CSV / tidy DataFrame; raises `DataCollectionError` on empty/failed responses |
| `preprocessing` | `clean_ohlcv`, `validate_dataset`, `to_prophet`, `preprocess_stock` | raw CSV → cleaned CSV + `(ds, y)` CSV + defect report |
| `exploratory_analysis` | `descriptive_stats`, `*_figure`, `generate_eda_report` | clean OHLCV → stats JSON + 5 HTML charts |
| `forecasting` | `train_model`, `future_dataframe`, `generate_forecast`, `forecast_for_ticker` | `(ds, y)` → trained Prophet + forecast table (yhat, yhat_lower, yhat_upper) |
| `evaluation` | `mae/rmse/mape`, `chronological_split`, `naive_baseline`, `evaluate_stock` | processed data → metrics JSON + actual/predicted comparison |
| `app` | `analyze_stock`, `/api/analyze` | HTTP request → full JSON payload |

**Trading-calendar handling.** `future_dataframe()` builds future dates with
`pd.date_range(..., freq="B")` (business days): Saturdays and Sundays are excluded by
construction — verified by tests (`test_generates_only_business_days`) and visible live
(e.g. forecast starting Friday 2026-10-30 begins Monday 2026-11-02). Limitation: official
NSE exchange holidays are not encoded, so a small number of predicted dates fall on
non-trading days; during evaluation these are removed by inner-joining predictions with
actual test dates (235 of 248 test days scored for a one-year window ≈ 13 exchange
holidays), so they never inflate or deflate the metrics.

*[add your screenshots of the dashboard here]*

## 10. Results and Discussion

**Dataset:** 1,236 trading days per stock (~5 years), zero defects surviving cleaning in
the current download (0 duplicates, 0 missing closes, 0 invalid prices — the cleaning logic
itself is unit-tested against injected defects).

**Descriptive statistics (real, `reports/results/*_eda_stats.json`):**

| Stock | Mean close (₹) | 5-yr total return | Daily volatility |
|---|---|---|---|
| RELIANCE.NS | 1,287.98 | −0.54 % | 1.41 % |
| TCS.NS | 3,381.34 | −28.01 % | 1.44 % |
| INFY.NS | 1,526.47 | −30.30 % | 1.66 % |
| HDFCBANK.NS | 815.25 | −13.69 % | 1.33 % |
| ICICIBANK.NS | 1,104.80 | +73.90 % | 1.24 % |

The five stocks show *very* different regimes (ICICI strongly trending up, INFY trending
down) — precisely the situation where a trend model should help on some stocks and not
others, which the evaluation confirms.

**Forecast example (live run, 7 business days, RELIANCE.NS):** last close ₹1,164.90;
yhat at horizon end ₹1,180.31 with 95 % band ₹1,091.45–₹1,274.85 (+1.32 % modelled drift).
The widening band as the horizon grows is Prophet honestly quantifying its own uncertainty.

*[add the forecast chart screenshot from the dashboard here]*

## 11. Model Evaluation

**Protocol:** chronological split (first 988 days train, last 248 test — never random),
Prophet trained on the training window only, scored on 235 held-out trading days that
overlap the forecast horizon; naive baseline = last training close carried forward,
scored on the *same* days.

**Metrics:** MAE/RMSE in ₹ (absolute error), MAPE in % (scale-free). Lower = better for
all three; RMSE ≥ MAE always, and a large gap flags occasional big misses.

| Stock | Prophet MAE | Prophet RMSE | Prophet MAPE | Baseline MAE | Baseline MAPE | Winner (MAPE) |
|---|---|---|---|---|---|---|
| RELIANCE.NS | 192.38 | 226.78 | 14.51 % | 139.04 | 10.56 % | baseline |
| TCS.NS | 251.84 | 286.07 | **9.86 %** | 543.47 | 23.45 % | **Prophet** |
| INFY.NS | 78.42 | 92.99 | **5.99 %** | 266.37 | 22.99 % | **Prophet** |
| HDFCBANK.NS | 250.74 | 290.97 | 32.54 % | 172.06 | 22.39 % | baseline |
| ICICIBANK.NS | 125.45 | 152.57 | 9.47 % | 49.77 | 3.76 % | baseline |

**Discussion.** Prophet roughly halves-to-quarters the baseline error on the two strongly
trending stocks (INFY 22.99 % → 5.99 %; TCS 23.45 % → 9.86 %): a piecewise trend is genuinely
informative when a trend exists. On range-bound series (ICICI recently consolidated after a
large run-up; RELIANCE chopped sideways) the naive "tomorrow = today" prediction is hard to
beat, and Prophet's trend extrapolation actively hurts (HDFCBANK 22.39 % → 32.54 %). This
mixed verdict is the *correct scientific outcome* and is exactly why the naive baseline is
mandatory: without it, the HDFCBANK MAPE of 32.54 % would look like a usable model when it
is worse than doing nothing.

## 12. Limitations

1. **Unofficial data source.** yfinance can be rate-limited (HTTP 429) or break silently;
   the system reports such failures but cannot prevent them.
2. **Business-day, not exchange-calendar, futures.** NSE holidays are not encoded; predicted
   holiday dates are excluded from evaluation but visible in forecasts.
3. **Univariate.** Only past closing prices; no fundamentals, macro variables, or news.
   Sudden shocks are by definition unpredictable here.
4. **Single split.** One 80/20 hold-out, not walk-forward backtesting; results depend on
   which market regime the test window covers.
5. **Prophet's uncertainty band is model-based**, not a calibrated risk measure; real
   markets exhibit fat tails the Gaussian-noise assumption understates.
6. **No user authentication/persistence** — deliberate scope decision for an academic
   deployment.

## 13. Conclusion

The project successfully implements all five objectives end-to-end on genuine NSE data: an
automated Yahoo Finance collector, a defect-counting preprocessing stage that emits
Prophet-ready datasets, an EDA suite exposing trends and volatility, Prophet forecasts over
business-day horizons with uncertainty intervals, and an honest evaluation harness with
MAE/RMSE/MAPE plus a naive baseline — deployed as a responsive Flask dashboard. The
evaluation shows Prophet is a meaningful improvement over naive forecasting on trending
stocks (~6–10 % MAPE vs ~23 %) but not universally, which is consistent with the financial
literature and demonstrates why baseline comparison and chronological splitting are
non-negotiable methodological choices.

## 14. Future Scope

- Official NSE holiday calendar via custom `BusinessDay`; Prophet `make_future_dataframe`
  integration.
- Multivariate regressors (NIFTY 50, USD/INR, Brent, earnings dates) and sentiment features
  from news headlines.
- Model comparison framework: SARIMAX, exponential smoothing, LSTM against the *same*
  evaluation harness and baselines.
- Walk-forward backtesting with rolling retraining windows.
- Cloud deployment with scheduled daily retraining and request de-duplication.

## 15. References

1. Taylor, S. G., & Letham, B. (2018). *Forecasting at Scale.* The American Statistician,
   72(1), 37–45. (Facebook Prophet)
2. Prophets documentation: https://facebook.github.io/prophet/
3. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice*,
   3rd ed. OTexts. https://otexts.com/fpp3/
4. Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018). *Statistical and ML
   forecasts competition.* International Journal of Forecasting.
5. yfinance documentation (unofficial Yahoo Finance library):
   https://ranaroussi.github.io/yfinance/
6. pandas documentation — time series / business day frequency:
   https://pandas.pydata.org/docs/user_guide/timeseries.html
7. Flask documentation: https://flask.palletsprojects.com/
8. Plotly Python documentation: https://plotly.com/python/

---

### Appendix A — Reproducing every number in this report

```bash
source .venv/bin/activate
python -m src.data_collection        # 5 × 1236 rows -> data/raw/
python -m src.preprocessing          # cleaned + (ds,y) -> data/processed/
python -m src.exploratory_analysis   # charts + stats  -> reports/
python -m src.evaluation             # the metrics table in Section 11
pytest -q                            # 87 tests
```

### Appendix B — Test suite summary

87 tests pass (`pytest -q`), covering: live and mocked API collection, invalid/empty/short
datasets, every cleaning rule, Prophet training + business-day generation + uncertainty
ordering, metric formulas against hand-computed values, chronological-split integrity,
naive baseline, model persistence round-trips, Flask pages, API error contracts (400/502),
and a real end-to-end HTTP → Prophet integration test.
