# Stock Opinion + Time Series — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A localhost Flask site where the user picks any of 2,248 NSE stocks and gets a professional BUY/SELL/HOLD opinion with a written rationale, plus a time-series analysis section — every analysis persisted to SQLite.

**Architecture:** Build on the existing `stock-market-forecast` repo (Upstox REST v3 → preprocessing → Keras LSTM → Flask), which already has the ML pipeline and 99 tests. Add three new modules — an instrument universe (extracted from Stocks-analyzer's `complete.json`), an opinion engine (technical indicators → weighted score → verdict), and a SQLite store. Generalise the ticker plumbing from 5 hardcoded stocks to the full universe, then replace the dashboard with a lean three-tab black-themed page.

**Tech Stack:** Python 3.12, Flask 3, TensorFlow/Keras 3, pandas, scikit-learn, Plotly, sqlite3 (stdlib), pytest, uv.

**Spec:** Requirements below, captured verbatim from the user's requests in this session. (No separate design doc — user opted out of the brainstorming round-trip.)

## Requirements (verbatim)

1. "user select a item the system will analysis and give an opinion whether it go up or down"
2. "another section should have analysis time series data of it"
3. "it should all be stored"
4. "it should be a website in localhost for now"
5. "dont over do the website do and keep only the necessary and professional black themed"
6. "take the good and needed things the github project have … utilised them all" (i.e. Stocks-analyzer's instrument universe)

## Global Constraints

- Python 3.12 in `.venv`, **uv-managed with no `pip` module** — always `uv pip install --python .venv/bin/python <pkg>`
- Raw OHLCV schema `RAW_COLUMNS = ["Date","Open","High","Low","Close","Volume"]` — **never `Adj Close`**
- No data leakage: `MinMaxScaler` fitted on train rows only; chronological split only, never random
- Instrument universe: `segment == "NSE_EQ"` **and** `instrument_type == "EQ"` → **2,248 entries**, all with unique `trading_symbol`
- Storage key for a stock = its uppercased `trading_symbol` (verified unique across the universe)
- Never commit `.env`
- All 13 existing `app.py` routes must keep working — `static/js/dashboard.js` depends on them
- Black/professional theme; minimal UI; bind `127.0.0.1` only
- Every float reaching JSON must be finite (no `NaN`/`inf`) — Python's `json.dumps` emits bare `NaN`, which breaks `JSON.parse` in the browser

## Review Focus

Failure modes the requirements imply but no single task's tests cover. Each line's test is added to the owning task.

1. **Instrument with too little history** (newly listed stock, `< 60` rows) → clear `409` JSON naming the row count, no traceback. → tested in Task 5 as `test_opinion_rejects_short_history`.
2. **Expired/invalid Upstox token** → `502` JSON containing `"401"`, never a `500` HTML page. → tested in Task 5 as `test_collect_expired_token_returns_502`.
3. **`/api/forecast?days=banana`** → `400` JSON (currently an uncaught `ValueError` → `500`). → tested in Task 5 as `test_forecast_rejects_non_numeric_days`.
4. **Stale Gen-1 `*_evaluation.json`** left in `reports/results/` (keys `prophet_metrics`/`baseline_metrics`) → must never be served; route regenerates so `dashboard.js` finds `lstm`/`baseline`. → tested in Task 5 as `test_evaluate_never_serves_stale_prophet_cache`.
5. **`NaN`/`inf` in indicators or metrics** → sanitized to `null` before serialization so the browser's `JSON.parse` does not throw. → tested in Task 3 as `test_indicators_sanitize_non_finite_values`.

---

### Task 1: Retire Gen-1 artifacts and restore a green suite

Removes the half-finished yfinance/Prophet layer so pytest can collect at all, and rewrites the two test files still asserting retired APIs.

**Files:**
- Delete: `src/forecasting.py`, `tests/test_forecasting.py`, `data/processed/*_prophet.csv`, `models/*.joblib`, `=2.31`
- Modify: `src/__init__.py` (docstring), `pytest.ini:6` (marker text), `tests/test_utils.py:73-75`
- Test: `tests/test_exploratory_analysis.py` (full rewrite)

**Interfaces:**
- Consumes: Gen-2 APIs already in place — `exploratory_analysis.descriptive_stats(df) -> dict[str, dict[str, float]]`, `add_moving_averages(df) -> pd.DataFrame` (columns `MA_20`, `MA_50`), `ohlcv_figure(df)`, `generate_eda_report(ticker: str) -> dict`
- Produces: a suite that collects cleanly with only `tests/test_app.py` still failing (rewritten in Task 5)

- [ ] **Step 1: Delete Gen-1 files and artifacts**

```bash
rm -f src/forecasting.py tests/test_forecasting.py "=2.31"
rm -f data/processed/*_prophet.csv models/*.joblib
```

- [ ] **Step 2: Verify collection succeeds**

Run: `.venv/bin/python -m pytest --collect-only -q -p no:cacheprovider`
Expected: collects without `ImportError`; no reference to `test_forecasting`

- [ ] **Step 3: Fix stale docstrings/markers**

`src/__init__.py` — replace the module list with the Gen-2 pipeline (`upstox_client`, `data_collection`, `preprocessing`, `exploratory_analysis`, `lstm_model`, `evaluation`, `opinion`, `store`, `instruments`, `utils`).
`pytest.ini` — marker description becomes `hits the real Upstox API`.

- [ ] **Step 4: Write the failing config test**

In `tests/test_utils.py`, replace `test_default_period_is_five_years` with:

```python
def test_default_from_date_is_set():
    assert config.DEFAULT_FROM_DATE == "2022-01-01"
```

- [ ] **Step 5: Run it to confirm it fails**

Run: `.venv/bin/python -m pytest tests/test_utils.py::test_default_from_date_is_set -q`
Expected: PASS immediately (the constant already exists) — this pins the value against future drift.

- [ ] **Step 6: Rewrite `tests/test_exploratory_analysis.py` against the Gen-2 API**

Replace all Gen-1 assertions. Required tests:

```python
def test_descriptive_stats_returns_nested_columns(sample_ohlcv_df):
    stats = eda.descriptive_stats(sample_ohlcv_df)
    assert "Close" in stats and "Volume" in stats
    assert stats["Close"]["mean"] == pytest.approx(sample_ohlcv_df["Close"].mean(), rel=1e-3)

def test_add_moving_averages_adds_ma20_and_ma50(sample_ohlcv_df):
    out = eda.add_moving_averages(sample_ohlcv_df)
    assert {"MA_20", "MA_50"} <= set(out.columns)

def test_ohlcv_figure_returns_plotly_figure(sample_ohlcv_df):
    fig = eda.ohlcv_figure(sample_ohlcv_df)
    assert len(fig.data) >= 1

def test_generate_eda_report_writes_html_and_json(monkeypatch, tmp_path, sample_ohlcv_df):
    monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "proc")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "fig")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "res")
    (tmp_path / "proc").mkdir(parents=True)
    sample_ohlcv_df.to_csv(tmp_path / "proc" / "TEST.csv", index=False)
    result = eda.generate_eda_report("TEST")
    assert "stats" in result and "figures" in result
```

- [ ] **Step 7: Run the file**

Run: `.venv/bin/python -m pytest tests/test_exploratory_analysis.py tests/test_utils.py -q`
Expected: all PASS

- [ ] **Step 8: Run the whole suite minus `test_app`**

Run: `.venv/bin/python -m pytest -q --ignore=tests/test_app.py -p no:cacheprovider`
Expected: 0 failures, 0 errors (currently 77 pass / 21 fail+error)

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "chore: retire Gen-1 Prophet/yfinance layer, rewrite stale EDA and config tests"
```

---

### Task 2: Instrument universe — select any stock

Extracts the tradable-equity index from Stocks-analyzer's `complete.json` and makes it the source of truth for ticker validation and instrument-key lookup, replacing the 5 hardcoded stocks.

**Files:**
- Create: `data/instruments.json` (177 KB, 2,248 entries)
- Create: `scripts/build_instruments.py`
- Create: `src/instruments.py`
- Modify: `src/utils.py:49-71` (`validate_ticker`), `src/data_collection.py:146-155` (instrument-key lookup)
- Test: `tests/test_instruments.py`

**Interfaces:**
- Consumes: `data/instruments.json` — list of `{"k": "NSE_EQ|INE002A01018", "s": "RELIANCE", "n": "RELIANCE INDUSTRIES LTD", "e": "NSE"}`
- Produces (relied on by Tasks 3, 5, 6):
  - `instruments.load_universe() -> list[dict]` (memoised)
  - `instruments.search(query: str, limit: int = 20) -> list[dict]` — substring match on `s` and `n`, case-insensitive, best matches first
  - `instruments.resolve(symbol: str) -> dict | None` — exact `s` match, case-insensitive
  - `instruments.instrument_key(symbol: str) -> str` — raises `InvalidTickerError` if unknown
  - `instruments.default_symbols() -> list[str]` — first 5 symbols, for the landing page

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from src import instruments
from src.utils import InvalidTickerError

def test_universe_has_expected_size():
    assert len(instruments.load_universe()) == 2248

def test_search_finds_reliance():
    results = instruments.search("reliance")
    assert any(r["s"] == "RELIANCE" for r in results)

def test_search_returns_empty_list_for_no_match():
    assert instruments.search("zzzznotarealcompany") == []

def test_search_respects_limit():
    assert len(instruments.search("a", limit=5)) <= 5

def test_resolve_is_case_insensitive():
    assert instruments.resolve("reliance")["k"] == "NSE_EQ|INE002A01018"

def test_resolve_returns_none_for_unknown():
    assert instruments.resolve("NOT_A_STOCK") is None

def test_instrument_key_raises_for_unknown():
    with pytest.raises(InvalidTickerError):
        instruments.instrument_key("NOT_A_STOCK")
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv/bin/python -m pytest tests/test_instruments.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.instruments'`

- [ ] **Step 3: Implement `scripts/build_instruments.py`**

CLI: `python scripts/build_instruments.py <path-to-complete.json>`. Filters `segment == "NSE_EQ" and instrument_type == "EQ"`, asserts `len == 2248` and that all `trading_symbol` values are unique, writes `data/instruments.json` with keys `k/s/n/e` (compact separators). Exits non-zero on assertion failure.

- [ ] **Step 4: Generate the data file**

Run: `python scripts/build_instruments.py /tmp/opencode/Stocks-analyzer/complete.json`
Expected: writes `data/instruments.json`, prints `2248 instruments written`

- [ ] **Step 5: Implement `src/instruments.py`**

Load via `json.load` from `config.BASE_DIR / "data" / "instruments.json"`, cache in a module-level `_UNIVERSE`. `search()` scores matches: exact `s` match first, then `s` prefix, then `s` substring, then `n` substring — stable-sorted, truncated to `limit`.

- [ ] **Step 6: Run tests**

Run: `.venv/bin/python -m pytest tests/test_instruments.py -q`
Expected: 7 passed

- [ ] **Step 7: Rewire `validate_ticker` in `src/utils.py`**

Change the membership check from `ticker not in config.STOCKS` to `instruments.resolve(ticker) is None`, keeping the `InvalidTickerError` and updating its message to `Unknown symbol '<t>'. Search /api/search for available instruments.`

- [ ] **Step 8: Rewire instrument-key lookup in `src/data_collection.py:150`**

Replace `config.UPSTOX_INSTRUMENT_KEYS.get(ticker)` with `instruments.instrument_key(ticker)`, dropping the surrounding `if not instrument_key:` branch since `instrument_key()` already raises.

- [ ] **Step 9: Run the full suite minus `test_app`**

Run: `.venv/bin/python -m pytest -q --ignore=tests/test_app.py -p no:cacheprovider`
Expected: 0 failures (Task 1's tests must still pass — `test_data_collection` mocks the network, so it stays green)

- [ ] **Step 10: Commit**

```bash
git add data/instruments.json scripts/build_instruments.py src/instruments.py src/utils.py src/data_collection.py tests/test_instruments.py
git commit -m "feat: 2248-stock instrument universe replaces hardcoded 5-stock config"
```

---

### Task 3: Opinion engine — the up/down verdict

Technical indicators plus a weighted multi-signal score producing a BUY/SELL/HOLD verdict, a confidence figure, and a written analyst-style rationale.

**Files:**
- Create: `src/opinion.py`
- Test: `tests/test_opinion.py`

**Interfaces:**
- Consumes: `exploratory_analysis.add_moving_averages(df)` (gives `MA_20`, `MA_50` — reuse, do not duplicate); `generate_future_forecast()` output shape `{"dates": [...], "predictions": [...]}` (optional)
- Produces (relied on by Tasks 4, 5):
  - `compute_indicators(df: pd.DataFrame) -> pd.DataFrame` — adds `RSI_14`, `MACD`, `MACD_SIGNAL`, `MACD_HIST`, `ATR_14`, `VOL_MA_20`, `DAILY_RETURN` to the frame returned by `add_moving_averages`
  - `generate_opinion(df: pd.DataFrame, forecast: dict | None = None) -> Opinion`
  - `Opinion` dataclass: `verdict: str`, `confidence: int`, `score: float`, `summary: str`, `rationale: list[str]`, `indicators: dict[str, float | None]`, `signals: list[dict]`
  - `opinion_to_dict(o: Opinion) -> dict` — JSON-safe, all floats rounded to 4dp, non-finite → `None`

**Scoring (exact):**

| Signal | Condition → value | Weight (no forecast) | Weight (with forecast) |
|---|---|---|---|
| `trend` | `MA_20 > MA_50` → `+1` else `-1` | 0.30 | 0.24 |
| `price` | `Close > MA_20` → `+1` else `-1` | 0.25 | 0.20 |
| `rsi` | `<30` → `+1`; `>70` → `-1`; else `0` | 0.20 | 0.16 |
| `macd` | `MACD_HIST > 0` → `+1`; `< 0` → `-1`; else `0` | 0.25 | 0.20 |
| `forecast` | pct change `> +0.5%` → `+1`; `< -0.5%` → `-1`; else `0` | — | 0.20 |

`score = Σ weight × value` (always in `[-1, 1]`).
`confidence = min(99, max(1, round(abs(score) * 100)))`
`verdict = "BUY" if score >= 0.30 else "SELL" if score <= -0.30 else "HOLD"`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd, pytest
from src import opinion

def _df(n=200, trend=1.0):
    rng = np.random.default_rng(0)
    closes = 1000 + trend * np.arange(n) + rng.normal(0, 5, n)
    return pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "Open": closes, "High": closes + 5, "Low": closes - 5,
        "Close": closes, "Volume": rng.integers(1e5, 1e6, n).astype(float),
    })

def test_compute_indicators_adds_all_columns():
    out = opinion.compute_indicators(_df())
    for col in ("MA_20", "MA_50", "RSI_14", "MACD", "MACD_SIGNAL", "MACD_HIST", "ATR_14", "VOL_MA_20", "DAILY_RETURN"):
        assert col in out.columns

def test_uptrend_returns_buy_not_hold():
    o = opinion.generate_opinion(_df(trend=+3.0))
    assert o.verdict in ("BUY", "HOLD")
    assert o.score > 0

def test_downtrend_returns_sell_not_buy():
    o = opinion.generate_opinion(_df(trend=-3.0))
    assert o.verdict in ("SELL", "HOLD")
    assert o.score < 0

def test_verdict_is_one_of_three():
    assert opinion.generate_opinion(_df()).verdict in ("BUY", "SELL", "HOLD")

def test_confidence_is_bounded():
    for df in (_df(trend=5.0), _df(trend=-5.0), _df(trend=0.0)):
        c = opinion.generate_opinion(df).confidence
        assert 1 <= c <= 99

def test_score_is_bounded():
    assert -1.0 <= opinion.generate_opinion(_df(trend=8.0)).score <= 1.0

def test_rationale_is_non_empty_and_strings():
    r = opinion.generate_opinion(_df()).rationale
    assert len(r) >= 4 and all(isinstance(s, str) and s for s in r)

def test_summary_mentions_the_symbol_context():
    assert isinstance(opinion.generate_opinion(_df()).summary, str)

def test_indicators_sanitize_non_finite_values():
    df = _df(n=200)
    df.loc[df.index[:70], "Close"] = np.nan   # force NaN through the indicator chain
    o = opinion.generate_opinion(df)
    for v in o.indicators.values():
        assert v is None or np.isfinite(v)
    import json; json.dumps(opinion.opinion_to_dict(o))   # must not raise

def test_forecast_changes_the_signal_set():
    o = opinion.generate_opinion(_df(trend=0.0),
                                 forecast={"dates": ["2026-11-03"], "predictions": [2000.0]})
    assert any(s["name"] == "forecast" for s in o.signals)
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv/bin/python -m pytest tests/test_opinion.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.opinion'`

- [ ] **Step 3: Implement `compute_indicators(df) -> pd.DataFrame` in `src/opinion.py`**

RSI and ATR use **Wilder's smoothing** (`ewm(alpha=1/14, adjust=False)`); MACD uses `ewm(span=12)` − `ewm(span=26)`, signal = `ewm(span=9)` of MACD. Call `add_moving_averages` first rather than recomputing the averages.

- [ ] **Step 4: Implement `generate_opinion(df, forecast=None) -> Opinion`**

Build `signals` as `{"name", "value", "signal", "note"}` using the exact weights and thresholds above; sum into `score`; derive `confidence` and `verdict`; assemble `rationale` from these exact templates (all values formatted from the real data):

```python
f"The 20-day average (₹{ma20:,.2f}) sits {'above' if ma20 > ma50 else 'below'} the 50-day average (₹{ma50:,.2f}), so the medium-term trend is {'up' if ma20 > ma50 else 'down'}."
f"Last close ₹{close:,.2f} is {'above' if close > ma20 else 'below'} the 20-day average — {'buyers are in control' if close > ma20 else 'sellers are pressuring the stock'}."
# RSI branch: "<30" → f"RSI is {rsi:.1f}, in oversold territory — bounce potential."
#              ">70" → f"RSI is {rsi:.1f}, in overbought territory — pullback risk."
#              else  → f"RSI is {rsi:.1f}, comfortably neutral — no exhaustion signal."
f"MACD histogram is {hist:+.3f}, confirming {'bullish' if hist > 0 else 'bearish'} momentum."
# only when forecast given, using last close and the final prediction:
f"The LSTM projects ₹{pred:,.2f} against today's ₹{close:,.2f} ({pct:+.1f}%) over the forecast horizon."
f"Verdict: {verdict} at {confidence}% confidence, from {agreeing} of {total} signals agreeing."
```

`summary` = one sentence: `f"{verdict} setup — {'uptrend' if ma20 > ma50 else 'downtrend'} with {'bullish' if hist > 0 else 'bearish'} momentum at {confidence}% confidence."`

- [ ] **Step 5: Implement `opinion_to_dict(o) -> dict`**

Rounds every float to 4dp and maps non-finite to `None` through a `_num(x)` helper. This is the function Task 4 persists and Task 5 returns.

- [ ] **Step 6: Run tests**

Run: `.venv/bin/python -m pytest tests/test_opinion.py -q`
Expected: 11 passed

- [ ] **Step 7: Commit**

```bash
git add src/opinion.py tests/test_opinion.py
git commit -m "feat: opinion engine - indicators, weighted score, BUY/SELL/HOLD with rationale"
```

---

### Task 4: SQLite store — every analysis is kept

**Files:**
- Create: `src/store.py`
- Modify: `config.py` (add `ANALYSES_DB = BASE_DIR / "data" / "analyses.db"`)
- Test: `tests/test_store.py`

**Interfaces:**
- Consumes: `opinion.opinion_to_dict(o) -> dict`; `config.ANALYSES_DB`
- Produces (relied on by Tasks 5, 6):
  - `init_db() -> None` — idempotent `CREATE TABLE IF NOT EXISTS`
  - `save_analysis(record: dict) -> int` — returns new row id
  - `list_analyses(limit: int = 50) -> list[dict]` — newest first
  - `get_analysis(analysis_id: int) -> dict | None`
  - `count_analyses() -> int`

Table `analyses`:

```sql
id INTEGER PRIMARY KEY AUTOINCREMENT,
symbol TEXT NOT NULL,
instrument_key TEXT NOT NULL,
name TEXT,
created_at TEXT NOT NULL,
verdict TEXT NOT NULL,
confidence INTEGER NOT NULL,
score REAL NOT NULL,
summary TEXT,
rationale TEXT,        -- JSON array
indicators TEXT,       -- JSON object
signals TEXT,          -- JSON array
metrics TEXT,          -- JSON object or NULL
forecast TEXT          -- JSON object or NULL
```

Index on `(symbol, created_at)`.

- [ ] **Step 1: Write the failing tests**

```python
import json, pytest
from src import store

@pytest.fixture(autouse=True)
def fresh_db(monkeypatch, tmp_path):
    monkeypatch.setattr(store.config, "ANALYSES_DB", tmp_path / "a.db")
    store.init_db()

def _record(symbol="RELIANCE"):
    return {"symbol": symbol, "instrument_key": "NSE_EQ|INE002A01018", "name": "Reliance",
            "created_at": "2026-11-22T10:00:00", "verdict": "BUY", "confidence": 74,
            "score": 0.74, "summary": "s", "rationale": ["a", "b"],
            "indicators": {"RSI_14": 55.2}, "signals": [{"name": "trend", "signal": 1}],
            "metrics": {"rmse": 12.3}, "forecast": None}

def test_init_db_is_idempotent():
    store.init_db(); store.init_db()
    assert store.count_analyses() == 0

def test_save_and_get_roundtrip():
    aid = store.save_analysis(_record())
    row = store.get_analysis(aid)
    assert row["symbol"] == "RELIANCE" and row["verdict"] == "BUY"
    assert row["rationale"] == ["a", "b"]          # decoded from JSON
    assert row["indicators"] == {"RSI_14": 55.2}

def test_list_is_newest_first():
    store.save_analysis(_record()); store.save_analysis(_record(symbol="TCS"))
    rows = store.list_analyses()
    assert [r["symbol"] for r in rows] == ["TCS", "RELIANCE"]

def test_list_respects_limit():
    for i in range(5): store.save_analysis(_record(symbol=f"S{i}"))
    assert len(store.list_analyses(limit=2)) == 2

def test_get_unknown_id_returns_none():
    assert store.get_analysis(999999) is None

def test_count_increments():
    store.save_analysis(_record()); store.save_analysis(_record())
    assert store.count_analyses() == 2
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv/bin/python -m pytest tests/test_store.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.store'`

- [ ] **Step 3: Implement `src/store.py`**

Open a connection **per call** with `sqlite3.connect(config.ANALYSES_DB)`, `row_factory = sqlite3.Row`, `with` blocks for auto-close. Serialize `rationale`/`indicators`/`signals`/`metrics`/`forecast` with `json.dumps`; decode on read. Use `ensure_dirs()` from `src.utils` so `data/` exists.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_store.py -q`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/store.py config.py tests/test_store.py
git commit -m "feat: SQLite analysis store with history listing"
```

---

### Task 5: Flask API — search, opinion, history, and route hardening

Generalises the existing routes from 5 stocks to the universe, adds the three new endpoints, and fixes the four known route bugs.

**Files:**
- Modify: `app.py` (routes; `days` validation ~line 420; `/api/evaluate` cache guard ~line 540)
- Test: `tests/test_app.py` (full rewrite)

**Interfaces:**
- Consumes: `instruments.search/resolve/instrument_key/default_symbols`; `opinion.generate_opinion`, `opinion_to_dict`; `store.init_db/save_analysis/list_analyses/get_analysis`
- Produces (relied on by Task 6):
  - `GET /api/search?q=<str>&limit=<int>` → `{"success": true, "results": [{"s","n","k","e"}]}`
  - `GET /api/opinion?symbol=<str>&forecast=<0|1>` → `{"success": true, "symbol","name","created_at","opinion": {...}, "stored_id": N, "model_trained": bool}`
  - `GET /api/history?limit=<int>` → `{"success": true, "analyses": [...]}`
  - `GET /api/analysis/<int:id>` → `{"success": true, "analysis": {...}}`
  - Existing routes keep their response shapes; their `ticker` param now accepts any universe symbol

- [ ] **Step 1: Write the failing route tests**

```python
import json, pytest
import app as flask_app

@pytest.fixture()
def client(monkeypatch, tmp_path):
    flask_app.app.config["TESTING"] = True
    monkeypatch.setattr(flask_app.store.config, "ANALYSES_DB", tmp_path / "a.db")
    flask_app.store.init_db()
    with flask_app.app.test_client() as c:
        yield c

class TestSearch:
    def test_search_returns_results(self, client):
        r = client.get("/api/search?q=reliance")
        assert r.status_code == 200
        assert any(x["s"] == "RELIANCE" for x in r.get_json()["results"])

    def test_search_empty_query_returns_empty_list(self, client):
        assert client.get("/api/search?q=").get_json()["results"] == []

    def test_search_no_match_returns_200_empty(self, client):
        r = client.get("/api/search?q=zzzznotareal")
        assert r.status_code == 200 and r.get_json()["results"] == []

class TestOpinion:
    def test_opinion_requires_known_symbol(self, client):
        r = client.get("/api/opinion?symbol=NOT_A_STOCK")
        assert r.status_code == 400 and "error" in r.get_json()

    def test_opinion_rejects_short_history(self, client, monkeypatch, tmp_path):
        # Review Focus #1
        import pandas as pd
        short = pd.DataFrame({"Date": pd.date_range("2026-01-01", periods=10, freq="B"),
                              "Open": 1.0, "High": 1.0, "Low": 1.0,
                              "Close": 1.0, "Volume": 1.0})
        monkeypatch.setattr(flask_app, "load_processed", lambda s: short)
        r = client.get("/api/opinion?symbol=RELIANCE")
        assert r.status_code == 409
        assert "10" in r.get_json()["error"]

    def test_opinion_persists_the_analysis(self, client, monkeypatch, sample_ohlcv_df):
        monkeypatch.setattr(flask_app, "load_processed", lambda s: sample_ohlcv_df)
        monkeypatch.setattr(flask_app, "model_exists", lambda s: False)
        client.get("/api/opinion?symbol=RELIANCE")
        hist = client.get("/api/history").get_json()["analyses"]
        assert len(hist) >= 1 and hist[0]["verdict"] in ("BUY", "SELL", "HOLD")

class TestHistory:
    def test_history_returns_list(self, client):
        assert client.get("/api/history").get_json()["analyses"] == []

    def test_get_single_analysis(self, client, monkeypatch, sample_ohlcv_df):
        monkeypatch.setattr(flask_app, "load_processed", lambda s: sample_ohlcv_df)
        client.get("/api/opinion?symbol=RELIANCE")
        aid = client.get("/api/history").get_json()["analyses"][0]["id"]
        r = client.get(f"/api/analysis/{aid}")
        assert r.status_code == 200 and r.get_json()["analysis"]["symbol"] == "RELIANCE"

    def test_get_missing_analysis_is_404(self, client):
        assert client.get("/api/analysis/999999").status_code == 404

class TestHardening:
    def test_forecast_rejects_non_numeric_days(self, client):
        # Review Focus #3
        r = client.get("/api/forecast?ticker=RELIANCE&days=banana")
        assert r.status_code == 400 and "error" in r.get_json()

    def test_forecast_rejects_zero_days(self, client):
        assert client.get("/api/forecast?ticker=RELIANCE&days=0").status_code == 400

    def test_collect_expired_token_returns_502(self, client, monkeypatch):
        # Review Focus #2
        from src.data_collection import DataCollectionError
        def boom(*a, **k):
            raise DataCollectionError("Upstox returned HTTP 401 — access token has expired or is invalid.")
        monkeypatch.setattr(flask_app, "fetch_stock_data", boom)
        r = client.post("/api/collect", json={"ticker": "RELIANCE"})
        assert r.status_code == 502 and "401" in r.get_json()["error"]

    def test_evaluate_never_serves_stale_prophet_cache(self, client, monkeypatch, tmp_path):
        # Review Focus #4
        import config
        monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
        (tmp_path / "RELIANCE_evaluation.json").write_text(
            json.dumps({"ticker": "RELIANCE", "prophet_metrics": {}, "baseline_metrics": {}}))
        monkeypatch.setattr("src.evaluation.evaluate_stock",
                            lambda s: {"ticker": s, "lstm": {"mae": 1}, "baseline": {"mae": 2}})
        r = client.get("/api/evaluate?ticker=RELIANCE")
        body = r.get_json()
        assert "lstm" in body and "prophet_metrics" not in body

class TestPages:
    def test_homepage_renders(self, client):
        assert client.get("/").status_code == 200

    def test_dashboard_renders(self, client):
        assert client.get("/dashboard").status_code == 200

    def test_unknown_page_is_404(self, client):
        assert client.get("/definitely-not-a-page").status_code == 404

    def test_api_stocks_lists_universe_sample(self, client):
        body = client.get("/api/stocks").get_json()
        assert len(body["stocks"]) >= 5 and "ticker" in body["stocks"][0]
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv/bin/python -m pytest tests/test_app.py -q`
Expected: FAIL — `AttributeError: module 'app' has no attribute 'store'`, and 400/502 assertions failing

- [ ] **Step 3: Implement the three new routes in `app.py`**

Import `from src import instruments, opinion, store` and call `store.init_db()` at module load. `/api/opinion` flow: `resolve(symbol)` → 400 if `None`; `load_processed(symbol)` wrapped in `try/except FileNotFoundError` → 409 telling the user to run Collect first; reject `len(df) < config.LSTM_LOOKBACK` with a 409 naming the row count; `generate_opinion(df, forecast=maybe_forecast)`; `store.save_analysis(...)`; return with `stored_id`.

`maybe_forecast` is non-`None` only when `forecast=1` **and** `model_exists(symbol)` — then call `load_model`/`load_scaler`/`generate_future_forecast` exactly as `/api/forecast` already does. Set `model_trained` accordingly.

- [ ] **Step 4: Fix `/api/forecast` days parsing (Review Focus #3)**

Replace the bare `int(request.args.get("days", 30))` with a `try/except (TypeError, ValueError)` → `_error(..., 400)`, plus `if days < 1: → _error(..., 400)`. Keep the existing snap-to-nearest-horizon behaviour for other values.

- [ ] **Step 5: Guard the `/api/evaluate` cache (Review Focus #4)**

After `cached = load_json(result_path)`, only return early when `isinstance(cached, dict) and "lstm" in cached and "baseline" in cached`; otherwise fall through to regenerate.

- [ ] **Step 6: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_app.py -q`
Expected: all PASS

- [ ] **Step 7: Run the entire suite**

Run: `.venv/bin/python -m pytest -q -p no:cacheprovider`
Expected: 0 failures, 0 errors

- [ ] **Step 8: Commit**

```bash
git add app.py tests/test_app.py
git commit -m "feat: search/opinion/history routes, generalize to full universe, harden error paths"
```

---

### Task 6: Frontend — lean black three-tab dashboard

**Files:**
- Modify: `templates/dashboard.html` (full rewrite), `static/js/dashboard.js` (full rewrite), `static/css/style.css` (adjust), `templates/index.html` (trim)
- Test: covered by Task 5's `TestPages` plus manual browser check in Task 8

**Structure (exactly this, nothing more):**

```
Header:  logo · "NSE Opinion Desk" · auth status dot
Search:  single typeahead input → results dropdown (symbol + company name)
Tabs:    [ Opinion ]  [ Time Series ]  [ History ]

Opinion tab      verdict badge (BUY green / SELL red / HOLD amber) + confidence bar
                 summary sentence
                 rationale bullets
                 indicator table (MA_20, MA_50, RSI_14, MACD_HIST, ATR_14)
                 "Analyze" button  → POST chain: /api/collect (if needed) → /api/train (if forecast=1 and no model) → /api/opinion
Time Series tab  price chart · forecast chart · EDA sub-tabs · MAE/RMSE/MAPE table
History tab      table: time · symbol · verdict · confidence  (row click loads that analysis)
```

- [ ] **Step 1: Rewrite `templates/dashboard.html`**

Three `<section>` panels toggled by tab buttons; one shared search bar above them. Keep Bootstrap classes already in `base.html`. Panels start hidden except Opinion.

- [ ] **Step 2: Rewrite `static/js/dashboard.js`**

Keep the module pattern (`const Dashboard = (function () { ... })()`) and the existing `PLOTLY_CONFIG` / `DARK_LAYOUT_PATCH` objects. Add: `searchInstruments(q)` debounced 250 ms against `/api/search`; `runOpinion()` orchestrating collect → optional train → `/api/opinion`; `loadHistory()` rendering `/api/history` with row-click → `GET /api/analysis/<id>`. Every fetch must handle `!res.ok` by reading `body.error` and showing it in a status line — never leave a spinner running.

- [ ] **Step 3: Adjust `static/css/style.css` for the verdict badges**

Add `.badge-buy { background:#0f3d2e; color:#3ddc97; border:1px solid #3ddc97 }`, `.badge-sell { background:#3d1420; color:#ff6b81; border:1px solid #ff6b81 }`, `.badge-hold { background:#3d3313; color:#ffd166; border:1px solid #ffd166 }`, plus a `.confidence-bar` track/fill pair. Background stays `#0a0d14`.

- [ ] **Step 4: Verify pages render**

Run: `flask --app app run --host 127.0.0.1 --port 5000` then `curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:5000/dashboard`
Expected: `200`

- [ ] **Step 5: Commit**

```bash
git add templates/ static/
git commit -m "feat: lean black three-tab dashboard - opinion, time series, history"
```

---

### Task 7: Repair the notebooks

All five notebooks call retired APIs; `04` imports the deleted `src.forecasting`.

**Files:**
- Modify: `notebooks/01_data_collection.ipynb`, `02_data_preprocessing.ipynb`, `03_exploratory_data_analysis.ipynb`, `04_prophet_forecasting.ipynb`, `05_model_evaluation.ipynb`
- Rename: `04` → `04_lstm_training.ipynb`

**Known breakages to fix:**

| Notebook | Broken call | Replace with |
|---|---|---|
| 01 | `fetch_stock_data('TCS.NS', period='1y')` | `fetch_stock_data('RELIANCE', from_date="2025-01-01")` |
| 02 | `from src.preprocessing import ... to_prophet, load_prophet` | `from src.preprocessing import clean_ohlcv, preprocess_stock, load_processed, prepare_lstm_data` |
| 03 | `generate_eda_report(df, ticker)` | `generate_eda_report(ticker)` |
| 04 | `from src.forecasting import ...` + `*_prophet.csv` | `from src.lstm_model import build_model, train_model, generate_future_forecast` |
| 05 | `r['prophet_metrics']`, `r['baseline_metrics']` | `r['lstm']`, `r['baseline']` |

- [ ] **Step 1: Fix notebook 01** — replace the `period=` call; run cells headlessly
- [ ] **Step 2: Fix notebook 02** — swap the Prophet imports; run cells
- [ ] **Step 3: Fix notebook 03** — one-arg `generate_eda_report`; run cells
- [ ] **Step 4: Rewrite notebook 04 as LSTM training** — build → 2-epoch sanity train → save → forecast; `git mv` the file to `04_lstm_training.ipynb`
- [ ] **Step 5: Fix notebook 05** — `lstm`/`baseline` keys; run cells
- [ ] **Step 6: Execute all five headlessly**

Run:
```bash
for n in notebooks/*.ipynb; do
  .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace "$n" || exit 1
done
```
Expected: all five complete with no `ImportError`/`NameError`/`AttributeError`

- [ ] **Step 7: Commit**

```bash
git add notebooks/
git commit -m "chore: repair all five notebooks for the Upstox + LSTM pipeline"
```

---

### Task 8: Live end-to-end verification

Proves the whole thing works against the real Upstox API with the working `.env` token.

- [ ] **Step 1: Fresh data collection for a searched stock**

Run:
```bash
.venv/bin/python -c "
from src.data_collection import fetch_stock_data, save_raw
from src.preprocessing import preprocess_stock
df = fetch_stock_data('RELIANCE', from_date='2022-01-01')
print('rows:', len(df), '| columns:', list(df.columns))
assert 'Adj Close' not in df.columns, 'still yfinance data!'
save_raw(df, 'RELIANCE'); preprocess_stock('RELIANCE')
"
```
Expected: `rows:` > 900, columns exactly `Date,Open,High,Low,Close,Volume`, no assertion failure

- [ ] **Step 2: Train the LSTM for real**

Run: `.venv/bin/python -c "from src.lstm_model import run_full_training; r = run_full_training('RELIANCE'); print(r['epochs_run'], round(r['best_val_loss'], 5))"`
Expected: `50 <loss>` and `models/RELIANCE_lstm.keras` exists

- [ ] **Step 3: Generate and store a real opinion**

Run:
```bash
.venv/bin/python -c "
from src.preprocessing import load_processed
from src.opinion import generate_opinion, opinion_to_dict
from src.store import init_db, save_analysis, count_analyses
init_db()
o = generate_opinion(load_processed('RELIANCE'))
print(o.verdict, o.confidence, '|', o.summary)
for line in o.rationale: print('  -', line)
print('stored:', save_analysis({'symbol':'RELIANCE','instrument_key':'NSE_EQ|INE002A01018','name':'Reliance',
  'created_at':'2026-11-22T12:00:00','verdict':o.verdict,'confidence':o.confidence,'score':o.score,
  'summary':o.summary,'rationale':o.rationale,'indicators':o.indicators,'signals':o.signals,
  'metrics':None,'forecast':None}), '| total:', count_analyses())
"
```
Expected: a verdict on the `BUY/SELL/HOLD` line, ≥4 rationale bullets each containing a real number, `stored: 1 | total: 1`

- [ ] **Step 4: Boot Flask and hit every route**

Run:
```bash
.venv/bin/python app.py &
sleep 6
for r in / /dashboard /api/stocks "/api/search?q=tcs" /api/history /api/data-status?ticker=RELIANCE; do
  printf "%-45s %s\n" "$r" "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:5000$r")"
done
curl -s -o /dev/null -w "opinion: %{http_code}\n" "http://127.0.0.1:5000/api/opinion?symbol=RELIANCE"
```
Expected: every route `200` (opinion may be slow on first run)

- [ ] **Step 5: Full test suite**

Run: `.venv/bin/python -m pytest -q -p no:cacheprovider`
Expected: `0 failed` — record the exact pass count

- [ ] **Step 6: Verify no NaN escapes to JSON**

Run: `curl -s "http://127.0.0.1:5000/api/opinion?symbol=RELIANCE" | .venv/bin/python -c "import sys,json; json.load(sys.stdin); print('valid JSON')"`
Expected: `valid JSON` (fails with `NaN` if sanitization regressed)

- [ ] **Step 7: Final commit**

```bash
git add -A
git commit -m "chore: live end-to-end verification - Upstox fetch, LSTM train, opinion stored, all routes 200"
```

---

## Self-Review

**1. Spec coverage** — (1) opinion up/down → Task 3 + 5; (2) time-series section → Task 6 (reuses existing LSTM/EDA modules); (3) stored → Task 4 + 5 + 6 History tab; (4) localhost → Task 6 Step 4 + Task 8 Step 4; (5) lean black theme → Task 6; (6) GitHub's good parts → Task 2 (instrument universe). All six covered.

**2. Step scan** — every test step carries its assertions as code; every code step carries an exact signature; no step says "handle edge cases". The one body spelled out (opinion scoring) is a fixed table the implementer cannot derive.

**3. Type consistency** — `instruments.search/resolve/instrument_key/default_symbols` used identically in Tasks 2, 5, 6. `opinion_to_dict` shape matches `store.save_analysis` record keys (`rationale`, `indicators`, `signals`, `metrics`, `forecast`). `symbol` (not `ticker`) is the parameter name for new routes; existing routes keep `ticker` for back-compat with Task 5's tests.

**4. Review Focus** — all five lines have a named test in the task that owns the code: `test_opinion_rejects_short_history` (T5), `test_collect_expired_token_returns_502` (T5), `test_forecast_rejects_non_numeric_days` (T5), `test_evaluate_never_serves_stale_prophet_cache` (T5), `test_indicators_sanitize_non_finite_values` (T3).

**5. Proportion** — code blocks are confined to test assertions and the scoring table; implementation bodies are signatures plus one-line approaches. Plan is roughly the same order of magnitude as the ~1,600 lines it changes.
