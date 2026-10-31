"""
Central configuration for the Stock Market Forecast project.

Everything that a user might reasonably want to change (stocks, time range,
forecast horizons, train/test split ratio, Prophet seasonality settings) is
defined here ONCE so that modules never hard-code magic numbers.

Inputs : none (import-time constants, plus optional .env overrides)
Outputs: plain Python constants used by every other module.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths - all relative to the project root, whatever machine we run on.
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"           # raw CSVs straight from yfinance
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"  # cleaned + Prophet-format CSVs
MODELS_DIR = BASE_DIR / "models"                    # joblib-saved Prophet models
FIGURES_DIR = BASE_DIR / "reports" / "figures"      # EDA charts (HTML + PNG)
RESULTS_DIR = BASE_DIR / "reports" / "results"      # evaluation metrics JSON

TEMPLATE_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# ---------------------------------------------------------------------------
# Stock universe - NSE-listed companies available on Yahoo Finance.
# Yahoo ticker format: <SYMBOL>.NS  (".NS" = National Stock Exchange of India)
# ---------------------------------------------------------------------------
STOCKS = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
}

# ---------------------------------------------------------------------------
# Data collection defaults
# ---------------------------------------------------------------------------
DEFAULT_PERIOD = "5y"        # yfinance period string: 5 years of daily data
MIN_RECORDS = 30             # refuse to forecast a series shorter than this
DEFAULT_INTERVAL = "1d"      # daily bars

# ---------------------------------------------------------------------------
# Train / test split - CHRONOLOGICAL, never random (time-series rule).
# First TRAIN_RATIO of rows -> training, last (1 - TRAIN_RATIO) -> test.
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.8

# ---------------------------------------------------------------------------
# Forecast horizons offered to the user (in business days)
# ---------------------------------------------------------------------------
FORECAST_HORIZONS = [7, 30, 60]

# ---------------------------------------------------------------------------
# Prophet model settings
# ---------------------------------------------------------------------------
PROPHET_SETTINGS = {
    # Stock prices have a strong weekly rhythm (Mon-Fri trading), a possible
    # yearly rhythm (festival/budget seasons), and an additive trend.
    "weekly_seasonality": True,
    "yearly_seasonality": True,
    "daily_seasonality": False,   # daily bars -> no intraday seasonality
    "seasonality_mode": "additive",
    # Uncertainty interval: Prophet returns yhat_lower / yhat_upper.
    "interval_width": 0.95,       # 95% uncertainty interval
}

# ---------------------------------------------------------------------------
# Optional .env overrides (never required - sensible defaults above)
# ---------------------------------------------------------------------------
load_dotenv(BASE_DIR / ".env")
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "1") == "1"
