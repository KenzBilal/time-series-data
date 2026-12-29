"""
Central configuration — Time Series Data: Upstox API V3 + Keras LSTM
=============================================================================
All project-wide constants live here. Import this module anywhere you need
a path, a setting, or an API URL. Never hard-code values in other modules.

Inputs : .env file (optional — sensible defaults exist for every setting)
Outputs: plain Python constants consumed by all other modules
"""
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths — all relative to the project root
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATA_RAW_DIR       = BASE_DIR / "data"    / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data"    / "processed"
MODELS_DIR         = BASE_DIR / "models"
FIGURES_DIR        = BASE_DIR / "reports" / "figures"
RESULTS_DIR        = BASE_DIR / "reports" / "results"
ANALYSES_DB        = BASE_DIR / "data" / "analyses.db"   # stored opinions
TEMPLATE_DIR       = BASE_DIR / "templates"
STATIC_DIR         = BASE_DIR / "static"

# ---------------------------------------------------------------------------
# Upstox API V3 endpoints
# ---------------------------------------------------------------------------
UPSTOX_BASE_URL    = "https://api.upstox.com"
UPSTOX_AUTH_URL    = "https://api.upstox.com/v2/login/authorization/dialog"
UPSTOX_TOKEN_URL   = "https://api.upstox.com/v2/login/authorization/token"
# V3 historical candle: /v3/historical-candle/{key}/{unit}/{interval}/{to}/{from}
UPSTOX_HISTORY_URL = "https://api.upstox.com/v3/historical-candle"

# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
DEFAULT_FROM_DATE = "2022-01-01"   # start of data window (2+ years)
MIN_RECORDS = 100                  # minimum rows required for training

# ---------------------------------------------------------------------------
# LSTM hyperparameters
# ---------------------------------------------------------------------------
LSTM_LOOKBACK         = 60     # sliding window: 60 previous trading sessions
LSTM_EPOCHS           = 50
LSTM_BATCH_SIZE       = 32
LSTM_VALIDATION_SPLIT = 0.1   # 10% of training data used for val loss
LSTM_PATIENCE         = 10    # EarlyStopping: stop if no improvement for N epochs
TRAIN_RATIO           = 0.8   # chronological 80/20 train-test split

# ---------------------------------------------------------------------------
# Forecast horizons offered to the user (in trading sessions)
# ---------------------------------------------------------------------------
FORECAST_HORIZONS = [7, 30, 60]

# ---------------------------------------------------------------------------
# .env overrides — loaded after all defaults are set
# ---------------------------------------------------------------------------
load_dotenv(BASE_DIR / ".env")

FLASK_HOST       = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT       = int(os.getenv("FLASK_PORT", "5000"))
FLASK_DEBUG      = os.getenv("FLASK_DEBUG", "0") == "1"
FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)

UPSTOX_API_KEY      = os.getenv("UPSTOX_API_KEY", "")
UPSTOX_API_SECRET   = os.getenv("UPSTOX_API_SECRET", "")
UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_REDIRECT_URI = os.getenv(
    "UPSTOX_REDIRECT_URI", "http://127.0.0.1:5000/auth/callback"
)
