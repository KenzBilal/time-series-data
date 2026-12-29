"""
Shared utilities — error classes, directory helpers, validation, JSON I/O.

All other modules import from here to avoid circular dependencies and
to keep cross-cutting concerns in one place.
"""
import json
import logging
import os
from pathlib import Path

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception hierarchy
# ---------------------------------------------------------------------------

class InvalidTickerError(ValueError):
    """Raised when a ticker symbol is not in the supported stock universe."""


class DataError(RuntimeError):
    """Raised for general data problems (missing file, corrupt CSV, etc.)."""


# ---------------------------------------------------------------------------
# Directory management
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    """Create all required project directories if they do not already exist."""
    dirs = [
        config.DATA_RAW_DIR,
        config.DATA_PROCESSED_DIR,
        config.MODELS_DIR,
        config.FIGURES_DIR,
        config.RESULTS_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Ticker validation
# ---------------------------------------------------------------------------

def validate_ticker(ticker: str) -> str:
    """
    Validate that *ticker* exists in the NSE instrument universe.

    Args:
        ticker: Symbol to validate, e.g. 'RELIANCE'.

    Returns:
        The uppercased symbol if valid.

    Raises:
        InvalidTickerError: If the symbol is not in data/instruments.json.

    Why validate early?
        Failing fast with a clear message is better than discovering
        a typo after a slow network call to the Upstox API.
    """
    # Imported inside the function: src.instruments imports this module for
    # InvalidTickerError, so a top-level import would be circular.
    from src.instruments import resolve

    ticker = (ticker or "").strip().upper()
    if resolve(ticker) is None:
        raise InvalidTickerError(
            f"Unknown symbol '{ticker}'. Use /api/search to find available instruments."
        )
    return ticker


# ---------------------------------------------------------------------------
# JSON persistence helpers
# ---------------------------------------------------------------------------

def save_json(payload: dict, path: Path) -> Path:
    """
    Serialise *payload* to a JSON file at *path*, creating parent dirs.

    Args:
        payload: Dictionary to serialise.
        path:    Destination file path (will be created / overwritten).

    Returns:
        The resolved Path of the saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    logger.debug("Saved JSON to %s (%d keys)", path, len(payload))
    return path


def load_json(path: Path) -> dict:
    """
    Load and return JSON from *path*.

    Args:
        path: File path to read.

    Returns:
        Parsed dict.

    Raises:
        FileNotFoundError: If *path* does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
