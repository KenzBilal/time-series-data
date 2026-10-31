"""
Shared helper utilities used by every pipeline module.

Responsibilities:
    - ensure_dirs(): create the project folder tree on first run
    - validate_ticker(): reject unknown / malformed stock symbols
    - save_json() / load_json(): persist results (metrics, stats) to disk

Inputs : plain Python values (strings, dicts, pathlib paths)
Outputs: created directories, JSON files, or raised, descriptive exceptions.
"""
import json
from pathlib import Path

import config


class InvalidTickerError(ValueError):
    """Raised when a ticker symbol is not in the configured stock universe."""


def ensure_dirs() -> None:
    """Create every directory the pipeline writes to.

    Safe to call repeatedly (exist_ok=True), so the Flask app calls it at
    startup and each script calls it at import/use time.
    """
    for path in (
        config.DATA_RAW_DIR,
        config.DATA_PROCESSED_DIR,
        config.MODELS_DIR,
        config.FIGURES_DIR,
        config.RESULTS_DIR,
    ):
        Path(path).mkdir(parents=True, exist_ok=True)


def validate_ticker(ticker: str) -> str:
    """Return the normalised ticker if it is in config.STOCKS, else raise.

    Matching is case-insensitive because Yahoo symbols are upper-case but
    users may type lowercase.

    Raises:
        InvalidTickerError: ticker missing, empty, or not in STOCKS.
    """
    if not ticker or not isinstance(ticker, str):
        raise InvalidTickerError(f"Invalid ticker: {ticker!r}")
    normalised = ticker.strip().upper()
    if normalised not in config.STOCKS:
        raise InvalidTickerError(
            f"Unknown ticker {ticker!r}. Supported: {', '.join(config.STOCKS)}"
        )
    return normalised


def save_json(payload: dict, path: str | Path) -> Path:
    """Write *payload* as pretty-printed JSON, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path


def load_json(path: str | Path) -> dict:
    """Read a JSON file written by save_json()."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No JSON file at {path}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
