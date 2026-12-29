"""
Instrument universe — search and resolve any NSE equity.

Data source: data/instruments.json, a compact extract of Upstox's full
instrument dump (segment == "NSE_EQ" and instrument_type == "EQ").
Each entry: {"k": instrument_key, "s": symbol, "n": name, "e": exchange}

The symbol ("s") is unique across the whole file, so it doubles as the
storage key for CSVs, models and analysis rows.
"""
from __future__ import annotations

import json
from functools import lru_cache

import config
from src.utils import InvalidTickerError

UNIVERSE_PATH = config.BASE_DIR / "data" / "instruments.json"

# Large caps the app opens on before the user searches.
FEATURED_SYMBOLS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
    "SBIN", "ITC", "LT", "BAJFINANCE", "WIPRO",
]


@lru_cache(maxsize=1)
def load_universe() -> tuple[dict, ...]:
    """Return the full universe as a tuple of dicts (cached)."""
    if not UNIVERSE_PATH.exists():
        raise FileNotFoundError(
            f"{UNIVERSE_PATH} is missing. Regenerate it with: "
            "python scripts/build_instruments.py <path-to-complete.json>"
        )
    with open(UNIVERSE_PATH, encoding="utf-8") as fh:
        return tuple(json.load(fh))


def resolve(symbol: str) -> dict | None:
    """Exact (case-insensitive) symbol lookup, or None."""
    if not symbol:
        return None
    want = symbol.strip().upper()
    for row in load_universe():
        if row["s"] == want:
            return row
    return None


def instrument_key(symbol: str) -> str:
    """Symbol -> Upstox instrument key. Raises InvalidTickerError if unknown."""
    row = resolve(symbol)
    if row is None:
        raise InvalidTickerError(
            f"Unknown symbol '{symbol}'. Use /api/search to find available instruments."
        )
    return row["k"]


def search(query: str, limit: int = 20) -> list[dict]:
    """
    Substring search over symbol then company name, case-insensitive.

    Ranking: exact symbol, symbol prefix, symbol substring, name substring.
    """
    q = (query or "").strip().upper()
    if not q:
        return []

    exact, prefix, in_sym, in_name = [], [], [], []
    for row in load_universe():
        sym, name = row["s"], row["n"].upper()
        if sym == q:
            exact.append(row)
        elif sym.startswith(q):
            prefix.append(row)
        elif q in sym:
            in_sym.append(row)
        elif q in name:
            in_name.append(row)

    return (exact + prefix + in_sym + in_name)[:limit]


def default_symbols(limit: int = 10) -> list[str]:
    """
    Symbols shown before the user searches.

    Prefers a curated list of large caps (the ones a demo should open on);
    falls back to alphabetical if any are missing from the universe.
    """
    universe = {r["s"] for r in load_universe()}
    featured = [s for s in FEATURED_SYMBOLS if s in universe]
    if len(featured) >= limit:
        return featured[:limit]
    rest = sorted(universe - set(featured))
    return (featured + rest)[:limit]


def name_of(symbol: str) -> str:
    """Company name for a symbol, or the symbol itself when unknown."""
    row = resolve(symbol)
    return row["n"] if row else symbol
