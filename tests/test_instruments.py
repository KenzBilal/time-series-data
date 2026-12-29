"""Tests for src.instruments — search ranking and symbol lookup."""
import pytest

from src import instruments
from src.utils import InvalidTickerError


def test_exact_match_ranks_first():
    results = instruments.search("TCS", limit=5)
    assert results[0]["s"] == "TCS"


def test_case_insensitive_resolve():
    row = instruments.resolve("reliance")
    assert row is not None
    assert row["s"] == "RELIANCE"
    assert row["k"].startswith("NSE_EQ|")


def test_unknown_instrument_key_raises():
    with pytest.raises(InvalidTickerError):
        instruments.instrument_key("NOTAREALSYMBOL")


def test_default_symbols_non_empty_and_valid():
    syms = instruments.default_symbols(10)
    assert len(syms) == 10
    assert all(instruments.resolve(s) is not None for s in syms)
