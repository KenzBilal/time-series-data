"""
Opinion engine — technical indicators -> a BUY / SELL / HOLD verdict.

Pipeline:
    OHLCV frame
        -> compute_indicators()   adds MA_20/MA_50, RSI_14, MACD family,
                                   ATR_14, VOL_MA_20, DAILY_RETURN
        -> generate_opinion()     four/five weighted signals -> score in [-1, 1]
                                   -> verdict, confidence, written rationale
        -> opinion_to_dict()      JSON-safe (finite floats rounded, NaN -> null)

Weights          no forecast   with forecast
  trend (MA20>MA50)   0.30         0.24
  price (Close>MA20)  0.25         0.20
  rsi                 0.20         0.16
  macd histogram      0.25         0.20
  lstm forecast          -         0.20

score >= +0.30 -> BUY, score <= -0.30 -> SELL, otherwise HOLD.
confidence = min(99, max(1, round(|score| * 100))).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import pandas as pd

from src.exploratory_analysis import add_moving_averages

RSI_PERIOD = 14
ATR_PERIOD = 14
BUY_THRESHOLD = 0.30
SELL_THRESHOLD = -0.30

WEIGHTS_NO_FORECAST = {"trend": 0.30, "price": 0.25, "rsi": 0.20, "macd": 0.25}
WEIGHTS_FORECAST = {"trend": 0.24, "price": 0.20, "rsi": 0.16, "macd": 0.20, "forecast": 0.20}


@dataclass
class Opinion:
    verdict: str                       # BUY | SELL | HOLD
    confidence: int                    # 1..99
    score: float                       # -1.0 .. 1.0
    summary: str
    rationale: list[str] = field(default_factory=list)
    indicators: dict = field(default_factory=dict)
    signals: list[dict] = field(default_factory=list)


def _num(x, nd: int = 4) -> float | None:
    """Round a value for JSON; anything non-finite becomes None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _f(x, default: float = 0.0) -> float:
    """Finite float for arithmetic, else *default*."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of *df* with technical indicator columns added.

    RSI and ATR use Wilder's smoothing (alpha = 1/period), which is the
    standard definition. MACD is EMA(12) - EMA(26) with an EMA(9) signal line.
    """
    out = add_moving_averages(df)
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)

    # --- RSI (Wilder) ---
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / RSI_PERIOD, min_periods=RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / RSI_PERIOD, min_periods=RSI_PERIOD, adjust=False).mean()
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    rs = avg_gain / avg_loss.replace(0.0, pd.NA)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)
    rsi = rsi.mask(both_zero, 50.0)
    out["RSI_14"] = rsi.where(avg_gain.notna())

    # --- MACD ---
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    # --- ATR (Wilder) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    out["ATR_14"] = tr.ewm(alpha=1 / ATR_PERIOD, min_periods=ATR_PERIOD, adjust=False).mean()

    # --- volume + returns ---
    out["VOL_MA_20"] = out["Volume"].rolling(window=20).mean()
    out["DAILY_RETURN"] = close.pct_change() * 100.0

    return out


def generate_opinion(df: pd.DataFrame, forecast: dict | None = None) -> Opinion:
    """
    Turn an OHLCV frame into a verdict with a written rationale.

    Args:
        df:      processed OHLCV with at least LSTM_LOOKBACK rows.
        forecast: optional {"dates": [...], "predictions": [...]} from the
                  LSTM; adds a fifth signal and a rationale line.

    Raises:
        ValueError: if the series is too short or the core values are
                    non-finite — the caller maps this to HTTP 409.
    """
    if df is None or len(df) < 50:
        raise ValueError(
            f"Need at least 50 trading rows to form an opinion, got {0 if df is None else len(df)}."
        )

    ind = compute_indicators(df)
    close = _f(ind["Close"].iloc[-1])
    ma20 = _f(ind["MA_20"].iloc[-1], default=float("nan"))
    ma50 = _f(ind["MA_50"].iloc[-1], default=float("nan"))
    rsi = _f(ind["RSI_14"].iloc[-1], default=float("nan"))
    hist = _f(ind["MACD_HIST"].iloc[-1], default=float("nan"))
    atr = _f(ind["ATR_14"].iloc[-1])
    vol_ma = _f(ind["VOL_MA_20"].iloc[-1])

    if not all(math.isfinite(v) for v in (ma20, ma50, rsi, hist)):
        raise ValueError(
            "Not enough valid data to compute indicators — check the history for gaps."
        )

    signals: list[dict] = []

    def add(name: str, value: float, signal: int, note: str) -> None:
        signals.append({"name": name, "value": _num(value), "signal": signal, "note": note})

    trend_sig = 1 if ma20 > ma50 else (-1 if ma20 < ma50 else 0)
    add("trend", ma20 - ma50, trend_sig,
        "20-day average above 50-day" if trend_sig > 0
        else ("20-day average below 50-day" if trend_sig < 0 else "20-day average equal to 50-day"))

    price_sig = 1 if close > ma20 else (-1 if close < ma20 else 0)
    add("price", close - ma20, price_sig,
        "close above 20-day average" if price_sig > 0
        else ("close below 20-day average" if price_sig < 0 else "close equal to 20-day average"))

    if rsi < 30:
        rsi_sig, rsi_note = 1, "oversold — bounce potential"
    elif rsi > 70:
        rsi_sig, rsi_note = -1, "overbought — pullback risk"
    else:
        rsi_sig, rsi_note = 0, "neutral — no exhaustion signal"
    add("rsi", rsi, rsi_sig, rsi_note)

    macd_sig = 1 if hist > 0 else (-1 if hist < 0 else 0)
    add("macd", hist, macd_sig,
        "bullish momentum" if macd_sig > 0 else ("bearish momentum" if macd_sig < 0 else "flat"))

    weights = dict(WEIGHTS_NO_FORECAST)
    forecast_pct: float | None = None
    if forecast and forecast.get("predictions"):
        pred = _f(forecast["predictions"][-1])
        forecast_pct = ((pred - close) / close * 100.0) if close else 0.0
        fc_sig = 1 if forecast_pct > 0.5 else (-1 if forecast_pct < -0.5 else 0)
        add("forecast", forecast_pct, fc_sig,
            "model projects a rise" if fc_sig > 0 else ("model projects a fall" if fc_sig < 0 else "model flat"))
        weights = dict(WEIGHTS_FORECAST)

    by_name = {s["name"]: s for s in signals}
    score = sum(weights[n] * by_name[n]["signal"] for n in weights)
    score = max(-1.0, min(1.0, score))

    confidence = min(99, max(1, round(abs(score) * 100)))
    if score >= BUY_THRESHOLD:
        verdict = "BUY"
    elif score <= SELL_THRESHOLD:
        verdict = "SELL"
    else:
        verdict = "HOLD"

    agreeing = sum(1 for s in signals if s["signal"] != 0 and (s["signal"] > 0) == (score > 0))
    active = sum(1 for s in signals if s["signal"] != 0)

    # --- written rationale (every number comes from the data) ---
    trend_word = "up" if ma20 > ma50 else ("down" if ma20 < ma50 else "flat")
    momentum_word = "bullish" if hist > 0 else ("bearish" if hist < 0 else "neutral")

    trend_pos = "above" if ma20 > ma50 else ("below" if ma20 < ma50 else "at")
    price_pos = "above" if close > ma20 else ("below" if close < ma20 else "at")
    price_note = (
        "buyers are in control" if close > ma20
        else ("sellers are pressuring the stock" if close < ma20 else "price is flat")
    )

    rationale = [
        f"The 20-day average (₹{ma20:,.2f}) sits "
        f"{trend_pos} the 50-day average (₹{ma50:,.2f}), "
        f"so the medium-term trend is {trend_word}.",
        f"Last close ₹{close:,.2f} is {price_pos} the 20-day "
        f"average — {price_note}.",
    ]

    if rsi < 30:
        rationale.append(f"RSI is {rsi:.1f}, in oversold territory — bounce potential.")
    elif rsi > 70:
        rationale.append(f"RSI is {rsi:.1f}, in overbought territory — pullback risk.")
    else:
        rationale.append(f"RSI is {rsi:.1f}, comfortably neutral — no exhaustion signal.")

    rationale.append(
        f"MACD histogram is {hist:+.3f}, confirming {momentum_word} momentum. "
        f"Average true range is ₹{atr:,.2f} ({atr / close * 100:.1f}% of price), so daily "
        f"moves of roughly that size are normal."
    )

    if forecast_pct is not None and forecast.get("predictions"):
        pred = _f(forecast["predictions"][-1])
        rationale.append(
            f"The LSTM projects ₹{pred:,.2f} against today's ₹{close:,.2f} "
            f"({forecast_pct:+.1f}%) over the forecast horizon."
        )

    rationale.append(
        f"Verdict: {verdict} at {confidence}% confidence, "
        f"from {agreeing} of {active} active signals agreeing."
    )

    trend_phrase = f"{trend_word}trend" if trend_word in ("up", "down") else "flat trend"
    summary = (
        f"{verdict} setup — {trend_phrase} with {momentum_word} momentum "
        f"at {confidence}% confidence."
    )

    indicators = {
        "close": _num(close, 2),
        "ma20": _num(ma20, 2),
        "ma50": _num(ma50, 2),
        "rsi14": _num(rsi, 2),
        "macd_hist": _num(hist),
        "atr14": _num(atr, 2),
        "vol_ma20": _num(vol_ma, 0),
        "volatility_pct": _num(atr / close * 100.0, 2) if close else None,
    }

    return Opinion(
        verdict=verdict,
        confidence=confidence,
        score=round(score, 4),
        summary=summary,
        rationale=rationale,
        indicators=indicators,
        signals=signals,
    )


def opinion_to_dict(o: Opinion) -> dict:
    """JSON-safe representation preserving per-indicator precision."""
    precision = {
        "close": 2, "ma20": 2, "ma50": 2, "rsi14": 2,
        "macd_hist": 4, "atr14": 2, "vol_ma20": 0, "volatility_pct": 2,
    }
    d = asdict(o)
    d["indicators"] = {
        k: (_num(v, precision.get(k, 4)) if not isinstance(v, str) else v)
        for k, v in o.indicators.items()
    }
    d["signals"] = [
        {**s, "value": _num(s.get("value"))} for s in o.signals
    ]
    d["score"] = _num(o.score)
    d["confidence"] = int(o.confidence)
    return d
