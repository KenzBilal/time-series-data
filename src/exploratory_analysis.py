"""
Module 3 - EXPLORATORY DATA ANALYSIS (EDA)
==========================================
Answers the question "what does this stock's history actually look like?"
BEFORE any model is trained. EDA exposes trends, volatility, and seasonal
rhythm - and tells us whether Prophet's trend/seasonality assumptions even
apply.

What each chart reveals:
    closing price      - the long-term trend and every crash/rally
    open vs close      - intraday direction; many small red days = weakness
    volume             - conviction behind moves; spikes = news/events
    moving averages    - 20-day = short-term momentum, 50-day = trend line;
                         "golden cross" (20 above 50) signals upsides
    daily returns      - volatility; fat tails mean extreme days are common

Inputs : clean OHLCV DataFrame (data/processed/<TICKER>.csv)
Outputs: Plotly figures (interactive HTML in reports/figures/)
         + descriptive statistics JSON (reports/results/)
"""
import logging
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

import config
from src.utils import ensure_dirs, save_json

logger = logging.getLogger(__name__)

# Shared dark styling so every chart matches the dashboard's look.
DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#0b0e14",
    plot_bgcolor="#11151f",
    font=dict(family="Segoe UI, Ubuntu, sans-serif", color="#c9d1d9"),
    margin=dict(l=50, r=20, t=50, b=40),
    xaxis=dict(gridcolor="#1f2530", zerolinecolor="#1f2530"),
    yaxis=dict(gridcolor="#1f2530", zerolinecolor="#1f2530"),
)

GREEN = "#26a69a"   # up / positive
RED = "#ef5350"     # down / negative


def _styled(title: str) -> go.Figure:
    """Create an empty figure pre-loaded with the dark theme and a title."""
    fig = go.Figure()
    fig.update_layout(**DARK_LAYOUT, title=dict(text=title, x=0.02))
    return fig


def add_moving_averages(df: pd.DataFrame, windows=(20, 50)) -> pd.DataFrame:
    """Append rolling-mean columns MA20 / MA50 of the Close price.

    The first (window-1) rows are NaN by definition: a 50-day average does
    not exist on day 30. Never forward-fill - that would invent data.
    """
    out = df.copy()
    for w in windows:
        out[f"MA{w}"] = out["Close"].rolling(window=w).mean()
    return out


def daily_returns(df: pd.DataFrame) -> pd.Series:
    """Day-over-day percentage change of Close, in percent.

    The first row has no previous day, so it is dropped (not zero-filled -
    that would invent a return).
    """
    return df["Close"].pct_change().mul(100.0).dropna()


def descriptive_stats(df: pd.DataFrame) -> dict:
    """Summary statistics a finance analyst would ask for first."""
    rets = daily_returns(df)
    return {
        "observations": int(len(df)),
        "start_date": str(df["Date"].min().date()),
        "end_date": str(df["Date"].max().date()),
        "first_close": round(float(df["Close"].iloc[0]), 2),
        "last_close": round(float(df["Close"].iloc[-1]), 2),
        "mean_close": round(float(df["Close"].mean()), 2),
        "min_close": round(float(df["Close"].min()), 2),
        "max_close": round(float(df["Close"].max()), 2),
        "std_close": round(float(df["Close"].std()), 2),
        "total_return_pct": round(
            float((df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100), 2
        ),
        "mean_daily_return_pct": round(float(rets.mean()), 4),
        "daily_volatility_pct": round(float(rets.std()), 4),
        "avg_volume": round(float(df["Volume"].mean()), 0),
    }


def closing_price_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Historical closing price - the trend line of the stock."""
    fig = _styled(f"{ticker} - Historical Closing Price (INR)")
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"], mode="lines",
        line=dict(color=GREEN, width=1.6), name="Close",
        fill="tozeroy", fillcolor="rgba(38,166,154,0.08)",
    ))
    return fig


def open_close_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Open vs Close on one axis - who won each day, buyers or sellers?"""
    fig = _styled(f"{ticker} - Open vs Close Price (INR)")
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Open"], mode="lines",
        line=dict(color="#7e889b", width=1.2), name="Open",
    ))
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"], mode="lines",
        line=dict(color=GREEN, width=1.4), name="Close",
    ))
    return fig


def volume_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Daily trading volume - how much conviction sat behind each day."""
    fig = _styled(f"{ticker} - Daily Trading Volume")
    fig.add_trace(go.Bar(
        x=df["Date"], y=df["Volume"], name="Volume",
        marker=dict(color="#3d5a80", opacity=0.75),
    ))
    fig.update_layout(yaxis=dict(tickformat=",.0f"))
    return fig


def moving_averages_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Close with 20-day and 50-day moving averages overlaid."""
    ma = add_moving_averages(df)
    fig = _styled(f"{ticker} - Close with 20/50-Day Moving Averages")
    fig.add_trace(go.Scatter(
        x=ma["Date"], y=ma["Close"], mode="lines",
        line=dict(color="#7e889b", width=1.1), name="Close", opacity=0.7,
    ))
    fig.add_trace(go.Scatter(
        x=ma["Date"], y=ma["MA20"], mode="lines",
        line=dict(color="#42a5f5", width=1.5), name="MA20 (short term)",
    ))
    fig.add_trace(go.Scatter(
        x=ma["Date"], y=ma["MA50"], mode="lines",
        line=dict(color="#ffa726", width=1.5), name="MA50 (trend)",
    ))
    return fig


def daily_returns_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Daily % returns - volatility visible as a noisy band around zero."""
    rets = daily_returns(df)
    fig = _styled(f"{ticker} - Daily Percentage Returns (%)")
    colors = [GREEN if r >= 0 else RED for r in rets]
    fig.add_trace(go.Bar(
        x=df["Date"].iloc[rets.index], y=rets, name="Daily return %",
        marker=dict(color=colors, opacity=0.7),
    ))
    fig.add_hline(y=0, line_color="#c9d1d9", line_width=0.8)
    return fig


def generate_eda_report(df: pd.DataFrame, ticker: str) -> dict:
    """Build every EDA chart, save HTML figures + stats JSON, return paths.

    Returns:
        {"stats": {...}, "figures": {"closing_price": Path, ...}}
    """
    ensure_dirs()
    builders = {
        "closing_price": closing_price_figure,
        "open_close": open_close_figure,
        "volume": volume_figure,
        "moving_averages": moving_averages_figure,
        "daily_returns": daily_returns_figure,
    }
    figures: dict[str, Path] = {}
    for name, builder in builders.items():
        fig = builder(df, ticker)
        path = config.FIGURES_DIR / f"{ticker}_{name}.html"
        fig.write_html(str(path), include_plotlyjs="cdn")
        figures[name] = path

    stats = descriptive_stats(df)
    stats_path = save_json(stats, config.RESULTS_DIR / f"{ticker}_eda_stats.json")
    logger.info("EDA report for %s: %d figures + %s", ticker, len(figures), stats_path)
    return {"stats": stats, "figures": figures}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for tk in config.STOCKS:
        try:
            df = pd.read_csv(config.DATA_PROCESSED_DIR / f"{tk}.csv", parse_dates=["Date"])
            report = generate_eda_report(df, tk)
            print(f"{tk}: mean={report['stats']['mean_close']} "
                  f"return={report['stats']['total_return_pct']}% "
                  f"vol={report['stats']['daily_volatility_pct']}%")
        except Exception as exc:
            print(f"{tk} FAILED: {exc}")
