"""
Module 3 — EXPLORATORY DATA ANALYSIS
======================================
Objective 3: Analyse historical stock prices to identify trends, fluctuations,
and patterns using statistical analysis and Plotly/Matplotlib visualisations.

This module generates:
  1. Descriptive statistics (mean, std, min, max, quartiles)
  2. Historical closing price chart
  3. OHLCV candlestick / line comparison
  4. Trading volume bar chart
  5. 20-day and 50-day moving average overlay
  6. Daily percentage returns distribution
  7. LSTM forecast chart (historical + future predictions)
  8. Actual vs Predicted vs Baseline chart (evaluation)

All Plotly figures use a consistent dark financial theme to match the
Flask dashboard. Static Matplotlib exports go to reports/figures/.

Viva Q: What is a moving average and why is it used?
    A moving average smooths out short-term price noise to reveal the
    underlying trend direction. A 20-day MA reacts faster to recent price
    changes; a 50-day MA shows the longer-term trend. When the short MA
    crosses above the long MA, it signals a potential uptrend (golden cross).
"""
import copy
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from src import instruments

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared Plotly graphite theme — matches the CSS dashboard palette
# ---------------------------------------------------------------------------
DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#19191b",
    plot_bgcolor="#19191b",
    font=dict(family="IBM Plex Sans, system-ui, sans-serif", color="#ededed", size=12),
    xaxis=dict(
        gridcolor="rgba(237,237,237,0.06)",
        linecolor="rgba(237,237,237,0.12)",
        zerolinecolor="rgba(237,237,237,0.12)",
        tickcolor="#85858b",
        tickfont=dict(family="IBM Plex Mono, monospace", color="#85858b", size=11),
    ),
    yaxis=dict(
        gridcolor="rgba(237,237,237,0.06)",
        linecolor="rgba(237,237,237,0.12)",
        zerolinecolor="rgba(237,237,237,0.12)",
        tickcolor="#85858b",
        tickfont=dict(family="IBM Plex Mono, monospace", color="#85858b", size=11),
        tickprefix="₹",
    ),
    legend=dict(
        bgcolor="rgba(25,25,27,0.9)",
        bordercolor="rgba(237,237,237,0.08)",
        borderwidth=1,
        font=dict(family="IBM Plex Mono, monospace", color="#a1a1a6", size=11),
    ),
    margin=dict(l=64, r=24, t=48, b=48),
)

# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def descriptive_stats(df: pd.DataFrame) -> dict:
    """
    Compute basic descriptive statistics for OHLCV data.

    Returns a dict with summary stats for Open, High, Low, Close, Volume.
    Suitable for JSON serialisation.
    """
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    stats = df[cols].describe().round(2)
    return stats.to_dict()


def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA_20 and MA_50 columns to the DataFrame (in-place copy)."""
    out = df.copy()
    if "Close" in out.columns:
        out["MA_20"] = out["Close"].rolling(window=20).mean()
        out["MA_50"] = out["Close"].rolling(window=50).mean()
    return out


def daily_returns(df: pd.DataFrame) -> pd.Series:
    """Compute daily percentage returns from the Close column."""
    return df["Close"].pct_change().dropna() * 100


# ---------------------------------------------------------------------------
# Plotly chart builders
# ---------------------------------------------------------------------------

def closing_price_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Plot historical closing price as a solid line with gradient fill.

    Objective 3: Visualise historical price movements.
    """
    company = instruments.name_of(ticker)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"],
        y=df["Close"],
        mode="lines",
        name="Close Price",
        line=dict(color="#4cc38a", width=2),
        fill="tozeroy",
        fillcolor="rgba(76,195,138,0.08)",
        hovertemplate="<b>%{x|%d %b %Y}</b><br>₹%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(
            text=f"{company} ({ticker}) — Historical closing price",
            font=dict(size=13, color="#ededed"),
        ),
        xaxis_title="Date",
        yaxis_title="Close Price (₹)",
    )
    return fig


def ohlcv_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Candlestick chart with volume bars (2-row subplot).

    Objective 3: Show OHLCV patterns and volatility.
    """
    company = instruments.name_of(ticker)
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.03,
    )

    fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        increasing_line_color="#4cc38a",
        decreasing_line_color="#e5484d",
        name="OHLC",
    ), row=1, col=1)

    colors = ["#4cc38a" if c >= o else "#e5484d"
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df["Date"],
        y=df["Volume"],
        marker_color=colors,
        opacity=0.7,
        name="Volume",
    ), row=2, col=1)

    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(
            text=f"{company} ({ticker}) — OHLCV",
            font=dict(size=15, color="#d1d8e0"),
        ),
        xaxis_rangeslider_visible=False,
        yaxis2=dict(
            title="Volume",
            gridcolor="rgba(237,237,237,0.06)",
            tickfont=dict(family="IBM Plex Mono, monospace", color="#85858b", size=11),
            tickprefix="",
        ),
    )
    return fig


def moving_averages_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Historical Close price overlaid with 20-day and 50-day moving averages.

    Objective 3: Identify trend direction using MA crossover signals.
    """
    df_ma    = add_moving_averages(df)
    company  = instruments.name_of(ticker)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df_ma["Date"], y=df_ma["Close"],
        name="Close", mode="lines",
        line=dict(color="rgba(237,237,237,0.35)", width=1.2),
        hovertemplate="Close ₹%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df_ma["Date"], y=df_ma["MA_20"],
        name="20-day MA", mode="lines",
        line=dict(color="#4cc38a", width=1.8),
        hovertemplate="MA20 ₹%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df_ma["Date"], y=df_ma["MA_50"],
        name="50-day MA", mode="lines",
        line=dict(color="#a1a1a6", width=1.8, dash="dash"),
        hovertemplate="MA50 ₹%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(
            text=f"{company} ({ticker}) — Moving Averages (20d, 50d)",
            font=dict(size=15, color="#d1d8e0"),
        ),
        xaxis_title="Date",
        yaxis_title="Price (₹)",
    )
    return fig


def daily_returns_figure(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Histogram of daily percentage returns.

    Objective 3: Understand return distribution and volatility.
    """
    returns = daily_returns(df)
    company = instruments.name_of(ticker)
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=returns,
        nbinsx=60,
        marker_color="#4cc38a",
        opacity=0.75,
        name="Daily returns",
        hovertemplate="Return: %{x:.2f}%<br>Count: %{y}<extra></extra>",
    ))
    fig.update_layout(**dict(
        DARK_LAYOUT,
        title=dict(
            text=f"{company} ({ticker}) — Daily Returns Distribution",
            font=dict(size=15, color="#d1d8e0"),
        ),
        xaxis_title="Daily Return (%)",
        yaxis_title="Frequency",
        # Returns are percentages, so drop the rupee prefix from DARK_LAYOUT.
        yaxis=dict(DARK_LAYOUT["yaxis"], tickprefix=""),
    ))
    return fig


def lstm_forecast_figure(
    history_df: pd.DataFrame,
    forecast_dict: dict,
    ticker: str,
) -> go.Figure:
    """
    Plot historical Close prices plus the LSTM future forecast.

    Args:
        history_df:    Full historical DataFrame (Date + Close).
        forecast_dict: Output of generate_future_forecast():
                       {dates: [...], predictions: [...]}
        ticker:        Ticker symbol.

    Returns:
        Plotly Figure with:
          - Historical Close (solid green line)
          - Future Forecast  (dashed blue line)
          - Vertical divider at last known date
    """
    company      = instruments.name_of(ticker)
    forecast_dates = forecast_dict["dates"]
    forecast_vals  = forecast_dict["predictions"]
    last_date      = history_df["Date"].iloc[-1]
    last_close     = history_df["Close"].iloc[-1]

    # Include the last known price as the start of the forecast line
    bridge_dates  = [last_date.strftime("%Y-%m-%d")] + forecast_dates
    bridge_vals   = [last_close] + forecast_vals

    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=history_df["Date"],
        y=history_df["Close"],
        name="Historical Close",
        mode="lines",
        line=dict(color="#00c896", width=2),
        hovertemplate="<b>%{x|%d %b %Y}</b><br>₹%{y:,.2f}<extra></extra>",
    ))

    # Forecast
    fig.add_trace(go.Scatter(
        x=bridge_dates,
        y=bridge_vals,
        name=f"LSTM Forecast ({len(forecast_dates)}d)",
        mode="lines+markers",
        line=dict(color="#3b82f6", width=2, dash="dash"),
        marker=dict(size=5, color="#3b82f6"),
        hovertemplate="<b>%{x}</b><br>Forecast ₹%{y:,.2f}<extra></extra>",
    ))

    # Vertical divider
    fig.add_vline(
        x=last_date.strftime("%Y-%m-%d"),
        line=dict(color="#6c7a8d", width=1, dash="dot"),
        annotation_text="Last Known",
        annotation_font_color="#6c7a8d",
    )

    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(
            text=(
                f"{company} ({ticker}) — LSTM Price Forecast "
                f"({len(forecast_dates)} trading sessions)"
            ),
            font=dict(size=15, color="#d1d8e0"),
        ),
        xaxis_title="Date",
        yaxis_title="Price (₹)",
    )
    return fig


def actual_vs_predicted_figure(
    test_dates: list,
    actual: list,
    predicted: list,
    baseline: list,
    ticker: str,
) -> go.Figure:
    """
    Overlay chart: Actual vs LSTM Predicted vs Naive Baseline on test set.

    Used in Objective 5 (Model Evaluation) to visually assess forecast quality.

    Args:
        test_dates: List of date strings for the test period.
        actual:     Actual Close prices.
        predicted:  LSTM predicted prices.
        baseline:   Naive baseline prices.
        ticker:     Ticker symbol.
    """
    company = instruments.name_of(ticker)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=test_dates, y=actual,
        name="Actual", mode="lines",
        line=dict(color="#ededed", width=1.8),
        hovertemplate="Actual ₹%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=test_dates, y=predicted,
        name="LSTM predicted", mode="lines",
        line=dict(color="#4cc38a", width=2),
        hovertemplate="LSTM ₹%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=test_dates, y=baseline,
        name="Naive baseline", mode="lines",
        line=dict(color="#85858b", width=1.5, dash="dot"),
        hovertemplate="Baseline ₹%{y:,.2f}<extra></extra>",
    ))

    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(
            text=f"{company} ({ticker}) — Actual vs Predicted (Test Set)",
            font=dict(size=15, color="#d1d8e0"),
        ),
        xaxis_title="Date",
        yaxis_title="Close Price (₹)",
    )
    return fig


def training_loss_figure(history: dict, ticker: str) -> go.Figure:
    """
    Plot training and validation loss curves from the Keras History object.

    Objective 4: Visualise the learning progress and confirm no overfitting.

    A large gap between train_loss and val_loss indicates overfitting.
    Both curves converging indicates good generalisation.
    """
    company = instruments.name_of(ticker)
    epochs  = list(range(1, len(history["loss"]) + 1))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=history["loss"],
        name="Training loss",
        mode="lines",
        line=dict(color="#4cc38a", width=2),
    ))
    if "val_loss" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["val_loss"],
            name="Validation loss",
            mode="lines",
            line=dict(color="#a1a1a6", width=1.8, dash="dash"),
        ))

    layout_update = copy.deepcopy(DARK_LAYOUT)
    layout_update["yaxis"].update(
        tickprefix="",
        title="MSE Loss",
    )
    fig.update_layout(
        **layout_update,
        title=dict(
            text=f"{company} ({ticker}) — LSTM Training & Validation Loss",
            font=dict(size=15, color="#d1d8e0"),
        ),
        xaxis_title="Epoch",
    )
    return fig


# ---------------------------------------------------------------------------
# Matplotlib static export
# ---------------------------------------------------------------------------

def save_static_figure(fig_plotly: go.Figure, filename: str) -> Path:
    """
    Save a Plotly figure as a static HTML file in reports/figures/.

    Args:
        fig_plotly: Plotly Figure object.
        filename:   Output filename (without path), e.g. 'RELIANCE_close.html'.

    Returns:
        Path of the saved file.
    """
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / filename
    fig_plotly.write_html(str(path))
    logger.debug("Saved figure: %s", path)
    return path


# ---------------------------------------------------------------------------
# EDA report generator
# ---------------------------------------------------------------------------

def generate_eda_report(ticker: str) -> dict:
    """
    Generate a complete EDA report for *ticker* using processed CSV data.

    Returns:
        dict with keys: stats, figures (dict of figure JSON strings)
    """
    from src.preprocessing import load_processed
    df = load_processed(ticker)

    stats  = descriptive_stats(df)
    figs   = {
        "close_price": closing_price_figure(df, ticker).to_json(),
        "ohlcv":       ohlcv_figure(df, ticker).to_json(),
        "moving_avg":  moving_averages_figure(df, ticker).to_json(),
        "returns":     daily_returns_figure(df, ticker).to_json(),
    }
    return {"stats": stats, "figures": figs}
