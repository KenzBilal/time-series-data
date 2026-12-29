"""Tests for src.exploratory_analysis — statistics and chart builders.

Offline: every test runs on a small synthetic OHLCV frame.

Run: pytest tests/test_exploratory_analysis.py -q
"""
import pandas as pd
import pytest

from src import exploratory_analysis as eda


def make_df(rows=60):
    """Deterministic rising OHLCV series with known arithmetic."""
    dates = pd.date_range("2026-01-01", periods=rows, freq="B")
    close = [100.0 + i for i in range(rows)]       # +1 rupee every day
    return pd.DataFrame({
        "Date": dates,
        "Open": [c - 0.5 for c in close],
        "High": [c + 1.0 for c in close],
        "Low": [c - 1.0 for c in close],
        "Close": close,
        "Volume": [1_000_000 + i * 1000 for i in range(rows)],
    })


class TestDescriptiveStats:
    def test_returns_one_bucket_per_column(self):
        stats = eda.descriptive_stats(make_df())
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            assert col in stats
            for key in ["count", "mean", "std", "min", "max"]:
                assert key in stats[col], f"{col} missing {key}"

    def test_mean_close_matches_pandas(self):
        df = make_df()
        stats = eda.descriptive_stats(df)
        assert stats["Close"]["mean"] == pytest.approx(df["Close"].mean())

    def test_min_max_close_for_linear_series(self):
        stats = eda.descriptive_stats(make_df(60))
        assert stats["Close"]["min"] == 100.0
        assert stats["Close"]["max"] == 159.0
        assert stats["Close"]["count"] == 60


class TestMovingAverages:
    def test_adds_ma20_and_ma50_columns(self):
        out = eda.add_moving_averages(make_df(60))
        assert "MA_20" in out.columns and "MA_50" in out.columns

    def test_first_values_nan_until_window_filled(self):
        out = eda.add_moving_averages(make_df(60))
        assert pd.isna(out["MA_20"].iloc[18])       # only 19 values so far
        assert not pd.isna(out["MA_20"].iloc[19])   # 20th value completes window

    def test_ma20_value_is_mean_of_previous_20_closes(self):
        out = eda.add_moving_averages(make_df(60))
        expected = out["Close"].iloc[0:20].mean()
        assert out["MA_20"].iloc[19] == pytest.approx(expected)

    def test_does_not_mutate_input(self):
        df = make_df(60)
        eda.add_moving_averages(df)
        assert "MA_20" not in df.columns


class TestDailyReturns:
    def test_length_is_one_less_than_input(self):
        assert len(eda.daily_returns(make_df(60))) == 59

    def test_constant_series_has_zero_returns(self):
        df = make_df(10)
        df["Close"] = 100.0
        assert (eda.daily_returns(df) == 0).all()


class TestFigureBuilders:
    @pytest.mark.parametrize("builder", [
        "closing_price_figure",
        "ohlcv_figure",
        "moving_averages_figure",
        "daily_returns_figure",
    ])
    def test_builder_returns_figure_with_traces(self, builder):
        fig = getattr(eda, builder)(make_df(60), "RELIANCE")
        assert len(fig.data) >= 1

    def test_daily_returns_figure_overrides_rupee_prefix(self):
        # Regression: yaxis was passed twice, raising TypeError.
        fig = eda.daily_returns_figure(make_df(60), "RELIANCE")
        assert fig.layout.yaxis.tickprefix == ""

    def test_closing_price_figure_keeps_rupee_prefix(self):
        fig = eda.closing_price_figure(make_df(60), "RELIANCE")
        assert fig.layout.yaxis.tickprefix == "₹"
