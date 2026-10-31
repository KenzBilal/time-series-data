"""Tests for src.exploratory_analysis - statistics + chart builders (Objective 3).

Offline: all tests run on a small synthetic OHLCV frame.

Run: pytest tests/test_exploratory_analysis.py -q
"""
import pandas as pd
import pytest

import config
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
        "Adj Close": close,
        "Volume": [1_000_000 + i * 1000 for i in range(rows)],
    })


class TestDescriptiveStats:
    def test_returns_expected_keys(self):
        stats = eda.descriptive_stats(make_df())
        for key in ["mean_close", "min_close", "max_close", "std_close",
                    "first_close", "last_close", "total_return_pct",
                    "mean_daily_return_pct", "observations"]:
            assert key in stats, f"missing stat: {key}"

    def test_mean_close_matches_pandas(self):
        df = make_df()
        stats = eda.descriptive_stats(df)
        assert stats["mean_close"] == pytest.approx(df["Close"].mean())

    def test_total_return_pct_for_linear_series(self):
        # close 100 -> 159 over 60 rows: (59/100)*100 = 59%
        stats = eda.descriptive_stats(make_df(60))
        assert stats["total_return_pct"] == pytest.approx(59.0)


class TestMovingAverages:
    def test_adds_ma20_and_ma50_columns(self):
        out = eda.add_moving_averages(make_df(60))
        assert "MA20" in out.columns and "MA50" in out.columns

    def test_first_values_nan_until_window_filled(self):
        out = eda.add_moving_averages(make_df(60))
        assert pd.isna(out["MA20"].iloc[18])      # only 19 values so far
        assert not pd.isna(out["MA20"].iloc[19])  # 20th value completes window

    def test_ma20_value_is_mean_of_previous_20_closes(self):
        out = eda.add_moving_averages(make_df(60))
        expected = out["Close"].iloc[0:20].mean()
        assert out["MA20"].iloc[19] == pytest.approx(expected)


class TestDailyReturns:
    def test_length_is_one_less_than_input(self):
        out = eda.daily_returns(make_df(60))
        assert len(out) == 59

    def test_constant_series_has_zero_returns(self):
        df = make_df(10)
        df["Close"] = 100.0
        rets = eda.daily_returns(df)
        assert (rets == 0).all()


class TestFigureBuilders:
    @pytest.mark.parametrize("builder", [
        "closing_price_figure",
        "open_close_figure",
        "volume_figure",
        "moving_averages_figure",
        "daily_returns_figure",
    ])
    def test_builder_returns_figure_with_traces(self, builder):
        fig = getattr(eda, builder)(make_df(60), "RELIANCE.NS")
        assert len(fig.data) >= 1


class TestGenerateEdaReport:
    def test_writes_html_figures_and_stats_json(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
        monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
        result = eda.generate_eda_report(make_df(60), "RELIANCE.NS")
        assert result["stats"]["observations"] == 60
        for name, path in result["figures"].items():
            assert path.exists(), f"figure {name} not written"
        assert (tmp_path / "results" / "RELIANCE.NS_eda_stats.json").exists()
