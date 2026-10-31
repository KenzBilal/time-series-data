"""Tests src.evaluation - metrics, naive baseline, chronological split (Objective 5).

Offline: metric tests use hand-computable values; the end-to-end test trains
Prophet on a small synthetic series.

Run: pytest tests/test_evaluation.py -q
"""
import pandas as pd
import pytest

import config
from src import evaluation as ev


def make_history(rows=100):
    """100 contiguous business days -> clean 80/20 chronological split."""
    dates = pd.date_range("2025-01-01", periods=rows, freq="B")
    y = [100 + i + (5 if i % 7 in (0, 1) else 0) for i in range(rows)]
    return pd.DataFrame({
        "ds": dates, "y": y,
        "Close": y, "Date": dates,          # ds/y + OHLCV-ish aliases
        "Open": y, "High": y, "Low": y, "Adj Close": y, "Volume": 1000,
    })


class TestMetrics:
    def test_mae_known_values(self):
        # errors: 0, 0, 1 -> MAE = 1/3
        assert ev.mae([1, 2, 3], [1, 2, 4]) == pytest.approx(1 / 3)

    def test_rmse_known_values(self):
        # sqrt((0+0+1)/3)
        assert ev.rmse([1, 2, 3], [1, 2, 4]) == pytest.approx((1 / 3) ** 0.5)

    def test_mape_known_values(self):
        # |100-90|/100 = 10%, |200-220|/200 = 10% -> MAPE = 10%
        assert ev.mape([100, 200], [90, 220]) == pytest.approx(10.0)

    def test_mape_skips_zero_actuals(self):
        """A zero price cannot form a percentage; it must be excluded, not crash."""
        val = ev.mape([0, 100], [5, 90])   # only the 100 row counts -> 10%
        assert val == pytest.approx(10.0)

    def test_perfect_prediction_gives_zero_error(self):
        assert ev.mae([5, 5, 5], [5, 5, 5]) == 0
        assert ev.rmse([5, 5, 5], [5, 5, 5]) == 0
        assert ev.mape([5, 5, 5], [5, 5, 5]) == 0

    def test_evaluate_predictions_returns_all_three(self):
        out = ev.evaluate_predictions([100, 110], [98, 112])
        assert set(out) == {"MAE", "RMSE", "MAPE"}


class TestChronologicalSplit:
    def test_ratio_and_order(self):
        df = make_history(100)
        train, test = ev.chronological_split(df, train_ratio=0.8)
        assert len(train) == 80 and len(test) == 20
        assert train["ds"].max() < test["ds"].min()   # no future in training

    def test_no_overlap(self):
        df = make_history(50)
        train, test = ev.chronological_split(df, train_ratio=0.6)
        assert set(train["ds"]).isdisjoint(set(test["ds"]))

    def test_invalid_ratio_raises(self):
        with pytest.raises(ev.EvaluationError):
            ev.chronological_split(make_history(10), train_ratio=1.5)


class TestNaiveBaseline:
    def test_repeats_last_training_close(self):
        train = make_history(80)
        test = make_history(100).iloc[80:]
        preds = ev.naive_baseline(train, test)
        assert len(preds) == 20
        assert (preds == train["Close"].iloc[-1]).all()


class TestEvaluateStock:
    @pytest.fixture(autouse=True)
    def _seed_processed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "proc")
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
        (tmp_path / "proc").mkdir()
        hist = make_history(100)
        hist[["ds", "y"]].to_csv(tmp_path / "proc" / "INFY.NS_prophet.csv",
                                 index=False)

    def test_returns_prophet_and_baseline_metrics(self):
        result = ev.evaluate_stock(
            "INFY.NS", settings={"yearly_seasonality": False}
        )
        assert set(result["prophet_metrics"]) == {"MAE", "RMSE", "MAPE"}
        assert set(result["baseline_metrics"]) == {"MAE", "RMSE", "MAPE"}
        assert result["n_train"] == 80 and result["n_test"] == 20

    def test_evaluation_is_on_held_out_dates_only(self):
        """Metrics must be computed on the test window, never the train window."""
        result = ev.evaluate_stock(
            "INFY.NS", settings={"yearly_seasonality": False}
        )
        dates = pd.to_datetime(result["evaluated_dates"])
        train_end = make_history(100)["ds"].iloc[79]
        assert (dates > train_end).all()

    def test_saves_results_json(self):
        result = ev.evaluate_stock(
            "INFY.NS", settings={"yearly_seasonality": False}
        )
        assert result["results_path"].exists()

    def test_missing_processed_data_raises(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "empty")
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
        with pytest.raises(FileNotFoundError):
            ev.evaluate_stock("INFY.NS")
