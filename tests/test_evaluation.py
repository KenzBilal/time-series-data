"""
Tests for src.evaluation — MAE, RMSE, MAPE metrics and naive baseline.
"""
import numpy as np
import pytest

from src.evaluation import mae, rmse, mape, evaluate_predictions, naive_baseline_predictions


class TestMAE:
    def test_perfect_prediction(self):
        actual = np.array([100.0, 200.0, 300.0])
        pred   = np.array([100.0, 200.0, 300.0])
        assert mae(actual, pred) == 0.0

    def test_known_value(self):
        actual = np.array([100.0, 200.0])
        pred   = np.array([110.0, 190.0])
        # MAE = mean(|100-110|, |200-190|) = mean(10, 10) = 10
        assert mae(actual, pred) == 10.0

    def test_always_non_negative(self):
        actual = np.array([50.0, 75.0, 100.0])
        pred   = np.array([60.0, 65.0, 90.0])
        assert mae(actual, pred) >= 0.0

    def test_symmetric(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        assert mae(a, b) == mae(b, a)


class TestRMSE:
    def test_perfect_prediction(self):
        actual = np.array([100.0, 200.0, 300.0])
        pred   = actual.copy()
        assert rmse(actual, pred) == 0.0

    def test_known_value(self):
        actual = np.array([0.0, 0.0])
        pred   = np.array([3.0, 4.0])
        # RMSE = sqrt(mean(9,16)) = sqrt(12.5) ≈ 3.5355
        expected = float(np.sqrt(12.5))
        assert abs(rmse(actual, pred) - expected) < 0.001

    def test_rmse_gte_mae(self):
        rng    = np.random.default_rng(7)
        actual = rng.uniform(100, 200, 50)
        pred   = actual + rng.normal(0, 10, 50)
        assert rmse(actual, pred) >= mae(actual, pred) - 1e-9


class TestMAPE:
    def test_perfect_prediction(self):
        actual = np.array([100.0, 200.0, 300.0])
        pred   = actual.copy()
        assert mape(actual, pred) == 0.0

    def test_known_value(self):
        actual = np.array([100.0])
        pred   = np.array([110.0])
        # MAPE = |100-110|/100 * 100 = 10%
        assert abs(mape(actual, pred) - 10.0) < 0.001

    def test_zero_actual_skipped(self):
        actual = np.array([0.0, 100.0])
        pred   = np.array([50.0, 110.0])
        # Only second element counted: |100-110|/100 * 100 = 10%
        assert abs(mape(actual, pred) - 10.0) < 0.001

    def test_all_zeros_returns_zero(self):
        actual = np.array([0.0, 0.0])
        pred   = np.array([1.0, 2.0])
        assert mape(actual, pred) == 0.0


class TestEvaluatePredictions:
    def test_returns_three_keys(self):
        actual = np.array([100.0, 200.0, 300.0])
        pred   = np.array([105.0, 195.0, 310.0])
        result = evaluate_predictions(actual, pred)
        assert set(result.keys()) == {"mae", "rmse", "mape"}

    def test_all_values_non_negative(self):
        rng    = np.random.default_rng(0)
        actual = rng.uniform(500, 1000, 30)
        pred   = actual + rng.normal(0, 20, 30)
        result = evaluate_predictions(actual, pred)
        assert all(v >= 0 for v in result.values())


class TestNaiveBaselinePredictions:
    def test_length_matches_test(self):
        train_close = np.array([100.0, 110.0, 120.0])
        test_close  = np.array([130.0, 140.0, 150.0, 160.0])
        preds = naive_baseline_predictions(train_close, test_close)
        assert len(preds) == len(test_close)

    def test_first_prediction_is_last_train_value(self):
        train_close = np.array([90.0, 95.0, 100.0])
        test_close  = np.array([105.0, 110.0])
        preds = naive_baseline_predictions(train_close, test_close)
        assert preds[0] == 100.0  # last training value

    def test_subsequent_predictions_are_lagged(self):
        train_close = np.array([10.0])
        test_close  = np.array([20.0, 30.0, 40.0])
        preds = naive_baseline_predictions(train_close, test_close)
        # [seed=10, 20, 30] — each pred is the previous actual
        assert preds[0] == 10.0
        assert preds[1] == 20.0
        assert preds[2] == 30.0
