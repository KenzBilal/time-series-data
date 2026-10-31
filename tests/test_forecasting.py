"""Tests for src.forecasting - Prophet training + forecast generation (Objective 4).

Offline: Prophet trains on small synthetic (ds, y) series. Prophet's MAP
estimation on ~60 rows takes about a second, so the suite stays fast.

Run: pytest tests/test_forecasting.py -q
"""
import pandas as pd
import pytest

import config
from src import forecasting as fc

# Prophet settings that fit a 60-row synthetic series (no yearly seasonality:
# two months of data cannot reveal a yearly cycle).
FAST_SETTINGS = {"yearly_seasonality": False, "weekly_seasonality": True}


def make_prophet_df(rows=60):
    """Synthetic (ds, y) frame: weekly rhythm + mild up-trend."""
    dates = pd.date_range("2026-01-01", periods=rows, freq="B")
    y = [100 + 0.1 * i + (3 if i % 7 in (0, 1) else 0) for i in range(rows)]
    return pd.DataFrame({"ds": dates, "y": y})


class TestTrainModel:
    def test_returns_fitted_prophet_model(self):
        from prophet import Prophet
        model = fc.train_model(make_prophet_df(), settings=FAST_SETTINGS)
        assert isinstance(model, Prophet)

    def test_too_short_history_raises(self):
        with pytest.raises(fc.ForecastingError, match="too short"):
            fc.train_model(make_prophet_df(10), settings=FAST_SETTINGS)


class TestFutureDates:
    def test_generates_only_business_days(self):
        """Weekends must NEVER appear: markets are closed Sat/Sun."""
        fut = fc.future_dataframe(make_prophet_df(), periods=10)
        assert fut["ds"].dt.weekday.max() <= 4       # 4 = Friday
        assert not fut["ds"].dt.weekday.isin([5, 6]).any()

    def test_future_length_is_history_plus_periods(self):
        fut = fc.future_dataframe(make_prophet_df(60), periods=7)
        assert len(fut) == 60 + 7

    def test_future_starts_day_after_last_observation(self):
        fut = fc.future_dataframe(make_prophet_df(60), periods=5)
        last_hist = make_prophet_df(60)["ds"].iloc[-1]
        new_days = fut[fut["ds"] > last_hist]
        expected_next = pd.bdate_range(last_hist + pd.Timedelta(days=1), periods=1)[0]
        assert new_days["ds"].iloc[0] == expected_next


class TestGenerateForecast:
    def test_forecast_has_prediction_and_interval_columns(self):
        model = fc.train_model(make_prophet_df(), settings=FAST_SETTINGS)
        f = fc.generate_forecast(model, make_prophet_df(), periods=7)
        for col in ["ds", "yhat", "yhat_lower", "yhat_upper"]:
            assert col in f.columns

    def test_uncertainty_interval_brackets_prediction(self):
        model = fc.train_model(make_prophet_df(), settings=FAST_SETTINGS)
        f = fc.generate_forecast(model, make_prophet_df(), periods=7)
        assert (f["yhat_lower"] <= f["yhat"]).all()
        assert (f["yhat"] <= f["yhat_upper"]).all()

    def test_future_rows_have_no_actual_y(self):
        """Forecast rows must be distinguishable from history: y is NaN there."""
        model = fc.train_model(make_prophet_df(), settings=FAST_SETTINGS)
        f = fc.generate_forecast(model, make_prophet_df(), periods=7)
        assert f["y"].isna().sum() == 7
        assert f["y"].notna().sum() == 60


class TestModelPersistence:
    def test_save_load_roundtrip_predicts_identically(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
        df = make_prophet_df()
        model = fc.train_model(df, settings=FAST_SETTINGS)
        fc.save_model(model, "RELIANCE.NS")
        loaded = fc.load_model("RELIANCE.NS")
        a = model.predict(df).tail(3)["yhat"].tolist()
        b = loaded.predict(df).tail(3)["yhat"].tolist()
        assert a == pytest.approx(b)

    def test_load_missing_model_raises(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
        with pytest.raises(FileNotFoundError):
            fc.load_model("TCS.NS")


class TestForecastForTicker:
    def test_end_to_end_saves_model_and_forecast(self, monkeypatch, tmp_path):
        """Full Objective-4 pipeline: processed CSV in -> model + forecast out."""
        monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "proc")
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
        (tmp_path / "proc").mkdir()
        make_prophet_df(60).to_csv(tmp_path / "proc" / "INFY.NS_prophet.csv",
                                   index=False)

        result = fc.forecast_for_ticker("INFY.NS", periods=7, settings=FAST_SETTINGS)
        assert len(result["forecast"]) == 67
        assert result["model_path"].exists()
        assert result["forecast_path"].exists()
        future = result["forecast"][result["forecast"]["y"].isna()]
        assert len(future) == 7

    def test_unprocessed_ticker_raises_clear_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path)
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
        with pytest.raises(FileNotFoundError):
            fc.forecast_for_ticker("INFY.NS", periods=7)
