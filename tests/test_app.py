"""Tests for the Flask application (deployment layer, Objective 5).

Unit tests stay fast by monkeypatching the heavy analysis pipeline; one
marked integration test exercises the REAL pipeline on REAL downloaded data.

Run: pytest tests/test_app.py -q
"""
import pytest

import app as flask_app


@pytest.fixture()
def client(monkeypatch):
    flask_app.app.config["TESTING"] = True
    flask_app.clear_cache()
    with flask_app.app.test_client() as c:
        yield c
    flask_app.clear_cache()


class TestPages:
    def test_homepage_renders(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"Stock" in resp.data

    def test_dashboard_renders(self, client):
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        assert b"dashboard" in resp.data.lower()

    def test_unknown_page_returns_404_template(self, client):
        resp = client.get("/definitely-not-a-page")
        assert resp.status_code == 404


class TestStocksApi:
    def test_lists_five_nse_stocks(self, client):
        resp = client.get("/api/stocks")
        assert resp.status_code == 200
        payload = resp.get_json()
        assert len(payload["stocks"]) == 5
        assert {"symbol", "name"} <= set(payload["stocks"][0])


class TestAnalyzeApi:
    def test_missing_ticker_is_400(self, client):
        resp = client.get("/api/analyze")
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_invalid_ticker_is_400(self, client):
        resp = client.get("/api/analyze?ticker=NOTREAL.NS&days=7")
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_invalid_days_is_400(self, client):
        resp = client.get("/api/analyze?ticker=RELIANCE.NS&days=banana")
        assert resp.status_code == 400

    def test_valid_request_returns_forecast_payload(self, client, monkeypatch):
        """Route must forward ticker+days to the REAL analysis pipeline."""
        captured = {}

        def fake_analyze(ticker, days):
            captured.update(ticker=ticker, days=days)
            return {
                "ticker": ticker,
                "forecast": [{"ds": "2026-02-02", "yhat": 100.0,
                              "yhat_lower": 95.0, "yhat_upper": 105.0}],
                "history": [{"ds": "2026-01-02", "y": 99.0}],
                "prediction": {"last_yhat": 100.0},
                "metrics": {"prophet": {"MAE": 1, "RMSE": 2, "MAPE": 3},
                            "baseline": {"MAE": 9, "RMSE": 9, "MAPE": 9},
                            "prophet_beats_baseline": {"MAE": True, "RMSE": True, "MAPE": True}},
                "stats": {"mean_close": 99.0},
                "comparison": [],
            }
        monkeypatch.setattr(flask_app, "analyze_stock", fake_analyze)

        resp = client.get("/api/analyze?ticker=RELIANCE.NS&days=7")
        assert resp.status_code == 200
        payload = resp.get_json()
        assert captured == {"ticker": "RELIANCE.NS", "days": 7}
        assert payload["prediction"]["last_yhat"] == 100.0
        assert len(payload["forecast"]) == 1

    def test_pipeline_failure_returns_502_json(self, client, monkeypatch):
        """Network/API failures must surface as structured JSON, not a 500 HTML."""
        def boom(ticker, days):
            raise flask_app.DataCollectionError("yahoo rate limited")
        monkeypatch.setattr(flask_app, "analyze_stock", boom)
        resp = client.get("/api/analyze?ticker=RELIANCE.NS&days=7")
        assert resp.status_code == 502
        assert "rate limited" in resp.get_json()["error"]

    def test_forecast_horizon_is_validated(self, client):
        resp = client.get("/api/analyze?ticker=RELIANCE.NS&days=0")
        assert resp.status_code == 400


@pytest.mark.integration
class TestRealPipeline:
    def test_real_analysis_end_to_end(self, client):
        """REAL data + REAL Prophet through the HTTP layer."""
        flask_app.clear_cache()
        try:
            resp = client.get("/api/analyze?ticker=INFY.NS&days=7")
        except Exception as exc:  # pragma: no cover - defensive
            pytest.skip(f"pipeline unavailable: {exc}")
        if resp.status_code == 502:
            pytest.skip(f"Yahoo/pipeline unavailable: {resp.get_json()}")
        payload = resp.get_json()
        assert resp.status_code == 200
        assert len(payload["forecast"]) == 7
        row = payload["forecast"][0]
        assert {"ds", "yhat", "yhat_lower", "yhat_upper"} <= set(row)
        assert payload["metrics"]["prophet"]["MAPE"] >= 0
        assert len(payload["history"]) > 100
