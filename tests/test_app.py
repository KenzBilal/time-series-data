"""Tests for the Flask application — pages, validation, and new API routes.

Heavy work (Upstox calls, LSTM training) is never triggered here; the
opinion route is exercised only in its failure paths, which are the ones
that matter for contract correctness.

Run: pytest tests/test_app.py -q
"""
import pytest

import app as flask_app


@pytest.fixture()
def client():
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as c:
        yield c


class TestPages:
    def test_homepage_renders(self, client):
        assert client.get("/").status_code == 200

    def test_dashboard_renders(self, client):
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        for marker in (b"symbol-search", b"panel-opinion", b"panel-series",
                       b"panel-history", b"verdict-badge"):
            assert marker in resp.data, f"missing {marker!r}"

    def test_unknown_page_returns_404(self, client):
        assert client.get("/definitely-not-a-page").status_code == 404


class TestStocksApi:
    def test_lists_featured_nse_stocks(self, client):
        body = client.get("/api/stocks").get_json()
        assert body["success"] is True
        assert len(body["stocks"]) >= 5
        assert any(s["ticker"] == "RELIANCE" for s in body["stocks"])
        assert all(".NS" not in s["ticker"] for s in body["stocks"])


class TestSearchApi:
    def test_finds_reliance_first(self, client):
        body = client.get("/api/search?q=reliance").get_json()
        assert body["results"][0]["s"] == "RELIANCE"

    def test_empty_query_returns_nothing(self, client):
        assert client.get("/api/search?q=").get_json()["results"] == []

    def test_no_match_returns_nothing(self, client):
        assert client.get("/api/search?q=zzzzzz").get_json()["results"] == []

    def test_limit_is_capped(self, client):
        body = client.get("/api/search?q=a&limit=9999").get_json()
        assert len(body["results"]) <= 50


class TestForecastValidation:
    def test_unknown_ticker_is_400(self, client):
        resp = client.get("/api/forecast?ticker=NOTREAL&days=7")
        assert resp.status_code == 400
        assert resp.get_json()["success"] is False

    def test_non_numeric_days_is_400(self, client):
        resp = client.get("/api/forecast?ticker=RELIANCE&days=banana")
        assert resp.status_code == 400
        assert "days" in resp.get_json()["error"]

    def test_zero_days_is_400(self, client):
        assert client.get("/api/forecast?ticker=RELIANCE&days=0").status_code == 400

    def test_negative_days_is_400(self, client):
        assert client.get("/api/forecast?ticker=RELIANCE&days=-5").status_code == 400


class TestOpinionApi:
    def test_unknown_symbol_is_400(self, client):
        resp = client.get("/api/opinion?symbol=NOTAREALSTOCK")
        assert resp.status_code == 400
        assert "Unknown symbol" in resp.get_json()["error"]

    def test_missing_symbol_is_400(self, client):
        assert client.get("/api/opinion").status_code == 400

    def test_symbol_and_ticker_are_interchangeable(self, client):
        a = client.get("/api/opinion?symbol=NOPE").status_code
        b = client.get("/api/opinion?ticker=NOPE").status_code
        assert a == b == 400


class TestHistoryApi:
    def test_history_is_well_formed(self, client):
        body = client.get("/api/history").get_json()
        assert body["success"] is True
        assert isinstance(body["analyses"], list)
        assert isinstance(body["count"], int)

    def test_unknown_analysis_id_is_404(self, client):
        assert client.get("/api/analysis/999999999").status_code == 404


class TestErrorHandlers:
    def test_unknown_api_route_is_json_404(self, client):
        resp = client.get("/api/definitely-not-a-route")
        assert resp.status_code == 404
        assert resp.get_json()["error"]

    def test_unknown_chart_is_400(self, client):
        resp = client.get("/api/eda?ticker=RELIANCE&chart=bogus")
        assert resp.status_code == 400
        assert resp.get_json()["success"] is False

    def test_malformed_json_post_returns_json_400(self, client):
        resp = client.post(
            "/api/collect",
            data="{bad json",
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert resp.get_json()["success"] is False

    def test_oauth_callback_rejects_missing_state(self, client):
        resp = client.get("/auth/callback?code=abc123&state=wrong")
        assert resp.status_code == 302
        assert "auth_error=csrf" in resp.headers["Location"]

    def test_delete_unknown_analysis_is_404(self, client):
        resp = client.delete("/api/analysis/999999999")
        assert resp.status_code == 404
        assert resp.get_json()["success"] is False
