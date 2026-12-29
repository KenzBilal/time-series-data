"""
Tests for src.upstox_client — OAuth helpers and API client.

All network calls are mocked so these tests run offline.
"""
import pytest
from unittest.mock import patch, MagicMock

import config
from src.upstox_client import (
    UpstoxAuthError,
    UpstoxAPIError,
    UpstoxClient,
    get_authorization_url,
    exchange_code_for_token,
)


class TestGetAuthorizationUrl:
    def test_contains_api_key(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_API_KEY", "test-key-123")
        url = get_authorization_url()
        assert "test-key-123" in url

    def test_contains_redirect_uri(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_REDIRECT_URI", "http://localhost/cb")
        url = get_authorization_url()
        assert "localhost" in url

    def test_contains_response_type_code(self):
        url = get_authorization_url()
        assert "response_type=code" in url

    def test_includes_state_when_provided(self):
        url = get_authorization_url(state="csrf-token-abc")
        assert "csrf-token-abc" in url

    def test_no_state_when_not_provided(self):
        url = get_authorization_url()
        assert "state" not in url


class TestExchangeCodeForToken:
    def test_raises_when_api_key_missing(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_API_KEY", "")
        monkeypatch.setattr(config, "UPSTOX_API_SECRET", "secret")
        with pytest.raises(UpstoxAuthError, match="UPSTOX_API_KEY"):
            exchange_code_for_token("test-code")

    def test_raises_on_http_error(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_API_KEY", "key")
        monkeypatch.setattr(config, "UPSTOX_API_SECRET", "secret")
        mock_resp = MagicMock()
        mock_resp.ok = False
        mock_resp.status_code = 400
        with patch("src.upstox_client.requests.post", return_value=mock_resp):
            with pytest.raises(UpstoxAuthError, match="Token exchange failed"):
                exchange_code_for_token("bad-code")

    def test_returns_token_on_success(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_API_KEY", "key")
        monkeypatch.setattr(config, "UPSTOX_API_SECRET", "secret")
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = {"access_token": "test-access-token-xyz"}
        with patch("src.upstox_client.requests.post", return_value=mock_resp):
            token = exchange_code_for_token("valid-code")
        assert token == "test-access-token-xyz"

    def test_raises_if_response_missing_token(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_API_KEY", "key")
        monkeypatch.setattr(config, "UPSTOX_API_SECRET", "secret")
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = {"some_other_key": "value"}
        with patch("src.upstox_client.requests.post", return_value=mock_resp):
            with pytest.raises(UpstoxAuthError, match="access_token"):
                exchange_code_for_token("code-without-token")


class TestUpstoxClientAuthentication:
    def test_is_authenticated_true_with_token(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_ACCESS_TOKEN", "")
        client = UpstoxClient(access_token="my-token")
        assert client.is_authenticated() is True

    def test_is_authenticated_false_without_token(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_ACCESS_TOKEN", "")
        client = UpstoxClient(access_token=None)
        assert client.is_authenticated() is False

    def test_falls_back_to_env_token(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_ACCESS_TOKEN", "env-token")
        client = UpstoxClient()
        assert client.is_authenticated() is True

    def test_raises_auth_error_when_no_token(self, monkeypatch):
        monkeypatch.setattr(config, "UPSTOX_ACCESS_TOKEN", "")
        client = UpstoxClient(access_token=None)
        with pytest.raises(UpstoxAuthError, match="No access token"):
            client._auth_headers()


class TestUpstoxClientFetchCandles:
    def _make_mock_response(self, candles, status=200):
        mock = MagicMock()
        mock.ok = status == 200
        mock.status_code = status
        mock.json.return_value = {"data": {"candles": candles}}
        mock.text = "mock response"
        return mock

    def test_returns_oldest_first(self):
        """API returns newest-first; client must reverse to oldest-first."""
        candles = [
            ["2026-11-03T00:00:00+05:30", 100, 110, 90, 105, 1000, 0],
            ["2026-11-02T00:00:00+05:30", 95,  105, 88, 100, 900,  0],
            ["2026-11-01T00:00:00+05:30", 90,  100, 85, 95,  800,  0],
        ]
        mock_resp = self._make_mock_response(candles)
        client = UpstoxClient(access_token="token")
        with patch("src.upstox_client.requests.get", return_value=mock_resp):
            result = client.fetch_candles("NSE_EQ|INE002A01018", "2026-11-01", "2026-11-03")
        # Oldest candle (Nov 1) should be first after reversal
        assert result[0][0] == "2026-11-01T00:00:00+05:30"

    def test_raises_auth_error_on_401(self):
        mock_resp = self._make_mock_response([], status=401)
        client = UpstoxClient(access_token="expired-token")
        with patch("src.upstox_client.requests.get", return_value=mock_resp):
            with pytest.raises(UpstoxAuthError, match="401"):
                client.fetch_candles("NSE_EQ|INE002A01018", "2026-01-01", "2026-11-01")

    def test_raises_api_error_on_500(self):
        mock_resp = self._make_mock_response([], status=500)
        client = UpstoxClient(access_token="token")
        with patch("src.upstox_client.requests.get", return_value=mock_resp):
            with pytest.raises(UpstoxAPIError):
                client.fetch_candles("NSE_EQ|INE002A01018", "2026-01-01", "2026-11-01")

    def test_instrument_key_is_url_encoded(self):
        """The | in the instrument key must be URL-encoded as %7C."""
        mock_resp = self._make_mock_response([])
        client = UpstoxClient(access_token="token")
        with patch("src.upstox_client.requests.get", return_value=mock_resp) as mock_get:
            try:
                client.fetch_candles("NSE_EQ|INE002A01018", "2026-01-01", "2026-11-01")
            except Exception:
                pass
            called_url = mock_get.call_args[0][0]
        assert "%7C" in called_url or "NSE_EQ%7C" in called_url
