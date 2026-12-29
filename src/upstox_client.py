"""
Upstox API V3 Client — OAuth 2.0 Authentication + Historical Data Retrieval
============================================================================
Objective 1 (Data Collection): provides the authenticated HTTP layer for all
Upstox API calls used in this project.

--- OAuth 2.0 Authorization-Code Flow (step by step) ---

1.  The user navigates to /auth/login in the Flask app.
2.  Flask redirects the browser to the Upstox authorization page:
        https://api.upstox.com/v2/login/authorization/dialog
        ?response_type=code&client_id=<API_KEY>&redirect_uri=<CALLBACK>
3.  The user logs in on Upstox's own page (we never see their password).
4.  Upstox redirects to our callback URL with a single-use code:
        http://127.0.0.1:5000/auth/callback?code=<AUTH_CODE>
5.  Our Flask callback handler (server-side) sends a POST to Upstox:
        POST https://api.upstox.com/v2/login/authorization/token
        Body: code, client_id, client_secret, redirect_uri, grant_type
6.  Upstox returns the access_token in JSON.
7.  We store the token in the Flask session (never exposed to the browser).
8.  Every subsequent API call includes: Authorization: Bearer <token>

--- Token Lifetime ---
Upstox access tokens expire daily. The user must re-authorise after expiry.
For development convenience, a token can also be placed in UPSTOX_ACCESS_TOKEN
in the .env file and will be used automatically without the OAuth flow.

--- Historical Candle API V3 ---
Endpoint:
    GET /v3/historical-candle/{instrument_key}/{unit}/{interval}/{to_date}/{from_date}
For daily data: unit='days', interval='1'
Max retrieval: 1 decade (10 years) per single request.
Response candles: [timestamp_ISO, open, high, low, close, volume, oi]
Data arrives newest-first and is reversed to oldest-first by this module.

--- Instrument Keys ---
Upstox identifies instruments by exchange + ISIN, e.g. 'NSE_EQ|INE002A01018'.
The pipe character '|' must be URL-encoded as '%7C' in the URL path.

--- Viva Questions ---
Q: What is OAuth 2.0 and why use it?
A: OAuth 2.0 is an authorisation framework that allows applications to obtain
   limited access to user accounts without handling their passwords. The user
   authenticates on Upstox's own login page. Our app only ever receives a
   time-limited access token, never the user's password.

Q: What is the purpose of the 'state' parameter?
A: It prevents Cross-Site Request Forgery (CSRF). The server generates a
   random value, sends it in the auth URL, and verifies it matches the value
   returned in the callback before exchanging the auth code.

Q: Why is client_secret never sent to the browser?
A: The client_secret is used in the server-to-server token exchange (Step 5).
   It stays on the Flask backend and is never embedded in HTML or JavaScript.
   Exposing it would allow anyone to impersonate the app.
"""
import logging
from datetime import datetime, date, timedelta
from urllib.parse import quote, urlencode

import requests

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class UpstoxAuthError(RuntimeError):
    """Raised when authentication fails or the access token is missing/expired."""


class UpstoxAPIError(RuntimeError):
    """Raised when the Upstox API returns a non-200 response."""


# ---------------------------------------------------------------------------
# OAuth helpers — called from Flask routes in app.py
# ---------------------------------------------------------------------------

def get_authorization_url(state: str = "") -> str:
    """
    Build the Upstox OAuth 2.0 authorization URL (Step 2 of the flow).

    The browser is redirected to this URL so the user can log in on Upstox.

    Args:
        state: Optional opaque string echoed back unchanged after login.
               Used to carry session context and prevent CSRF.

    Returns:
        Full URL string to redirect the browser to.
    """
    params: dict = {
        "response_type": "code",
        "client_id":     config.UPSTOX_API_KEY,
        "redirect_uri":  config.UPSTOX_REDIRECT_URI,
    }
    if state:
        params["state"] = state
    return f"{config.UPSTOX_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_token(auth_code: str) -> str:
    """
    Exchange a single-use authorization code for an access token (Step 5-6).

    This is a server-to-server POST — the client_secret is never sent to
    the browser. The auth code is valid for ONE use only.

    Args:
        auth_code: The code received in the /auth/callback query parameter.

    Returns:
        The access_token string.

    Raises:
        UpstoxAuthError: If the POST request fails or Upstox returns an error.
    """
    if not config.UPSTOX_API_KEY or not config.UPSTOX_API_SECRET:
        raise UpstoxAuthError(
            "UPSTOX_API_KEY and UPSTOX_API_SECRET must be set in .env "
            "before exchanging an authorization code."
        )

    payload = {
        "code":          auth_code,
        "client_id":     config.UPSTOX_API_KEY,
        "client_secret": config.UPSTOX_API_SECRET,
        "redirect_uri":  config.UPSTOX_REDIRECT_URI,
        "grant_type":    "authorization_code",
    }
    headers = {
        "accept":       "application/json",
        "Content-Type": "application/x-www-form-urlencoded",
    }

    try:
        resp = requests.post(
            config.UPSTOX_TOKEN_URL,
            data=payload,
            headers=headers,
            timeout=30,
        )
    except requests.RequestException as exc:
        raise UpstoxAuthError(f"Token exchange network error: {exc}") from exc

    if not resp.ok:
        # Deliberately NOT logging the body — it may contain sensitive info
        raise UpstoxAuthError(
            f"Token exchange failed with HTTP {resp.status_code}. "
            "Verify that client_id, client_secret, and redirect_uri "
            "exactly match your registered Upstox application settings."
        )

    data = resp.json()
    token = data.get("access_token")
    if not token:
        raise UpstoxAuthError(
            "Upstox returned a response without an access_token. "
            f"Response keys: {list(data.keys())}"
        )

    # Log success only — never log the token value itself
    logger.info("Upstox OAuth: access token obtained successfully.")
    return token


# ---------------------------------------------------------------------------
# API Client
# ---------------------------------------------------------------------------

class UpstoxClient:
    """
    Authenticated client for the Upstox API V3.

    Wraps historical candle retrieval with:
    - Proper Authorization headers
    - URL-encoding of instrument keys
    - Oldest-first candle ordering
    - Chunked multi-decade retrieval

    Usage:
        client = UpstoxClient(access_token)   # token from session or .env
        candles = client.fetch_candles_chunked("NSE_EQ|INE002A01018",
                                               "2022-01-01", "2026-11-03")
    """

    def __init__(self, access_token: str | None = None) -> None:
        """
        Args:
            access_token: Bearer token. Falls back to config.UPSTOX_ACCESS_TOKEN.
        """
        self.access_token = access_token or config.UPSTOX_ACCESS_TOKEN

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _auth_headers(self) -> dict:
        """Return the HTTP headers required by all Upstox data endpoints."""
        if not self.access_token:
            raise UpstoxAuthError(
                "No access token available. Either:\n"
                "  A) Log in via /auth/login to complete OAuth flow, or\n"
                "  B) Paste a fresh token into UPSTOX_ACCESS_TOKEN in .env"
            )
        return {
            "Accept":        "application/json",
            "Api-Version":   "2.0",
            "Authorization": f"Bearer {self.access_token}",
        }

    def is_authenticated(self) -> bool:
        """Return True if a token is present (not necessarily still valid)."""
        return bool(self.access_token)

    # ------------------------------------------------------------------
    # Single-chunk candle fetch
    # ------------------------------------------------------------------

    def fetch_candles(
        self,
        instrument_key: str,
        from_date: str,
        to_date: str,
        unit: str = "days",
        interval: str = "1",
    ) -> list:
        """
        Fetch historical OHLCV candles for a single date range.

        Args:
            instrument_key: e.g. 'NSE_EQ|INE002A01018' — the '|' is URL-encoded.
            from_date:      Start date 'YYYY-MM-DD'.
            to_date:        End date   'YYYY-MM-DD' (inclusive).
            unit:           Time unit: 'days' | 'weeks' | 'months' | 'minutes'.
            interval:       Interval count; '1' for daily data.

        Returns:
            List of candle arrays [timestamp, open, high, low, close, volume, oi]
            sorted **oldest-first** (API returns newest-first; this method reverses).

        Raises:
            UpstoxAuthError: HTTP 401 — token expired or invalid.
            UpstoxAPIError:  Other non-OK HTTP response.
        """
        # '|' in the instrument key must be percent-encoded in the URL path
        encoded_key = quote(instrument_key, safe="")
        url = (
            f"{config.UPSTOX_HISTORY_URL}"
            f"/{encoded_key}/{unit}/{interval}/{to_date}/{from_date}"
        )

        logger.debug("GET %s", url)

        try:
            resp = requests.get(url, headers=self._auth_headers(), timeout=30)
        except requests.RequestException as exc:
            raise UpstoxAPIError(f"Network error fetching candles: {exc}") from exc

        if resp.status_code == 401:
            raise UpstoxAuthError(
                "Upstox returned HTTP 401 — access token has expired or is invalid. "
                "Please log in again via /auth/login or update UPSTOX_ACCESS_TOKEN."
            )
        if not resp.ok:
            raise UpstoxAPIError(
                f"Upstox API error: HTTP {resp.status_code} "
                f"for {instrument_key} ({from_date}→{to_date}). "
                f"Response: {resp.text[:400]}"
            )

        body = resp.json()
        candles = body.get("data", {}).get("candles", [])
        logger.info(
            "Fetched %d candles for %s (%s → %s)",
            len(candles), instrument_key, from_date, to_date,
        )
        # API returns newest-first; reverse to oldest-first
        return list(reversed(candles))

    # ------------------------------------------------------------------
    # Multi-decade chunked fetch
    # ------------------------------------------------------------------

    def fetch_candles_chunked(
        self,
        instrument_key: str,
        from_date: str,
        to_date: str,
        chunk_years: int = 5,
    ) -> list:
        """
        Fetch daily candles over an arbitrary date range by splitting into
        chunks of *chunk_years* years (safely within the 10-year API limit).

        Why chunking?
            The Upstox V3 API allows at most 1 decade (10 years) per daily
            request. For longer histories we issue multiple requests and merge
            the results, deduplicating on the timestamp.

        Args:
            instrument_key: Upstox instrument key.
            from_date:      Overall start 'YYYY-MM-DD'.
            to_date:        Overall end   'YYYY-MM-DD'.
            chunk_years:    Years per chunk (default 5 — well within the limit).

        Returns:
            Merged list of candle arrays, oldest-first, no duplicates.
        """
        all_candles: list = []
        seen_ts: set = set()
        chunk_errors: list[str] = []

        start = datetime.strptime(from_date, "%Y-%m-%d").date()
        end   = datetime.strptime(to_date,   "%Y-%m-%d").date()

        chunk_start = start
        while chunk_start <= end:
            # Advance end of chunk by chunk_years years, capped at overall end
            try:
                next_year = date(
                    chunk_start.year + chunk_years,
                    chunk_start.month,
                    chunk_start.day,
                )
            except ValueError:
                # Handle Feb 29 edge case
                next_year = date(
                    chunk_start.year + chunk_years,
                    chunk_start.month,
                    28,
                )
            chunk_end = min(end, next_year - timedelta(days=1))

            try:
                chunk = self.fetch_candles(
                    instrument_key,
                    str(chunk_start),
                    str(chunk_end),
                )
                for c in chunk:
                    ts = c[0]  # ISO timestamp string — unique per day
                    if ts not in seen_ts:
                        seen_ts.add(ts)
                        all_candles.append(c)
            except UpstoxAPIError as exc:
                msg = f"{chunk_start}→{chunk_end}: {exc}"
                chunk_errors.append(msg)
                logger.warning(
                    "Chunk %s→%s failed for %s: %s",
                    chunk_start, chunk_end, instrument_key, exc,
                )
            chunk_start = chunk_end + timedelta(days=1)

        if not all_candles and chunk_errors:
            raise UpstoxAPIError(
                f"All chunks failed for {instrument_key}: {chunk_errors[0]}"
            )

        logger.info(
            "Total candles for %s: %d (range %s → %s, failed_chunks=%d)",
            instrument_key, len(all_candles), from_date, to_date, len(chunk_errors),
        )
        return all_candles
