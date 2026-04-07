"""
Polymarket API Client
=====================
Handles all HTTP communication with public Polymarket endpoints.
No API key or wallet connection required for read-only operation.

Public endpoints used:
  Gamma API  — https://gamma-api.polymarket.com
      /events    : event + nested-market discovery (primary scan source)
      /markets   : flat market listing

  CLOB API   — https://clob.polymarket.com
      /markets/{condition_id}  : per-market microstructure
      /book                    : orderbook snapshot
      /prices-history          : OHLC-like price time-series
      /spread                  : best bid/ask spread
      /midpoint                : midpoint price
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"

DEFAULT_TIMEOUT = 15
_SESSION = requests.Session()
_SESSION.headers.update(
    {
        "Accept": "application/json",
        "User-Agent": "polymarket-scanner/1.0 (research/monitoring tool)",
    }
)


# ─── low-level HTTP ──────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((requests.Timeout, requests.ConnectionError)),
    reraise=True,
)
def _get(url: str, params: Optional[dict] = None) -> Any:
    """GET with retry/backoff; raises on HTTP errors."""
    try:
        resp = _SESSION.get(url, params=params, timeout=DEFAULT_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.HTTPError as exc:
        logger.warning("HTTP %s for %s: %s", exc.response.status_code, url, exc)
        raise
    except Exception as exc:
        logger.error("Request failed for %s: %s", url, exc)
        raise


def _safe_get(url: str, params: Optional[dict] = None, default: Any = None) -> Any:
    """Like _get but returns *default* instead of raising."""
    try:
        return _get(url, params)
    except Exception:
        return default


# ─── Gamma API ───────────────────────────────────────────────────────────────

def get_events(
    active: bool = True,
    closed: bool = False,
    limit: int = 100,
    offset: int = 0,
    order: str = "volume24hr",
    ascending: bool = False,
    category: Optional[str] = None,
    tag: Optional[str] = None,
) -> list[dict]:
    """
    Fetch a page of events from the Gamma API.

    Events are the primary discovery unit; each event contains nested markets.
    The ``volume24hr`` sort order surfaces the most actively traded events first.
    """
    params: dict[str, Any] = {
        "active": str(active).lower(),
        "closed": str(closed).lower(),
        "limit": limit,
        "offset": offset,
        "order": order,
        "ascending": str(ascending).lower(),
    }
    if category:
        params["category"] = category
    if tag:
        params["tag"] = tag

    raw = _safe_get(f"{GAMMA_BASE}/events", params, default=[])
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        return raw.get("data", raw.get("events", []))
    return []


def get_all_active_events(
    max_pages: int = 15,
    limit: int = 100,
    polite_delay: float = 0.25,
) -> list[dict]:
    """
    Paginate through all active events.

    Stops early when the API returns fewer items than ``limit``
    (signals the last page) or when ``max_pages`` is reached.
    """
    all_events: list[dict] = []
    offset = 0
    for _ in range(max_pages):
        batch = get_events(active=True, limit=limit, offset=offset)
        if not batch:
            break
        all_events.extend(batch)
        if len(batch) < limit:
            break  # last page
        offset += limit
        time.sleep(polite_delay)
    return all_events


def get_markets_gamma(
    active: bool = True,
    closed: bool = False,
    limit: int = 100,
    offset: int = 0,
    order: str = "volume24hr",
    ascending: bool = False,
) -> list[dict]:
    """Fetch a page of markets (flat) from the Gamma API."""
    params: dict[str, Any] = {
        "active": str(active).lower(),
        "closed": str(closed).lower(),
        "limit": limit,
        "offset": offset,
        "order": order,
        "ascending": str(ascending).lower(),
    }
    raw = _safe_get(f"{GAMMA_BASE}/markets", params, default=[])
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        return raw.get("data", raw.get("markets", []))
    return []


def get_event_detail(event_id: str) -> dict:
    """Fetch a single event by ID (includes nested markets)."""
    return _safe_get(f"{GAMMA_BASE}/events/{event_id}", default={}) or {}


def get_market_detail_gamma(market_id: str) -> dict:
    """Fetch a single market by ID from the Gamma API."""
    return _safe_get(f"{GAMMA_BASE}/markets/{market_id}", default={}) or {}


# ─── CLOB API ────────────────────────────────────────────────────────────────

def get_clob_market(condition_id: str) -> dict:
    """
    Fetch per-market microstructure from the CLOB API.

    Returns bestBid, bestAsk, spread, and other execution-quality fields.
    Falls back to an empty dict if unavailable (CLOB data is supplemental).
    """
    return _safe_get(f"{CLOB_BASE}/markets/{condition_id}", default={}) or {}


def get_orderbook(token_id: str) -> dict:
    """
    Fetch the current orderbook snapshot for a YES/NO token.

    The CLOB stores each side (YES/NO) as a separate token identified by
    ``token_id`` (from ``clobTokenIds``).  The first token is typically YES.

    Returns a dict with keys ``bids`` and ``asks``, each a list of
    ``{price, size}`` dicts sorted by price.
    """
    return _safe_get(f"{CLOB_BASE}/book", params={"token_id": token_id}, default={}) or {}


def get_price_history(
    condition_id: str,
    start_ts: int,
    end_ts: int,
    fidelity: int = 60,
) -> list[dict]:
    """
    Fetch OHLC price history from the CLOB API.

    Args:
        condition_id: market condition ID (hex string)
        start_ts: start of range (unix seconds)
        end_ts: end of range (unix seconds)
        fidelity: candle width in minutes (1, 5, 60, 1440 …)

    Returns:
        List of ``{t, p}`` dicts where ``t`` is unix timestamp and ``p``
        is the price at that time.
    """
    params = {
        "market": condition_id,
        "startTs": start_ts,
        "endTs": end_ts,
        "fidelity": fidelity,
    }
    raw = _safe_get(f"{CLOB_BASE}/prices-history", params=params, default={})
    if isinstance(raw, dict):
        return raw.get("history", [])
    if isinstance(raw, list):
        return raw
    return []


def get_spread(token_id: str) -> dict:
    """Fetch bid/ask spread for a token."""
    return _safe_get(f"{CLOB_BASE}/spread", params={"token_id": token_id}, default={}) or {}


def get_midpoint(token_id: str) -> dict:
    """Fetch midpoint price for a token."""
    return _safe_get(f"{CLOB_BASE}/midpoint", params={"token_id": token_id}, default={}) or {}
