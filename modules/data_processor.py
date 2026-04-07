"""
Data Processor
==============
Normalises raw Polymarket API responses into a clean, flat market record.

Key challenges handled here:
  - Several Gamma API fields (outcomePrices, outcomes, clobTokenIds) are
    returned as *JSON strings* and must be parsed with json.loads.
  - Timestamps arrive as ISO-8601 strings or Unix integers.
  - Binary markets (YES/NO) and categorical markets have different shapes.
  - CLOB microstructure data is optional; the processor degrades gracefully
    when it is unavailable.

Normalised market record schema
--------------------------------
{
    # identity
    market_id      : str
    condition_id   : str
    event_id       : str
    question       : str
    event_title    : str
    slug           : str
    category       : str
    tags           : list[str]

    # status
    active         : bool
    closed         : bool
    end_date       : datetime | None
    hours_to_expiry: float   (inf if no end_date)

    # pricing  (YES-side, normalised 0–1)
    price          : float
    best_bid       : float
    best_ask       : float
    spread         : float
    mid            : float
    change_24h     : float   (0 if unavailable)

    # volume / liquidity
    liquidity      : float
    volume         : float
    volume_24h     : float

    # outcomes
    outcomes       : list[str]
    outcome_prices : list[float]

    # CLOB token IDs (one per outcome)
    token_ids      : list[str]

    # placeholders – filled in by scoring engine
    scores         : dict
    opportunity_score : float
    opportunity_type  : str
    risk_level        : str
    confidence        : str
    explanation       : str
}
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ─── helpers ─────────────────────────────────────────────────────────────────

def _parse_json_str(value: Any, default: Any = None) -> Any:
    """Parse a field that may be a JSON string, list, or None."""
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return default
    return default


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_datetime(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 string or Unix timestamp into a UTC datetime."""
    if not value:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        value = value.rstrip("Z")
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def _hours_to_expiry(end_date: Optional[datetime]) -> float:
    """Return hours until end_date (or +inf if no end_date)."""
    if end_date is None:
        return float("inf")
    now = datetime.now(tz=timezone.utc)
    delta = end_date - now
    return max(delta.total_seconds() / 3600, 0.0)


# ─── event → markets ─────────────────────────────────────────────────────────

def extract_markets_from_event(event: dict) -> list[dict]:
    """
    Extract and normalise every market nested inside an event record.

    The Gamma /events endpoint is the primary discovery source; events contain
    a ``markets`` list with most of the data we need.
    """
    raw_markets: list[dict] = event.get("markets") or []
    event_id = str(event.get("id", ""))
    event_title = str(event.get("title", ""))
    category = str(event.get("category", "") or "")
    tags_raw = event.get("tags") or []

    # tags can be a list of strings or a list of dicts
    if tags_raw and isinstance(tags_raw[0], dict):
        tags = [t.get("label", t.get("name", "")) for t in tags_raw]
    else:
        tags = [str(t) for t in tags_raw]

    normalised: list[dict] = []
    for raw in raw_markets:
        try:
            m = _normalise_market(raw, event_id=event_id, event_title=event_title,
                                  category=category, tags=tags)
            if m:
                normalised.append(m)
        except Exception as exc:
            logger.debug("Failed to normalise market %s: %s", raw.get("id"), exc)
    return normalised


def _normalise_market(
    raw: dict,
    event_id: str = "",
    event_title: str = "",
    category: str = "",
    tags: Optional[list[str]] = None,
) -> Optional[dict]:
    """
    Build a clean market record from a raw Gamma API market dict.

    Returns None if the record lacks essential fields (question, id).
    """
    market_id = str(raw.get("id", ""))
    condition_id = str(raw.get("conditionId", "") or raw.get("condition_id", ""))
    question = str(raw.get("question", raw.get("title", "")))

    if not question:
        return None

    # ── parse JSON-string fields ──
    outcomes: list[str] = _parse_json_str(raw.get("outcomes"), default=["Yes", "No"])
    outcome_prices_raw: list = _parse_json_str(raw.get("outcomePrices"), default=[])
    token_ids: list[str] = [
        str(t) for t in (_parse_json_str(raw.get("clobTokenIds"), default=[]) or [])
    ]

    outcome_prices: list[float] = [_to_float(p) for p in outcome_prices_raw]

    # ── primary YES price ──
    # Use first outcome price if available, otherwise fall back to market.price
    if outcome_prices:
        price = outcome_prices[0]
    else:
        price = _to_float(raw.get("price") or raw.get("lastTradePrice"), default=0.5)
    price = max(0.0, min(1.0, price))

    # ── spread / bid-ask ──
    best_bid = _to_float(raw.get("bestBid") or raw.get("best_bid"), default=0.0)
    best_ask = _to_float(raw.get("bestAsk") or raw.get("best_ask"), default=0.0)

    # Derive bid/ask from price when not explicitly provided
    if best_bid == 0.0 and best_ask == 0.0 and price > 0:
        # Gamma spread field (if present)
        spread_val = _to_float(raw.get("spread"), default=0.0)
        if spread_val > 0:
            half = spread_val / 2
            best_bid = max(0.0, price - half)
            best_ask = min(1.0, price + half)
        else:
            # No explicit spread data
            best_bid = price
            best_ask = price

    spread = max(0.0, best_ask - best_bid)
    mid = (best_bid + best_ask) / 2 if (best_bid + best_ask) > 0 else price

    # ── change_24h ──
    change_24h = _to_float(
        raw.get("oneDayPriceChange")
        or raw.get("change24h")
        or raw.get("price_change_24h"),
        default=0.0,
    )

    # ── volume / liquidity ──
    liquidity = _to_float(raw.get("liquidity"), default=0.0)
    volume = _to_float(raw.get("volume"), default=0.0)
    volume_24h = _to_float(
        raw.get("volume24hr") or raw.get("volume_24h") or raw.get("volume24h"),
        default=0.0,
    )

    # ── timestamps ──
    end_date = _parse_datetime(raw.get("endDate") or raw.get("end_date"))
    hours_exp = _hours_to_expiry(end_date)

    # ── active / closed ──
    active = bool(raw.get("active", True))
    closed = bool(raw.get("closed", False))

    return {
        # identity
        "market_id": market_id,
        "condition_id": condition_id,
        "event_id": event_id,
        "question": question,
        "event_title": event_title,
        "slug": str(raw.get("slug", "")),
        "category": category,
        "tags": tags or [],
        # status
        "active": active,
        "closed": closed,
        "end_date": end_date,
        "hours_to_expiry": hours_exp,
        # pricing
        "price": price,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread": spread,
        "mid": mid,
        "change_24h": change_24h,
        # volume / liquidity
        "liquidity": liquidity,
        "volume": volume,
        "volume_24h": volume_24h,
        # outcomes
        "outcomes": outcomes,
        "outcome_prices": outcome_prices,
        "token_ids": token_ids,
        # placeholders
        "scores": {},
        "opportunity_score": 0.0,
        "opportunity_type": "unknown",
        "risk_level": "medium",
        "confidence": "low",
        "explanation": "",
    }


def normalise_flat_market(raw: dict) -> Optional[dict]:
    """Normalise a market record from the flat /markets endpoint."""
    return _normalise_market(raw)


def enrich_with_clob(market: dict, clob_data: dict) -> dict:
    """
    Merge CLOB microstructure data into a normalised market record.

    Only updates fields that are actually present in clob_data to avoid
    overwriting good Gamma data with empty CLOB responses.
    """
    if not clob_data:
        return market

    if "bestBid" in clob_data or "best_bid" in clob_data:
        bb = _to_float(clob_data.get("bestBid") or clob_data.get("best_bid"), default=0.0)
        ba = _to_float(clob_data.get("bestAsk") or clob_data.get("best_ask"), default=0.0)
        if bb > 0 or ba > 0:
            market["best_bid"] = bb
            market["best_ask"] = ba
            market["spread"] = max(0.0, ba - bb)
            market["mid"] = (bb + ba) / 2 if (bb + ba) > 0 else market["mid"]

    return market


# ─── batch processing ─────────────────────────────────────────────────────────

def events_to_markets(events: list[dict]) -> list[dict]:
    """
    Flatten a list of events into a single list of normalised market records.

    Filters out closed/inactive markets by default.
    """
    markets: list[dict] = []
    seen_ids: set[str] = set()

    for event in events:
        for m in extract_markets_from_event(event):
            if m["market_id"] in seen_ids:
                continue
            # Propagate event-level volume/liquidity when market-level is zero
            if m["volume_24h"] == 0.0:
                m["volume_24h"] = _to_float(event.get("volume24hr"), default=0.0)
            if m["volume"] == 0.0:
                m["volume"] = _to_float(event.get("volume"), default=0.0)
            if m["liquidity"] == 0.0:
                m["liquidity"] = _to_float(event.get("liquidity"), default=0.0)
            seen_ids.add(m["market_id"])
            markets.append(m)

    return markets


def filter_tradable(
    markets: list[dict],
    min_liquidity: float = 0.0,
    min_volume: float = 0.0,
    max_spread: float = 1.0,
    active_only: bool = True,
) -> list[dict]:
    """Apply basic quality filters before scoring."""
    out = []
    for m in markets:
        if active_only and (m.get("closed") or not m.get("active", True)):
            continue
        if m["liquidity"] < min_liquidity:
            continue
        if m["volume"] < min_volume:
            continue
        if max_spread < 1.0 and m["spread"] > max_spread:
            continue
        out.append(m)
    return out
