"""
Watchlist Manager
=================
Persists a user watchlist to a local JSON file.

Features
--------
* Add / remove markets
* Record price snapshots on each check-in so price history can be tracked
* Alert detection: price move, spread widening, liquidity drop, near-expiry

Storage format (data/watchlist.json)
--------------------------------------
{
    "<market_id>": {
        "market_id": str,
        "question": str,
        "condition_id": str,
        "added_at": ISO-8601 string,
        "snapshots": [
            {"ts": ISO-8601, "price": float, "spread": float,
             "liquidity": float, "volume_24h": float}
        ]
    }
}
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_PATH = Path(__file__).parent.parent / "data" / "watchlist.json"

# Alert thresholds
ALERT_PRICE_MOVE = 0.05        # 5% move since last snapshot
ALERT_SPREAD_WIDEN = 0.03      # spread widened by 3 percentage points
ALERT_LIQUIDITY_DROP = 0.25    # liquidity dropped 25%
ALERT_NEAR_EXPIRY_HOURS = 24   # less than 24h to expiry


class WatchlistManager:
    """Thread-safe (single-process) watchlist backed by a local JSON file."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else _DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        self._load()

    # ── persistence ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    self._data = json.load(fh)
            except Exception as exc:
                logger.warning("Could not load watchlist: %s", exc)
                self._data = {}
        else:
            self._data = {}

    def _save(self) -> None:
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2, default=str)
        except Exception as exc:
            logger.error("Could not save watchlist: %s", exc)

    # ── public API ────────────────────────────────────────────────────────────

    def add(self, market: dict) -> None:
        """Add a market to the watchlist (idempotent)."""
        mid = market.get("market_id", "")
        if not mid:
            return
        if mid not in self._data:
            self._data[mid] = {
                "market_id": mid,
                "question": market.get("question", ""),
                "condition_id": market.get("condition_id", ""),
                "event_title": market.get("event_title", ""),
                "category": market.get("category", ""),
                "added_at": datetime.now(tz=timezone.utc).isoformat(),
                "snapshots": [],
            }
        self._take_snapshot(mid, market)
        self._save()

    def remove(self, market_id: str) -> bool:
        """Remove a market from the watchlist. Returns True if it was present."""
        if market_id in self._data:
            del self._data[market_id]
            self._save()
            return True
        return False

    def contains(self, market_id: str) -> bool:
        return market_id in self._data

    def get_all(self) -> dict[str, dict]:
        """Return a copy of all watchlist entries."""
        return dict(self._data)

    def update_snapshot(self, market: dict) -> None:
        """Record a fresh price/spread/liquidity snapshot for an existing entry."""
        mid = market.get("market_id", "")
        if mid in self._data:
            self._take_snapshot(mid, market)
            self._save()

    def get_snapshots(self, market_id: str) -> list[dict]:
        """Return the price-snapshot history for a market."""
        return self._data.get(market_id, {}).get("snapshots", [])

    def market_ids(self) -> list[str]:
        return list(self._data.keys())

    # ── snapshot helpers ─────────────────────────────────────────────────────

    def _take_snapshot(self, market_id: str, market: dict) -> None:
        snap = {
            "ts": datetime.now(tz=timezone.utc).isoformat(),
            "price": market.get("price"),
            "spread": market.get("spread"),
            "liquidity": market.get("liquidity"),
            "volume_24h": market.get("volume_24h"),
            "opportunity_score": market.get("opportunity_score"),
        }
        self._data[market_id]["snapshots"].append(snap)
        # Keep last 200 snapshots to avoid unbounded growth
        self._data[market_id]["snapshots"] = self._data[market_id]["snapshots"][-200:]

    # ── alert detection ───────────────────────────────────────────────────────

    def check_alerts(self, market: dict) -> list[dict]:
        """
        Compare the latest market state against the previous snapshot and
        return a list of alert dicts.

        Each alert: {"type": str, "message": str, "severity": str}
        """
        mid = market.get("market_id", "")
        snaps = self.get_snapshots(mid)
        if len(snaps) < 2:
            return []

        prev = snaps[-2]  # second-to-last (last was just written)
        alerts = []

        # Price move alert
        p_now = market.get("price") or 0.0
        p_prev = prev.get("price") or p_now
        if abs(p_now - p_prev) >= ALERT_PRICE_MOVE:
            direction = "up" if p_now > p_prev else "down"
            alerts.append(
                {
                    "type": "price_move",
                    "message": f"Price moved {direction}: {p_prev:.3f} → {p_now:.3f}",
                    "severity": "high" if abs(p_now - p_prev) > 0.10 else "medium",
                }
            )

        # Spread widening alert
        s_now = market.get("spread") or 0.0
        s_prev = prev.get("spread") or s_now
        if s_now - s_prev >= ALERT_SPREAD_WIDEN:
            alerts.append(
                {
                    "type": "spread_widening",
                    "message": f"Spread widened: {s_prev:.3f} → {s_now:.3f}",
                    "severity": "medium",
                }
            )

        # Liquidity drop alert
        liq_now = market.get("liquidity") or 0.0
        liq_prev = prev.get("liquidity") or max(liq_now, 1.0)
        if liq_prev > 0 and (liq_now / liq_prev) < (1 - ALERT_LIQUIDITY_DROP):
            pct = (1 - liq_now / liq_prev) * 100
            alerts.append(
                {
                    "type": "liquidity_drop",
                    "message": f"Liquidity dropped {pct:.0f}%: ${liq_prev:,.0f} → ${liq_now:,.0f}",
                    "severity": "high",
                }
            )

        # Near-expiry alert
        hours = market.get("hours_to_expiry")
        if hours is not None and 0 < hours <= ALERT_NEAR_EXPIRY_HOURS:
            alerts.append(
                {
                    "type": "near_expiry",
                    "message": f"Market resolves in ~{hours:.1f}h",
                    "severity": "high",
                }
            )

        return alerts
