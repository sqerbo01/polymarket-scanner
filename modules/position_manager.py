"""
Position Manager — Buy-Low-Sell-Before-Resolution Tracker
===========================================================
Maintains a paper / research tracking ledger of simulated positions.

This module does NOT execute real trades.  It tracks:
  - Simulated entries at noted prices
  - Target sell prices
  - Stop-loss levels
  - Expected holding periods
  - P&L tracking as market prices update

Each position represents a "buy low, sell before resolution" trade thesis:
  - enter when contract is temporarily cheap
  - sell when price recovers to target
  - stop out if price drops further than tolerable

Storage: local JSON file (data/positions.json)

Position states
---------------
  open           — active, monitoring
  target_hit     — price crossed target (suggested action: SELL)
  stop_hit       — price crossed stop-loss (suggested action: EXIT)
  closed_manual  — user manually closed
  expired        — market resolved before exit
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_PATH = Path(__file__).parent.parent / "data" / "positions.json"

STRATEGY_TYPES = [
    "buy_low_sell_before_resolution",
    "mispricing_fade",
    "near_expiry",
    "arbitrage",
    "stale_order",
    "contrarian",
    "complex_market",
    "custom",
]


class PositionManager:
    """Local paper-trade tracker for buy-low-sell-before-resolution positions."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else _DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._positions: dict[str, dict] = {}
        self._load()

    # ── persistence ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    self._positions = json.load(fh)
            except Exception as exc:
                logger.warning("Could not load positions: %s", exc)
                self._positions = {}

    def _save(self) -> None:
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self._positions, fh, indent=2, default=str)
        except Exception as exc:
            logger.error("Could not save positions: %s", exc)

    # ── public API ────────────────────────────────────────────────────────────

    def open_position(
        self,
        market: dict,
        entry_price: float,
        side: str,                  # "YES" or "NO"
        target_price: float,
        stop_loss: float,
        size_usd: float = 100.0,
        strategy: str = "buy_low_sell_before_resolution",
        expected_holding_hours: float = 24.0,
        notes: str = "",
    ) -> str:
        """
        Record a new paper position.

        Returns the position_id (UUID).
        """
        pid = str(uuid.uuid4())[:8]
        now = datetime.now(tz=timezone.utc).isoformat()

        position = {
            "position_id": pid,
            "market_id": market.get("market_id", ""),
            "condition_id": market.get("condition_id", ""),
            "question": market.get("question", ""),
            "event_title": market.get("event_title", ""),
            "category": market.get("category", ""),
            "side": side,
            "strategy": strategy,
            # prices
            "entry_price": round(entry_price, 5),
            "current_price": round(entry_price, 5),
            "target_price": round(target_price, 5),
            "stop_loss": round(stop_loss, 5),
            # sizing
            "size_usd": size_usd,
            "contracts": size_usd / entry_price if entry_price > 0 else 0,
            # timing
            "entered_at": now,
            "expected_holding_hours": expected_holding_hours,
            "hours_to_expiry_at_entry": market.get("hours_to_expiry") or 0,
            # status
            "status": "open",
            "exit_price": None,
            "exit_at": None,
            "pnl_usd": None,
            "pnl_pct": None,
            # metadata
            "notes": notes,
            "price_snapshots": [
                {"ts": now, "price": entry_price}
            ],
        }
        self._positions[pid] = position
        self._save()
        return pid

    def update_price(self, position_id: str, current_price: float) -> dict:
        """
        Update the current price of a position and check if target/stop are hit.

        Returns the updated position dict including any status change.
        """
        pos = self._positions.get(position_id)
        if not pos or pos["status"] not in ("open",):
            return pos or {}

        pos["current_price"] = round(current_price, 5)

        # Unrealised P&L
        entry = pos["entry_price"]
        side = pos["side"]
        contracts = pos.get("contracts") or (pos["size_usd"] / entry if entry > 0 else 0)

        if side == "YES":
            pnl_per_contract = current_price - entry
        else:
            # For NO contracts: we paid (1 - YES_price_at_entry) ≈ entry
            # Value now = (1 - current_YES_price)
            pnl_per_contract = (1.0 - current_price) - entry

        pnl_usd = pnl_per_contract * contracts
        pnl_pct = (pnl_per_contract / entry * 100) if entry > 0 else 0.0

        pos["pnl_usd"] = round(pnl_usd, 4)
        pos["pnl_pct"] = round(pnl_pct, 3)

        # Snapshot
        now = datetime.now(tz=timezone.utc).isoformat()
        pos["price_snapshots"].append({"ts": now, "price": current_price})
        pos["price_snapshots"] = pos["price_snapshots"][-100:]

        # Check triggers
        target = pos["target_price"]
        stop = pos["stop_loss"]

        if side == "YES":
            if current_price >= target:
                pos["status"] = "target_hit"
            elif current_price <= stop:
                pos["status"] = "stop_hit"
        else:  # NO — we profit when YES falls
            implied_no = 1.0 - current_price
            implied_no_entry = 1.0 - entry
            if implied_no >= implied_no_entry + (target - entry):
                pos["status"] = "target_hit"
            elif implied_no <= implied_no_entry - (entry - stop):
                pos["status"] = "stop_hit"

        self._positions[position_id] = pos
        self._save()
        return pos

    def close_position(
        self, position_id: str, exit_price: float, reason: str = "manual"
    ) -> dict:
        """Close a position at exit_price."""
        pos = self._positions.get(position_id)
        if not pos:
            return {}

        pos = self.update_price(position_id, exit_price)
        pos["exit_price"] = round(exit_price, 5)
        pos["exit_at"] = datetime.now(tz=timezone.utc).isoformat()
        pos["status"] = f"closed_{reason}"
        # Finalise P&L
        entry = pos["entry_price"]
        side = pos["side"]
        contracts = pos.get("contracts") or 0

        if side == "YES":
            final_pnl_per = exit_price - entry
        else:
            final_pnl_per = (1.0 - exit_price) - entry

        pos["pnl_usd"] = round(final_pnl_per * contracts, 4)
        pos["pnl_pct"] = round(final_pnl_per / entry * 100, 3) if entry > 0 else 0.0

        self._positions[position_id] = pos
        self._save()
        return pos

    def batch_update(self, markets: list[dict]) -> list[dict]:
        """
        Update all open positions using the latest market prices.

        Returns list of positions with status changes.
        """
        market_map = {m["market_id"]: m for m in markets}
        changed = []

        for pid, pos in list(self._positions.items()):
            if pos.get("status") != "open":
                continue
            mid = pos.get("market_id", "")
            if mid not in market_map:
                continue
            m = market_map[mid]
            current_price = m.get("price") or pos["current_price"]
            prev_status = pos["status"]
            updated = self.update_price(pid, current_price)
            if updated.get("status") != prev_status:
                changed.append(updated)

        return changed

    def get_all(self) -> list[dict]:
        return list(self._positions.values())

    def get_open(self) -> list[dict]:
        return [p for p in self._positions.values() if p.get("status") == "open"]

    def get_alerts(self) -> list[dict]:
        """Return positions with status changes requiring attention."""
        return [
            p for p in self._positions.values()
            if p.get("status") in ("target_hit", "stop_hit")
        ]

    def summary_stats(self) -> dict:
        """Aggregate P&L and win-rate across all closed positions."""
        closed = [
            p for p in self._positions.values()
            if p.get("status", "").startswith("closed")
            and p.get("pnl_usd") is not None
        ]
        if not closed:
            return {
                "total_closed": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                "total_pnl_usd": 0.0, "avg_pnl_pct": 0.0,
            }

        pnls = [p["pnl_usd"] for p in closed]
        wins = sum(1 for x in pnls if x > 0)
        total_pnl = sum(pnls)
        avg_pnl_pct = sum(p["pnl_pct"] for p in closed) / len(closed)

        return {
            "total_closed": len(closed),
            "wins": wins,
            "losses": len(closed) - wins,
            "win_rate": round(wins / len(closed) * 100, 1),
            "total_pnl_usd": round(total_pnl, 2),
            "avg_pnl_pct": round(avg_pnl_pct, 2),
        }
