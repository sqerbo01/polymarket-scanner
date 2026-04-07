"""
Near-Expiration Capital Deployment Strategy
============================================
Near expiration, irrational orders often remain on near-impossible outcomes.
This module identifies contracts where:
  - Resolution is imminent (hours_to_expiry < 24h)
  - Price is near 0.01 (NO is near certainty) or near 0.99 (YES is near certainty)
  - Remaining uncertainty is genuinely negligible

The trade: deploy capital at very high certainty for a small but nearly
guaranteed return.

Example:
  Buy NO at 0.99 cost → pay $0.99/contract
  Resolution payout = $1.00
  Gross profit = $0.01/contract = ~1% before fees
  Net profit after 2% fee = (1 * 0.98) - 0.99 = -0.01 → marginal

Wait: near-expiry NO at 0.99 means YES=0.01, NO=0.99.
Buy NO at cost = 0.99 → payout at resolution = 1.0 → gross = 0.01
That's only 1% gross and after 2% fee it's negative.

Correction: the real play is:
  Market price for YES is 0.01 (very unlikely YES)
  That means NO has implied price of 0.99 (very likely NO)
  But we BUY the cheap YES at 0.01 ... no that's directional speculation

Actually the near-expiry play is:
  IF an event is ALMOST CERTAIN to resolve YES, but the price is only 0.97
  (not 1.0), then buying YES at 0.97 and collecting 1.0 is a ~3% return.
  Net after fee: 1.0 * (1 - 0.02) - 0.97 = 0.98 - 0.97 = 0.01 = 1%

The correct framing:
  - Find markets where price is between 0.92 and 0.98 AND hours_to_expiry < 12h
    AND the outcome looks nearly certain.
  - OR find markets where the "wrong" side is 0.02–0.05 and someone left a
    large stale sell order at that price.

The key risk is: what looks "nearly certain" may not be.
Use this strategy conservatively with hard position limits.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ─── constants ────────────────────────────────────────────────────────────────

POLYMARKET_FEE_RATE = 0.02

# Windows for near-expiry scanning
NEAR_EXPIRY_HOURS_TIGHT = 6     # < 6h: maximum urgency
NEAR_EXPIRY_HOURS_WIDE = 24     # < 24h: near-expiry window

# Price levels for near-certain outcomes
NEAR_CERTAIN_YES_MIN = 0.92     # YES price above this = near-certain YES
NEAR_CERTAIN_NO_MAX = 0.08      # YES price below this = near-certain NO

# Minimum net profit to bother (after fees)
MIN_NET_PROFIT_PCT = 0.003      # 0.3% net — low bar because near-certain

# Conservative position limit per trade
MAX_POSITION_PER_TRADE = 5_000  # $5,000 max per near-expiry trade

# Minimum liquidity required (both sides need to be fillable)
MIN_LIQUIDITY_NEAR_EXPIRY = 2_000


def compute_near_expiry_metrics(
    price: float,
    side: str,         # "YES" or "NO"
    hours_remaining: float,
    fee_rate: float = POLYMARKET_FEE_RATE,
) -> dict:
    """
    Compute risk/reward for a near-expiry near-certain outcome.

    Args:
        price: the price you pay for the contract (YES price if side=YES,
               implied NO price = 1 - YES_price if side=NO)
        side: "YES" or "NO"
        hours_remaining: hours until resolution

    Returns dict with:
        entry_price, payout, gross_profit, net_profit, net_profit_pct,
        risk_per_unit, reward_per_unit, risk_reward_ratio, urgency
    """
    # Entry cost per unit
    entry = price  # already the cost of the contract

    # Payout at resolution (winning side pays out 1.0, fee deducted)
    payout = 1.0 * (1.0 - fee_rate)

    # Gross: payout - cost
    gross = payout - entry
    net_profit_pct = gross / entry * 100 if entry > 0 else 0.0

    # Risk: if we're wrong, we lose the entry price
    risk = entry
    reward = gross

    urgency = "imminent" if hours_remaining <= NEAR_EXPIRY_HOURS_TIGHT else "near"

    return {
        "side": side,
        "entry_price": round(entry, 5),
        "payout": round(payout, 5),
        "gross_profit": round(gross, 5),
        "net_profit_pct": round(net_profit_pct, 3),
        "risk_per_unit": round(risk, 5),
        "reward_per_unit": round(reward, 5),
        "risk_reward_ratio": round(risk / max(reward, 1e-9), 2),
        "urgency": urgency,
        "is_profitable": gross > 0 and net_profit_pct >= MIN_NET_PROFIT_PCT * 100,
    }


def _assess_certainty_confidence(m: dict, side: str) -> str:
    """
    Heuristic confidence that a near-certain outcome is ACTUALLY near-certain.

    This is the critical risk factor. We look for:
    - Volume activity (are others trading it at this price?)
    - Very short expiry (< 2h = almost resolved)
    - High liquidity on the "right" side
    Returns: "high" | "medium" | "low"
    """
    hours = m.get("hours_to_expiry") or float("inf")
    vol24 = m.get("volume_24h") or 0.0
    liquidity = m.get("liquidity") or 0.0
    price = m.get("price") or 0.5

    # Very short time → the market has essentially resolved
    if hours <= 1:
        return "high"
    if hours <= 3 and (price >= 0.96 or price <= 0.04):
        return "high"

    # Active market with consistent pricing → confirmed by other traders
    if vol24 > 1000 and liquidity > 5000:
        if (side == "YES" and price >= 0.95) or (side == "NO" and price <= 0.05):
            return "high"
        return "medium"

    if liquidity > 2000:
        return "medium"

    return "low"


def scan_near_expiry(markets: list[dict]) -> list[dict]:
    """
    Scan for near-expiry near-certain outcome opportunities.

    Returns list of opportunity dicts sorted by:
    1. Actionable (profitable after fees)
    2. Urgency (imminent > near)
    3. Net profit % descending
    """
    opportunities = []

    for m in markets:
        hours = m.get("hours_to_expiry") or float("inf")
        price = m.get("price") or 0.5
        liquidity = m.get("liquidity") or 0.0

        # Time window check
        if hours <= 0 or hours > NEAR_EXPIRY_HOURS_WIDE:
            continue
        if liquidity < MIN_LIQUIDITY_NEAR_EXPIRY:
            continue

        # Near-certain YES (price 0.92–0.99)
        if NEAR_CERTAIN_YES_MIN <= price <= 0.995:
            side = "YES"
            metrics = compute_near_expiry_metrics(price, side, hours)
            confidence = _assess_certainty_confidence(m, side)

        # Near-certain NO (YES price 0.005–0.08 → NO is cheap)
        elif NEAR_CERTAIN_NO_MAX >= price >= 0.005:
            side = "NO"
            # Cost of NO contract = 1 - YES_price
            no_price = 1.0 - price
            metrics = compute_near_expiry_metrics(no_price, side, hours)
            confidence = _assess_certainty_confidence(m, side)

        else:
            continue

        if not metrics["is_profitable"] and confidence != "high":
            continue

        # Suggested position size: scale with confidence and liquidity
        conf_scalar = {"high": 1.0, "medium": 0.5, "low": 0.2}.get(confidence, 0.2)
        liq_limit = min(liquidity * 0.10, MAX_POSITION_PER_TRADE)
        suggested_size = liq_limit * conf_scalar

        opportunities.append(
            {
                # market info
                "market_id": m.get("market_id", ""),
                "question": m.get("question", ""),
                "event_title": m.get("event_title", ""),
                "category": m.get("category", ""),
                "hours_to_expiry": hours,
                "liquidity": liquidity,
                "volume_24h": m.get("volume_24h") or 0.0,
                "spread": m.get("spread") or 0.0,
                # trade details
                **metrics,
                # risk assessment
                "certainty_confidence": confidence,
                "suggested_size_usd": round(suggested_size, 2),
                "max_loss_usd": round(suggested_size * metrics["entry_price"], 2),
                "expected_profit_usd": round(
                    suggested_size * metrics["gross_profit"] / metrics["entry_price"], 2
                ),
                # risk warnings
                "risk_warnings": _build_risk_warnings(m, metrics, confidence),
            }
        )

    # Sort: actionable + imminent first, then by net profit
    opportunities.sort(
        key=lambda x: (
            not x["is_profitable"],
            x["urgency"] != "imminent",
            -x["net_profit_pct"],
        )
    )
    return opportunities


def _build_risk_warnings(m: dict, metrics: dict, confidence: str) -> list[str]:
    """Build plain-English risk warnings for a near-expiry trade."""
    warnings = []

    if confidence == "low":
        warnings.append(
            "LOW confidence in near-certain outcome — the market may have more "
            "uncertainty than the price suggests."
        )

    if metrics["risk_reward_ratio"] > 50:
        warnings.append(
            f"Risk/reward ratio is {metrics['risk_reward_ratio']:.0f}:1 — "
            f"a single loss undoes many wins. Size very conservatively."
        )

    hours = m.get("hours_to_expiry") or 0
    if hours > 8:
        warnings.append(
            f"Still {hours:.0f}h until resolution — new information could change the outcome."
        )

    spread = m.get("spread") or 0.0
    if spread > 0.04:
        warnings.append(
            f"Spread is {spread:.3f} — execution may not be at displayed price."
        )

    if not warnings:
        warnings.append("No major red flags, but validate the underlying event state before trading.")

    return warnings
