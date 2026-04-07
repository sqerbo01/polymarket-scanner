"""
Arbitrage Scanner — YES + NO < 1
=================================
Detects guaranteed-profit setups where buying both sides of a binary market
simultaneously locks in a profit at resolution, regardless of outcome.

Math
----
A Polymarket binary market resolves to either 1.0 (YES wins) or 0.0 (NO wins).
If you buy:
    q_yes  contracts of YES at price  p_yes
    q_no   contracts of NO  at price  p_no

Your guaranteed payout (per contract unit) is 1.0.
Cost = p_yes + p_no  (if q_yes = q_no = 1)
Gross profit = 1.0 - (p_yes + p_no)

Polymarket charges approximately 2% fee on trade value.
Net profit after fees = gross_profit - 2 * fee_rate * 1.0
                      = (1 - p_yes - p_no) - 2 * fee_rate

Fee note: the fee is deducted from winnings, so actual net per unit:
    payout_net = 1.0 * (1 - fee_rate)
    net_profit = payout_net - (p_yes + p_no)
               = (1 - fee_rate) - (p_yes + p_no)

Partial-fill risk
-----------------
If only one side fills, the position becomes directional and unhedged.
This module flags that risk explicitly and skips opportunities below a
liquidity threshold that makes simultaneous execution impractical.

Public data availability
-------------------------
YES/NO prices come from outcomePrices[0] and outcomePrices[1].
Liquidity on each side is approximated from market-level liquidity.
True per-side orderbook depth requires CLOB calls (done on demand).
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ─── constants ────────────────────────────────────────────────────────────────

POLYMARKET_FEE_RATE = 0.02        # 2% fee on resolved payout
MIN_NET_PROFIT_PCT = 0.02         # require ≥ 2% net profit after fees to flag
MIN_SIDE_LIQUIDITY = 200          # $ min liquidity on each outcome side
MAX_ARB_SPREAD_TOTAL = 0.97       # only flag if total < this (0.97 after fees ≈ 0% net)
PARTIAL_FILL_WARN_THRESHOLD = 0.05  # liquidity asymmetry ratio → warn about partial fill

# ─── core logic ──────────────────────────────────────────────────────────────

def compute_arb_metrics(yes_price: float, no_price: float) -> dict:
    """
    Compute arbitrage metrics for a YES+NO pair.

    Returns:
        gross_profit   : 1.0 - (yes + no)                 [before fees]
        net_profit     : (1 - fee_rate) - (yes + no)      [after single-round-trip fees]
        gross_profit_pct : gross_profit as %
        net_profit_pct   : net_profit as %
        total_cost       : yes_price + no_price
        is_arb           : bool — net profit > MIN_NET_PROFIT_PCT
        fee_drag         : fee cost in dollar terms per unit
    """
    total_cost = yes_price + no_price
    gross_profit = 1.0 - total_cost
    # Payout net of fee on the winning side (fee applied to winnings)
    payout_net = 1.0 - POLYMARKET_FEE_RATE
    net_profit = payout_net - total_cost
    fee_drag = POLYMARKET_FEE_RATE

    return {
        "yes_price": yes_price,
        "no_price": no_price,
        "total_cost": round(total_cost, 5),
        "gross_profit": round(gross_profit, 5),
        "net_profit": round(net_profit, 5),
        "gross_profit_pct": round(gross_profit * 100, 2),
        "net_profit_pct": round(net_profit * 100, 2),
        "fee_drag": fee_drag,
        "is_arb": net_profit >= MIN_NET_PROFIT_PCT,
    }


def _liquidity_ok(market: dict) -> tuple[bool, str]:
    """
    Heuristic liquidity check.

    Polymarket's Gamma API reports total market liquidity (both sides combined).
    We approximate each side as ~half of total liquidity.  If CLOB orderbook
    data is available (token_ids present), per-side depth could be checked
    more precisely — that is done in the UI on demand.
    """
    liq = market.get("liquidity") or 0.0
    per_side_est = liq / 2.0

    if per_side_est < MIN_SIDE_LIQUIDITY:
        return False, f"Estimated per-side liquidity ${per_side_est:,.0f} < ${MIN_SIDE_LIQUIDITY}"

    # Check for severe asymmetry if we have bid/ask data
    bid = market.get("best_bid") or 0.0
    ask = market.get("best_ask") or 0.0
    if bid > 0 and ask > 0:
        # Wide spread suggests one side is thin
        spread = ask - bid
        if spread > 0.20:
            return False, f"Spread {spread:.3f} too wide — partial-fill risk"

    return True, "OK"


def _partial_fill_warning(market: dict) -> Optional[str]:
    """
    Returns a warning string if the two sides appear asymmetrically liquid,
    which would make simultaneous execution dangerous.
    """
    prices = market.get("outcome_prices", [])
    if len(prices) < 2:
        return None
    yes_p, no_p = prices[0], prices[1]
    # If one side is near 0.99+ and the other near 0.01, the thin side will be
    # hard to fill cleanly
    if min(yes_p, no_p) < 0.03:
        return (
            f"One side is priced at {min(yes_p, no_p):.3f} — "
            f"very thin market; partial fill would leave you directional."
        )
    return None


# ─── scanner ─────────────────────────────────────────────────────────────────

def scan_arbitrage(markets: list[dict]) -> list[dict]:
    """
    Scan all markets for YES+NO < 1 arbitrage opportunities.

    Returns a list of opportunity dicts sorted by net_profit_pct descending.
    Each dict contains:
        - all fields from compute_arb_metrics()
        - market metadata (question, category, hours_to_expiry, liquidity)
        - liquidity_ok, liquidity_note
        - partial_fill_warning
        - actionable: bool (True only if net profit > threshold AND liquidity OK)
    """
    opportunities = []

    for m in markets:
        prices = m.get("outcome_prices", [])
        if len(prices) < 2:
            continue

        yes_p = float(prices[0])
        no_p = float(prices[1])

        # Quick early exit: only investigate if total < MAX_ARB_SPREAD_TOTAL
        if yes_p + no_p >= MAX_ARB_SPREAD_TOTAL:
            continue

        metrics = compute_arb_metrics(yes_p, no_p)
        liq_ok, liq_note = _liquidity_ok(m)
        pf_warn = _partial_fill_warning(m)

        hours = m.get("hours_to_expiry") or float("inf")

        opportunities.append(
            {
                # arb metrics
                **metrics,
                # market identity
                "market_id": m.get("market_id", ""),
                "question": m.get("question", ""),
                "event_title": m.get("event_title", ""),
                "category": m.get("category", ""),
                "hours_to_expiry": hours,
                "liquidity": m.get("liquidity") or 0.0,
                "volume_24h": m.get("volume_24h") or 0.0,
                "condition_id": m.get("condition_id", ""),
                "token_ids": m.get("token_ids", []),
                # quality checks
                "liquidity_ok": liq_ok,
                "liquidity_note": liq_note,
                "partial_fill_warning": pf_warn,
                "actionable": (
                    metrics["is_arb"]
                    and liq_ok
                    and pf_warn is None
                    and hours > 0.5  # don't arb markets resolving in < 30 min
                ),
                # sizing helper: max capital to deploy given liquidity
                "max_position_usd": min(
                    (m.get("liquidity") or 0.0) * 0.10,  # 10% of pool is conservative
                    10_000,
                ),
            }
        )

    # Sort: actionable first, then by net profit
    opportunities.sort(
        key=lambda x: (not x["actionable"], -x["net_profit_pct"])
    )
    return opportunities


# ─── expected-value helpers ──────────────────────────────────────────────────

def arb_expected_value(net_profit_pct: float, capital: float) -> float:
    """
    Dollar EV of deploying *capital* USD into a confirmed arb.
    Assumes 100% fill probability (conservative: size to available liquidity).
    """
    return capital * net_profit_pct / 100.0


def risk_adjusted_size(
    liquidity: float,
    net_profit_pct: float,
    max_size: float = 10_000.0,
    fill_fraction: float = 0.08,
) -> float:
    """
    Suggest a position size that is unlikely to move the market.

    fill_fraction: fraction of total market liquidity we are willing to take.
    This is conservative by default (8%) to reduce market-impact and
    partial-fill risk.
    """
    liq_limit = liquidity * fill_fraction
    # Also scale down if profit margin is thin (less cushion for slippage)
    margin_scalar = min(1.0, net_profit_pct / 5.0)  # full size at 5%+ net
    return min(liq_limit * margin_scalar, max_size)
