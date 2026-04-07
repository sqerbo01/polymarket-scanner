"""
Repricing & Buy-Low-Sell-Before-Resolution Engine
===================================================
Implements the "Buy Low, Sell Before Resolution" trading mode.

The core insight is that you do NOT need to be right about the final outcome
to profit.  A contract at 0.05 that reprices to 0.07 generates a 40% gain
without the event ever resolving.

This module provides:
  1. Repricing speed estimation — how fast is this market likely to correct?
  2. Exit probability estimation — can you get out at the target?
  3. Buy-low opportunity detection — which contracts are cheapest vs fair value?
  4. Complex-market priority — which markets are hardest for bots to price?

Repricing speed model
----------------------
Faster repricing is expected when:
  - The market is liquid and active (high 24h volume / liquidity ratio)
  - The event is approaching its resolution time
  - There is a clear external information anchor (stock price, score, etc.)
  - Volume is growing (suggests participants are updating views)

Complex-market priority
------------------------
Simple binary markets (Will X happen? Yes/No) are heavily bot-dominated.
Markets that require:
  - Ranking multiple assets simultaneously
  - Combining several live data inputs
  - Computing relative performance ("which will outperform?")
  - Multi-step conditional logic
are harder for bots to price instantly, creating windows of mispricing.

This module detects such "complex markets" via question-pattern heuristics.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# ─── complexity heuristics ────────────────────────────────────────────────────

# Patterns that indicate a multi-variable, ranking, or relative market
_COMPLEX_PATTERNS = [
    # comparative / ranking
    re.compile(r"\bwhich\b.*\b(best|worst|highest|lowest|most|least|first|top)\b", re.I),
    re.compile(r"\boutperform\b", re.I),
    re.compile(r"\brank(?:ing)?\b", re.I),
    re.compile(r"\brelative\b.*\bperformance\b", re.I),
    # multiple simultaneous assets
    re.compile(r"\b(magnificent seven|mag ?7|faang|fang)\b", re.I),
    re.compile(r"\b(apple|google|microsoft|nvidia|amazon|meta|tesla)\b.*\b"
               r"(apple|google|microsoft|nvidia|amazon|meta|tesla)\b", re.I),
    # conditional / multi-step
    re.compile(r"\bif\b.*\bthen\b", re.I),
    re.compile(r"\bprovided that\b", re.I),
    re.compile(r"\bonly if\b", re.I),
    re.compile(r"\bgiven that\b", re.I),
    # performance differentials
    re.compile(r"\bperform(?:ance)?\b.*\b(better|worse|more|less)\b", re.I),
    re.compile(r"\bmore than\b.*\bpercent\b", re.I),
    re.compile(r"\bdouble(?:s)?\b", re.I),
    # multi-round / sequential events
    re.compile(r"\b(round|game|match)\s+\d\b", re.I),
    re.compile(r"\badvance(?:s)?\b.*\b(round|final|semifinal)\b", re.I),
    # multiple unknowns at once
    re.compile(r"\bboth\b.*\band\b", re.I),
    re.compile(r"\ball three\b|\ball four\b|\ball five\b", re.I),
]

_SIMPLE_PATTERNS = [
    # purely binary "Will X happen?" with a single yes/no anchor
    re.compile(r"^will\s+\S+\s+(win|lose|beat|pass|fail|close|trade)\b", re.I),
]


def complexity_score(question: str) -> float:
    """
    Score 0–1 for how "complex" a market question is.

    High complexity → harder for bots → more likely to have stale pricing.
    """
    score = 0.0
    for p in _COMPLEX_PATTERNS:
        if p.search(question):
            score += 0.15
    # Reduce for simple patterns
    for p in _SIMPLE_PATTERNS:
        if p.match(question):
            score -= 0.10
    # Word count proxy: longer questions often describe more complex scenarios
    word_count = len(question.split())
    if word_count > 20:
        score += 0.10
    if word_count > 35:
        score += 0.10
    return max(0.0, min(1.0, score))


# ─── repricing speed ─────────────────────────────────────────────────────────

def estimate_repricing_speed(m: dict) -> float:
    """
    Estimate how quickly a mispricing is likely to be corrected by the market.

    Returns a score 0–1.
      1.0 = repricing expected very soon (minutes/hours)
      0.0 = repricing may take days or may never happen

    Key factors:
    - Activity level (turnover ratio = vol24 / liquidity)
    - Time proximity to resolution
    - Whether the market has external price anchors (detected by complexity heuristic)
    - Recent price momentum (market is already moving)
    """
    score = 0.0

    # Factor 1: turnover ratio (high activity = fast repricing)
    vol24 = m.get("volume_24h") or 0.0
    liquidity = max(m.get("liquidity") or 1.0, 1.0)
    turnover = vol24 / liquidity
    if turnover >= 0.5:
        score += 0.35
    elif turnover >= 0.2:
        score += 0.22
    elif turnover >= 0.05:
        score += 0.12
    elif turnover >= 0.01:
        score += 0.05

    # Factor 2: proximity to resolution
    hours = m.get("hours_to_expiry") or float("inf")
    if hours <= 6:
        score += 0.30
    elif hours <= 24:
        score += 0.20
    elif hours <= 72:
        score += 0.10
    elif hours <= 168:
        score += 0.04

    # Factor 3: price is already moving (momentum = active repricing)
    change = abs(m.get("change_24h") or 0.0)
    if change >= 0.10:
        score += 0.20
    elif change >= 0.05:
        score += 0.10

    # Factor 4: market has external anchors (stale orders reprice fast when
    # anchor moves)
    has_anchor = m.get("_has_price_anchor", False)
    if has_anchor:
        score += 0.15

    return min(score, 1.0)


# ─── exit probability ────────────────────────────────────────────────────────

def estimate_exit_probability(m: dict, target_price: float) -> float:
    """
    Estimate the probability of being able to EXIT a long position at target_price.

    Key factors:
    - Liquidity (more liquid = easier to exit)
    - Spread (tight spread = easy to exit near fair value)
    - Distance from current price to target (smaller = more likely)
    - Time remaining (more time = more opportunities to exit)
    """
    score = 0.0
    current_price = m.get("price") or 0.5
    liquidity = m.get("liquidity") or 0.0
    spread = m.get("spread") or 0.0
    hours = m.get("hours_to_expiry") or float("inf")

    # Factor 1: Target proximity
    distance = abs(target_price - current_price)
    if distance <= 0.02:
        score += 0.40
    elif distance <= 0.05:
        score += 0.28
    elif distance <= 0.10:
        score += 0.15
    elif distance <= 0.20:
        score += 0.07

    # Factor 2: Liquidity depth
    if liquidity >= 50_000:
        score += 0.30
    elif liquidity >= 10_000:
        score += 0.20
    elif liquidity >= 2_000:
        score += 0.12
    elif liquidity >= 500:
        score += 0.06

    # Factor 3: Spread (tight = exits near mid without slippage)
    if spread <= 0.02:
        score += 0.20
    elif spread <= 0.05:
        score += 0.12
    elif spread <= 0.10:
        score += 0.05

    # Factor 4: Time (more time = more exit opportunities)
    if hours >= 72:
        score += 0.10
    elif hours >= 24:
        score += 0.06

    return min(score, 1.0)


# ─── buy-low opportunity detection ───────────────────────────────────────────

# Cheap contracts that may reprice upward
_MIN_PRICE = 0.03          # don't bother below 3% (very near zero = may stay zero)
_MAX_CHEAP_PRICE = 0.15    # "cheap" = trading below 15%
_MIN_REPRICING_GAIN = 0.015  # need at least 1.5pp upward move to be interesting
_TARGET_MULTIPLIER = 1.40  # default target = 40% above entry


def find_buy_low_opportunities(markets: list[dict]) -> list[dict]:
    """
    Find contracts that are cheap (0.03 – 0.15) and may reprice upward.

    Strategy: buy when cheap; sell after price rises; don't hold to resolution.
    Not every cheap contract is good — we need:
      1. Enough liquidity to enter and exit
      2. Some repricing catalyst (movement, news anchor, approaching expiry)
      3. Not a dead market (very low volume + near zero = probably correct)
    """
    opportunities = []

    for m in markets:
        price = m.get("price") or 0.0
        if not (_MIN_PRICE <= price <= _MAX_CHEAP_PRICE):
            continue

        liquidity = m.get("liquidity") or 0.0
        if liquidity < 500:
            continue  # Too thin to exit

        vol24 = m.get("volume_24h") or 0.0

        # Dead market check: near zero price + zero volume = likely correctly priced
        if price < 0.05 and vol24 < 50:
            continue

        # Complexity score (complex markets reprice slower → more opportunity)
        complexity = complexity_score(m.get("question", ""))
        repricing_spd = estimate_repricing_speed(m)

        # Conservative target: 40% price gain
        target_price = min(price * _TARGET_MULTIPLIER, 0.50)  # cap at 50%
        exit_prob = estimate_exit_probability(m, target_price)

        # Expected gain as multiple of entry
        gain_pct = (target_price - price) / price * 100

        # Stop-loss: 50% of entry (i.e. lose half if wrong)
        stop_loss = price * 0.50

        # Quality score for this opportunity
        quality = (
            0.30 * repricing_spd
            + 0.25 * exit_prob
            + 0.20 * complexity
            + 0.15 * min(liquidity / 10_000, 1.0)
            + 0.10 * min(vol24 / 500, 1.0)
        )

        opportunities.append(
            {
                "market_id": m.get("market_id", ""),
                "question": m.get("question", ""),
                "category": m.get("category", ""),
                "hours_to_expiry": m.get("hours_to_expiry") or float("inf"),
                "price": price,
                "target_price": round(target_price, 4),
                "stop_loss": round(stop_loss, 4),
                "expected_gain_pct": round(gain_pct, 1),
                "exit_probability": round(exit_prob, 3),
                "repricing_speed": round(repricing_spd, 3),
                "complexity_score": round(complexity, 3),
                "liquidity": liquidity,
                "volume_24h": vol24,
                "spread": m.get("spread") or 0.0,
                "quality_score": round(quality, 3),
                "strategy": "buy_low_sell_before_resolution",
                "notes": (
                    f"Entry={price:.3f}; target={target_price:.3f} (+{gain_pct:.0f}%); "
                    f"stop={stop_loss:.3f}; repricing_speed={repricing_spd:.2f}; "
                    f"exit_prob={exit_prob:.2f}"
                ),
            }
        )

    opportunities.sort(key=lambda x: -x["quality_score"])
    return opportunities


# ─── complex market scanner ───────────────────────────────────────────────────

def find_complex_markets(markets: list[dict], min_complexity: float = 0.30) -> list[dict]:
    """
    Return markets whose question complexity score exceeds min_complexity.

    Complex markets are harder for bots to price and thus more likely
    to have exploitable mispricing windows.
    """
    results = []
    for m in markets:
        cs = complexity_score(m.get("question", ""))
        if cs >= min_complexity:
            results.append({**m, "complexity_score": round(cs, 3)})
    results.sort(key=lambda x: -x["complexity_score"])
    return results


# ─── relative performance ranking ────────────────────────────────────────────

# Mag7 and other common relative-performance cohorts
_COHORT_PATTERNS: dict[str, list[str]] = {
    "Magnificent Seven": ["Apple", "Microsoft", "NVIDIA", "Alphabet", "Amazon", "Meta", "Tesla"],
    "FAANG": ["Facebook", "Apple", "Amazon", "Netflix", "Google"],
    "Crypto Top": ["Bitcoin", "Ethereum", "Solana", "BNB", "XRP"],
}


def detect_relative_performance_market(question: str) -> Optional[dict]:
    """
    Detect if a market is asking about relative performance within a cohort.

    Returns: {"cohort_name": str, "candidates": list[str], "question_type": str}
    or None.
    """
    q_lower = question.lower()
    for cohort_name, members in _COHORT_PATTERNS.items():
        hits = [m for m in members if m.lower() in q_lower]
        if len(hits) >= 2:
            # Determine type: best/worst/outperform
            if re.search(r"\b(best|highest|top|most)\b", q_lower):
                qtype = "best_performer"
            elif re.search(r"\b(worst|lowest|bottom|least)\b", q_lower):
                qtype = "worst_performer"
            else:
                qtype = "relative_comparison"
            return {
                "cohort_name": cohort_name,
                "candidates": hits,
                "question_type": qtype,
            }
    return None
