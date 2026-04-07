"""
Opportunity Scoring Engine
==========================
Computes a transparent, multi-factor opportunity score for each market.

Design principles
-----------------
* Every sub-score is 0–1 and has an explicit docstring explaining the heuristic.
* Weights are fully user-configurable; three presets are provided.
* Two scoring modes are supported: additive (classic) and multiplicative (trader).
* opportunity_type classification ensures the UI can label each market correctly.
* All thresholds are named constants so they are easy to audit and adjust.

Sub-scores
----------
Classic sub-scores (additive mode):
1.  mispricing_score    — sharp/anomalous price moves or book divergence
2.  momentum_score      — directional price change confirmed by volume
3.  reversal_score      — mean-reversion candidates (crowded + fragile)
4.  liquidity_score     — raw liquidity level
5.  tradability_score   — execution quality (spread, depth)
6.  catalyst_score      — time-sensitivity / approaching resolution
7.  crowding_score      — extreme sentiment (contrarian watchlist)
8.  inconsistency_score — set by cross-market analyser; default 0

Extended sub-scores (always computed, used in multiplicative formula):
9.  repricing_speed_score — how quickly is the market likely to correct?
10. exit_probability_score— can we get OUT at the target price?
11. competition_score     — how bot-dominated / complex is the market?
12. bias_adjusted_score   — sentiment-bias-corrected mispricing signal

Scoring modes
-------------
ADDITIVE (default):
    opportunity_score = Σ(weight_i × score_i) − risk_penalty × w_penalty
    Easy to interpret; good for broad market scanning.

MULTIPLICATIVE (trader mode):
    opportunity_score = (
        mispricing_size
        × expected_repricing_speed
        × available_liquidity_factor
        × exit_probability
        × confidence_factor
    ) × 10 − risk_penalty
    Prioritises trades where ALL factors are good simultaneously.
    Any single factor near zero kills the score — intentional.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

# ─── threshold constants ──────────────────────────────────────────────────────

# Mispricing
MISPRICING_LARGE_MOVE = 0.15     # 15% 24h change = large
MISPRICING_MEDIUM_MOVE = 0.07
MISPRICING_SMALL_MOVE = 0.03
MISPRICING_MID_DISCREPANCY = 0.05  # price vs book midpoint divergence

# Momentum
MOMENTUM_HIGH_VOL24 = 5_000      # $5k 24h volume = high
MOMENTUM_MED_VOL24 = 1_000
MOMENTUM_CONFIRMING_RATIO = 2.0  # 24h vol / avg daily vol

# Reversal / crowding
CROWDING_EXTREME = 0.85          # price above this = crowded
CROWDING_HIGH = 0.75

# Liquidity / tradability
LIQ_HIGH = 50_000
LIQ_MED = 10_000
LIQ_LOW = 1_000

SPREAD_EXCELLENT = 0.02
SPREAD_GOOD = 0.05
SPREAD_WIDE = 0.10
SPREAD_VERY_WIDE = 0.20

# Catalyst (hours)
CATALYST_IMMINENT = 6
CATALYST_NEAR = 24
CATALYST_MEDIUM = 72

# Risk penalty triggers
RISK_MIN_LIQUIDITY = 500
RISK_VERY_WIDE_SPREAD = 0.15
RISK_NEAR_EXPIRY_HOURS = 2

# ─── weight presets ───────────────────────────────────────────────────────────

PRESETS: dict[str, dict[str, float]] = {
    "Conservative": {
        "mispricing_score": 1.0,
        "momentum_score": 0.5,
        "reversal_score": 0.3,
        "liquidity_score": 2.0,
        "tradability_score": 2.0,
        "catalyst_score": 0.5,
        "crowding_score": 0.2,
        "inconsistency_score": 1.5,
        "repricing_speed_score": 0.8,
        "exit_probability_score": 1.5,
        "competition_score": 0.8,
        "risk_penalty": 3.0,
    },
    "Balanced": {
        "mispricing_score": 1.5,
        "momentum_score": 1.0,
        "reversal_score": 0.8,
        "liquidity_score": 1.2,
        "tradability_score": 1.2,
        "catalyst_score": 1.0,
        "crowding_score": 0.5,
        "inconsistency_score": 1.5,
        "repricing_speed_score": 1.2,
        "exit_probability_score": 1.2,
        "competition_score": 1.0,
        "risk_penalty": 2.0,
    },
    "Aggressive": {
        "mispricing_score": 2.0,
        "momentum_score": 2.0,
        "reversal_score": 1.5,
        "liquidity_score": 0.5,
        "tradability_score": 0.5,
        "catalyst_score": 1.5,
        "crowding_score": 1.0,
        "inconsistency_score": 2.0,
        "repricing_speed_score": 1.8,
        "exit_probability_score": 0.8,
        "competition_score": 1.5,
        "risk_penalty": 1.0,
    },
    # Trader mode: prioritises repricing speed + exit + low competition
    "Trader": {
        "mispricing_score": 2.0,
        "momentum_score": 1.5,
        "reversal_score": 0.5,
        "liquidity_score": 1.0,
        "tradability_score": 1.5,
        "catalyst_score": 1.2,
        "crowding_score": 0.3,
        "inconsistency_score": 1.8,
        "repricing_speed_score": 2.5,
        "exit_probability_score": 2.0,
        "competition_score": 2.0,
        "risk_penalty": 2.5,
    },
}

SCORE_KEYS = list(PRESETS["Balanced"].keys())


@dataclass
class ScoringWeights:
    """User-configurable weights for the opportunity scoring engine."""
    mispricing_score: float = 1.5
    momentum_score: float = 1.0
    reversal_score: float = 0.8
    liquidity_score: float = 1.2
    tradability_score: float = 1.2
    catalyst_score: float = 1.0
    crowding_score: float = 0.5
    inconsistency_score: float = 1.5
    repricing_speed_score: float = 1.2
    exit_probability_score: float = 1.2
    competition_score: float = 1.0
    risk_penalty: float = 2.0

    @classmethod
    def from_preset(cls, preset: str) -> "ScoringWeights":
        data = PRESETS.get(preset, PRESETS["Balanced"])
        return cls(**data)

    def to_dict(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in SCORE_KEYS}


# ─── individual sub-score functions ──────────────────────────────────────────

def compute_mispricing_score(m: dict) -> float:
    """
    Estimate probability of mispricing.

    Heuristics:
    - Large 24h price change suggests either genuine information or
      a temporary dislocation that may snap back.
    - Price diverging from book midpoint suggests stale price feed or
      thin book manipulation.
    - Decision zone (0.40-0.60) with rising volume signals unresolved
      two-way uncertainty — higher chance of mismatch.
    """
    score = 0.0
    change = abs(m.get("change_24h") or 0.0)
    price = m.get("price") or 0.5
    mid = m.get("mid") or price

    # Factor: magnitude of recent move
    if change >= MISPRICING_LARGE_MOVE:
        score += 0.45
    elif change >= MISPRICING_MEDIUM_MOVE:
        score += 0.28
    elif change >= MISPRICING_SMALL_MOVE:
        score += 0.12

    # Factor: price vs book midpoint divergence
    discrepancy = abs(price - mid)
    if discrepancy >= MISPRICING_MID_DISCREPANCY:
        score += min(discrepancy * 4, 0.30)

    # Factor: decision zone with non-trivial activity
    if 0.38 <= price <= 0.62 and m.get("volume_24h", 0) > 500:
        score += 0.10

    # Factor: extreme price after a large move (overshoot heuristic)
    if change >= MISPRICING_MEDIUM_MOVE and (price < 0.08 or price > 0.92):
        score += 0.15

    return min(score, 1.0)


def compute_momentum_score(m: dict) -> float:
    """
    Detect directional price momentum.

    Heuristics:
    - Strong 24h price change in either direction is momentum.
    - Volume confirmation: high 24h vol relative to total liquidity
      implies the move is supported by genuine interest.
    - We reward volume-confirmed moves; fragile moves (big change, no vol)
      get partial score with a fragility flag set separately.
    """
    score = 0.0
    change = abs(m.get("change_24h") or 0.0)
    vol24 = m.get("volume_24h") or 0.0
    liquidity = max(m.get("liquidity") or 1.0, 1.0)

    # Factor: change magnitude
    if change >= MISPRICING_LARGE_MOVE:
        score += 0.40
    elif change >= MISPRICING_MEDIUM_MOVE:
        score += 0.25
    elif change >= MISPRICING_SMALL_MOVE:
        score += 0.10

    # Factor: volume confirmation
    if vol24 >= MOMENTUM_HIGH_VOL24:
        score += 0.35
    elif vol24 >= MOMENTUM_MED_VOL24:
        score += 0.20
    elif vol24 >= 200:
        score += 0.08

    # Factor: turnover ratio (vol24 / liquidity) = activity intensity
    turnover = vol24 / liquidity
    if turnover > 0.5:
        score += 0.20
    elif turnover > 0.20:
        score += 0.10

    return min(score, 1.0)


def compute_reversal_score(m: dict) -> float:
    """
    Detect mean-reversion candidates.

    Heuristics:
    - Market at extreme (near 0 or 1) after a big recent move may reverse.
    - Volume declining at extreme level = exhaustion signal.
    - Extreme price with wide spread = thin conviction.
    """
    score = 0.0
    price = m.get("price") or 0.5
    change = m.get("change_24h") or 0.0
    vol24 = m.get("volume_24h") or 0.0
    spread = m.get("spread") or 0.0
    liquidity = m.get("liquidity") or 0.0

    # Factor: price at extreme
    extremity = max(price, 1.0 - price)  # 0.5 = neutral, 1.0 = fully one-sided
    if extremity > 0.90:
        score += 0.40
    elif extremity > 0.80:
        score += 0.25
    elif extremity > 0.70:
        score += 0.10

    # Factor: extreme + recent move in the same direction (overshoot)
    if extremity > 0.85 and abs(change) > MISPRICING_MEDIUM_MOVE:
        score += 0.25

    # Factor: low liquidity at extreme (fragility)
    if extremity > 0.80 and liquidity < LIQ_LOW:
        score += 0.20

    # Factor: wide spread at extreme (thin book, easy manipulation)
    if extremity > 0.75 and spread > SPREAD_WIDE:
        score += 0.15

    # Volume declining (no volume is a weak reversal signal)
    if extremity > 0.80 and vol24 < 100:
        score += 0.10

    return min(score, 1.0)


def compute_liquidity_score(m: dict) -> float:
    """
    Positive score for market liquidity depth.

    High liquidity → reliable execution, more trustworthy prices.
    We score this positively because liquid markets are more tradable,
    but note that illiquid markets can still have edge (at higher risk).
    """
    liquidity = m.get("liquidity") or 0.0
    if liquidity >= LIQ_HIGH:
        return 1.0
    if liquidity >= LIQ_MED:
        return 0.6 + 0.4 * (liquidity - LIQ_MED) / (LIQ_HIGH - LIQ_MED)
    if liquidity >= LIQ_LOW:
        return 0.2 + 0.4 * (liquidity - LIQ_LOW) / (LIQ_MED - LIQ_LOW)
    if liquidity > 0:
        return max(0.05, liquidity / LIQ_LOW * 0.2)
    return 0.0


def compute_tradability_score(m: dict) -> float:
    """
    Execution quality score based on spread.

    Tight spread → easy, low-cost execution.
    Wide spread → edge must be larger to overcome transaction cost.

    Note: We deliberately separate 'alpha signal' from 'tradability'.
    A market can have strong mispricing but poor tradability.
    """
    spread = m.get("spread") or 0.0
    if spread == 0.0:
        # No spread data: neutral score
        return 0.5
    if spread <= SPREAD_EXCELLENT:
        return 1.0
    if spread <= SPREAD_GOOD:
        return 0.75
    if spread <= SPREAD_WIDE:
        return 0.45
    if spread <= SPREAD_VERY_WIDE:
        return 0.20
    return 0.05


def compute_catalyst_score(m: dict) -> float:
    """
    Time-sensitivity / event-catalyst score.

    Markets approaching resolution have higher probability of a price move
    as new information emerges.  Very near-expiry markets get the highest
    catalyst score but also a risk penalty (see risk scorer).
    """
    hours = m.get("hours_to_expiry")
    if hours is None or hours == float("inf"):
        return 0.0
    if hours <= CATALYST_IMMINENT:
        return 1.0
    if hours <= CATALYST_NEAR:
        return 0.75
    if hours <= CATALYST_MEDIUM:
        return 0.45
    if hours <= 168:  # 1 week
        return 0.20
    if hours <= 720:  # 1 month
        return 0.08
    return 0.02


def compute_crowding_score(m: dict) -> float:
    """
    Crowding / extreme sentiment score.

    Markets with very one-sided pricing (near 0 or 1) may be
    overcrowded; this score surfaces them as contrarian watch candidates.
    Unlike reversal_score (which looks at momentum/fragility), crowding
    is a pure sentiment signal.
    """
    price = m.get("price") or 0.5
    extremity = max(price, 1.0 - price)
    if extremity >= CROWDING_EXTREME:
        return 1.0
    if extremity >= CROWDING_HIGH:
        return 0.60
    if extremity >= 0.65:
        return 0.30
    if extremity >= 0.55:
        return 0.10
    return 0.0


def compute_risk_penalty(m: dict) -> float:
    """
    Penalty score for factors that make an opportunity dangerous or untradable.

    This is subtracted from the final score (weighted by the risk_penalty weight).
    Components:
    - Very low liquidity: unreliable prices, hard to exit
    - Very wide spread: transaction cost destroys most edge
    - Very near expiry: resolution binary risk
    - Inactive/closed market (should be filtered but belt-and-suspenders)
    - No recent volume: stale market, no counterparty
    """
    penalty = 0.0
    liquidity = m.get("liquidity") or 0.0
    spread = m.get("spread") or 0.0
    hours = m.get("hours_to_expiry") or float("inf")
    vol24 = m.get("volume_24h") or 0.0
    active = m.get("active", True)
    closed = m.get("closed", False)

    if closed or not active:
        penalty += 0.80

    if liquidity < RISK_MIN_LIQUIDITY:
        # Severely illiquid: large penalty
        penalty += 0.50 * (1.0 - liquidity / max(RISK_MIN_LIQUIDITY, 1.0))

    if spread > RISK_VERY_WIDE_SPREAD:
        excess = (spread - RISK_VERY_WIDE_SPREAD) / 0.85
        penalty += 0.30 * min(excess, 1.0)

    if hours <= RISK_NEAR_EXPIRY_HOURS:
        penalty += 0.20  # binary resolution risk

    if vol24 == 0.0 and liquidity < LIQ_LOW:
        penalty += 0.15  # stale market

    return min(penalty, 1.0)


# ─── extended sub-score functions ────────────────────────────────────────────

def compute_repricing_speed_score(m: dict) -> float:
    """
    How quickly is this market likely to correct its mispricing?

    Fast repricing requires:
    - High turnover (vol24 / liquidity): active market = rapid price discovery
    - Proximity to resolution: market MUST reprice as deadline approaches
    - Existing momentum: market is already moving (partial correction underway)
    - External price anchor present: a live asset price forces repricing

    This is one of the most important factors for "buy low, sell before
    resolution" trades — you need repricing to happen before you exit.
    """
    score = 0.0

    vol24 = m.get("volume_24h") or 0.0
    liquidity = max(m.get("liquidity") or 1.0, 1.0)
    hours = m.get("hours_to_expiry") or float("inf")
    change = abs(m.get("change_24h") or 0.0)

    # Factor 1: turnover (high activity = fast repricing)
    turnover = vol24 / liquidity
    if turnover >= 0.5:
        score += 0.30
    elif turnover >= 0.2:
        score += 0.20
    elif turnover >= 0.05:
        score += 0.10
    elif turnover >= 0.01:
        score += 0.04

    # Factor 2: proximity to resolution
    if hours <= 6:
        score += 0.30
    elif hours <= 24:
        score += 0.20
    elif hours <= 72:
        score += 0.10
    elif hours <= 168:
        score += 0.04

    # Factor 3: already moving (partial repricing in progress)
    if change >= 0.10:
        score += 0.25
    elif change >= 0.05:
        score += 0.12
    elif change >= 0.02:
        score += 0.05

    # Factor 4: external anchor flag (set by stale_orders module)
    if m.get("_has_price_anchor"):
        score += 0.15

    return min(score, 1.0)


def compute_exit_probability_score(m: dict) -> float:
    """
    Probability of being able to EXIT a long position at a reasonable price.

    This is the 'probability_of_exit' in the multiplicative scoring formula.

    Key insight: if you can't exit, the trade is a hold-to-resolution bet,
    which requires outcome certainty.  If you CAN exit easily, you only need
    to be right about short-term repricing direction.

    Factors:
    - Tight spread → easy to sell near fair value
    - High liquidity → counterparty available
    - Active volume → continuous two-way flow
    - Moderate time remaining → not rushed into a bad exit
    """
    score = 0.0
    spread = m.get("spread") or 0.0
    liquidity = m.get("liquidity") or 0.0
    vol24 = m.get("volume_24h") or 0.0
    hours = m.get("hours_to_expiry") or float("inf")

    # Factor 1: spread quality
    if spread <= SPREAD_EXCELLENT:
        score += 0.35
    elif spread <= SPREAD_GOOD:
        score += 0.25
    elif spread <= SPREAD_WIDE:
        score += 0.12
    elif spread <= SPREAD_VERY_WIDE:
        score += 0.04
    # else: near zero — very hard to exit cleanly

    # Factor 2: liquidity depth
    if liquidity >= LIQ_HIGH:
        score += 0.35
    elif liquidity >= LIQ_MED:
        score += 0.25
    elif liquidity >= LIQ_LOW:
        score += 0.15
    elif liquidity >= 500:
        score += 0.07

    # Factor 3: active volume (implies counterparties exist)
    if vol24 >= 5000:
        score += 0.20
    elif vol24 >= 1000:
        score += 0.12
    elif vol24 >= 200:
        score += 0.06

    # Factor 4: moderate time remaining (not forced to exit badly)
    if 24 <= hours <= 720:
        score += 0.10
    elif 6 <= hours < 24:
        score += 0.05  # short but possible
    # < 6h: exit window is very narrow

    return min(score, 1.0)


def compute_competition_score(m: dict) -> float:
    """
    How likely is it that OTHER bots and traders have MISSED this opportunity?

    Higher score = less competition = better chance the mispricing persists
    long enough for us to exploit it.

    Competition is lower when:
    - The market requires computing multiple live variables simultaneously
    - The question involves relative performance or ranking
    - The market is in a niche category
    - The question is long/complex (more parsing/reasoning required)

    Competition is higher when:
    - Simple binary question with obvious information (e.g. "will the Fed
      raise rates?" right after a Fed decision)
    - Single widely-tracked asset
    - Very short question (< 8 words)
    - High volume relative to liquidity (many participants)
    """
    score = 0.0
    question = m.get("question", "")
    word_count = len(question.split())
    vol24 = m.get("volume_24h") or 0.0
    liquidity = max(m.get("liquidity") or 1.0, 1.0)
    category = (m.get("category") or "").lower()

    # Factor 1: question complexity proxy (from repricing module if available)
    complexity = m.get("complexity_score", None)
    if complexity is None:
        # Inline approximation
        import re as _re
        complex_hits = sum(1 for p in [
            r"\bwhich\b.*\b(best|worst|highest|lowest|most|least)\b",
            r"\boutperform\b", r"\brank\b", r"\brelative\b",
            r"\bif\b.*\bthen\b", r"\bboth\b.*\band\b",
        ] if _re.search(p, question, _re.I))
        complexity = min(complex_hits * 0.20, 0.80)
    score += complexity * 0.40

    # Factor 2: question length (longer = more complex = less competition)
    if word_count >= 30:
        score += 0.20
    elif word_count >= 20:
        score += 0.12
    elif word_count >= 10:
        score += 0.06
    elif word_count < 6:
        score -= 0.10  # very short = simple = high competition

    # Factor 3: low turnover relative to liquidity = fewer active traders
    turnover = vol24 / liquidity
    if turnover < 0.02:
        score += 0.20  # very quiet = less competition watching it
    elif turnover < 0.10:
        score += 0.10
    elif turnover > 0.50:
        score -= 0.10  # high turnover = many eyes on it

    # Factor 4: niche category
    niche_categories = {"science", "space", "weather", "local", "entertainment",
                        "music", "awards", "film"}
    if any(n in category for n in niche_categories):
        score += 0.15

    return max(0.0, min(1.0, score))


# ─── updated opportunity type classifier ─────────────────────────────────────

def classify_opportunity_type(scores: dict, m: dict) -> str:
    """
    Assign a human-readable opportunity type label.

    Updated to include new score dimensions:
    - stale_order: flagged externally by stale_orders module
    - buy_low_resell: cheap contract with repricing expected
    - complex_mispricing: complex market + mispricing
    """
    s = scores
    hours = m.get("hours_to_expiry") or float("inf")
    spread = m.get("spread") or 0.0

    # Externally flagged types take priority
    if m.get("_stale_order"):
        return "stale_order"
    if m.get("_arb_candidate"):
        return "arbitrage"

    # Liquidity trap: execution quality is very poor
    if s.get("tradability_score", 1) < 0.25 and spread > SPREAD_WIDE:
        return "liquidity_trap"

    # Strong inconsistency from cross-market analyser
    if s.get("inconsistency_score", 0) > 0.6:
        return "relative_value"

    # Complex market + mispricing (harder for bots to catch)
    if s.get("competition_score", 0) >= 0.5 and s.get("mispricing_score", 0) >= 0.4:
        return "complex_mispricing"

    # Cheap contract with fast repricing expected
    price = m.get("price") or 0.5
    if price <= 0.12 and s.get("repricing_speed_score", 0) >= 0.35:
        return "buy_low_resell"

    # Mispricing dominant
    if s.get("mispricing_score", 0) >= 0.5 and s.get("tradability_score", 0) >= 0.3:
        return "probable_mispricing"

    # Near expiry with meaningful uncertainty
    if s.get("catalyst_score", 0) >= 0.6 and hours <= CATALYST_NEAR:
        return "catalyst_watch"

    # Momentum dominant
    if s.get("momentum_score", 0) >= 0.5:
        return "breakout_watch"

    # Reversal setup
    if s.get("reversal_score", 0) >= 0.5:
        return "mean_reversion_watch"

    # Contrarian (crowded but otherwise liquid)
    if s.get("crowding_score", 0) >= 0.6 and s.get("liquidity_score", 0) >= 0.4:
        return "contrarian_sentiment"

    # Execution-sensitive: has signal but poor spread
    if s.get("tradability_score", 1) < 0.35 and (
        s.get("mispricing_score", 0) > 0.3 or s.get("momentum_score", 0) > 0.3
    ):
        return "execution_sensitive"

    return "monitoring"


def classify_risk_level(penalty: float, m: dict) -> str:
    """Translate risk_penalty into a 3-tier label."""
    liquidity = m.get("liquidity") or 0.0
    spread = m.get("spread") or 0.0

    if penalty >= 0.5 or spread > SPREAD_VERY_WIDE or liquidity < 200:
        return "high"
    if penalty >= 0.25 or spread > SPREAD_WIDE or liquidity < LIQ_LOW:
        return "medium"
    return "low"


def classify_confidence(scores: dict) -> str:
    """Overall confidence in the opportunity, based on score distribution."""
    top_scores = sorted(scores.values(), reverse=True)[:3]
    avg_top = sum(top_scores) / len(top_scores) if top_scores else 0
    if avg_top >= 0.65:
        return "high"
    if avg_top >= 0.40:
        return "medium"
    return "low"


# ─── explanation builder ─────────────────────────────────────────────────────

def build_explanation(scores: dict, opportunity_type: str, m: dict, penalty: float) -> str:
    """Build a concise plain-English explanation of why this market was flagged."""
    parts = []
    change = abs(m.get("change_24h") or 0.0)
    price = m.get("price") or 0.5
    hours = m.get("hours_to_expiry") or float("inf")
    spread = m.get("spread") or 0.0
    liq = m.get("liquidity") or 0.0

    if opportunity_type == "stale_order":
        parts.append(f"stale order: market price lags theoretical probability")
    if opportunity_type == "arbitrage":
        parts.append("YES+NO sum < 1 — potential guaranteed profit")
    if opportunity_type == "buy_low_resell":
        parts.append(f"cheap contract at {price:.3f} — repricing to higher price expected")
    if opportunity_type == "complex_mispricing":
        parts.append("complex multi-variable market — likely underpriced by slower bots")

    if scores.get("mispricing_score", 0) >= 0.35:
        pct = f"{change*100:.1f}%"
        parts.append(f"price moved {pct} in 24h — possible dislocation")
    if scores.get("inconsistency_score", 0) >= 0.4:
        parts.append("cross-market inconsistency detected with related markets")
    if scores.get("momentum_score", 0) >= 0.45:
        dir_word = "up" if (m.get("change_24h") or 0) > 0 else "down"
        parts.append(f"strong {dir_word}-momentum confirmed by volume")
    if scores.get("reversal_score", 0) >= 0.45:
        side = "overbought" if price > 0.5 else "oversold"
        parts.append(f"potentially {side} at {price:.0%} — reversal watch")
    if scores.get("catalyst_score", 0) >= 0.6:
        h = f"{hours:.0f}h" if hours < 100 else f"{hours/24:.0f}d"
        parts.append(f"market resolves in ~{h} — catalyst risk elevated")
    if scores.get("crowding_score", 0) >= 0.6:
        parts.append(f"extreme one-sided sentiment at {price:.0%} — contrarian candidate")
    if scores.get("repricing_speed_score", 0) >= 0.5:
        parts.append("fast repricing expected — good for short-hold trades")
    if penalty >= 0.35:
        if spread > SPREAD_WIDE:
            parts.append(f"⚠ spread is {spread*100:.1f}% — high execution cost")
        if liq < LIQ_LOW:
            parts.append(f"⚠ thin market (${liq:,.0f} liquidity) — hard to execute")

    if not parts:
        parts.append("moderate signal across several factors")
    return "; ".join(parts[:5])


# ─── main scoring entry point ─────────────────────────────────────────────────

ScoringMode = Literal["additive", "multiplicative"]


def score_market(
    m: dict,
    weights: ScoringWeights,
    mode: ScoringMode = "additive",
) -> dict:
    """
    Compute the full opportunity score for a single market.

    Two modes:
    - "additive"       (default): weighted sum of all sub-scores minus penalty
    - "multiplicative" (trader):  product of core factors; any single weak
                                  factor kills the score

    Returns the same market dict with scoring fields populated.
    """
    # Classic sub-scores
    sub_scores = {
        "mispricing_score": compute_mispricing_score(m),
        "momentum_score": compute_momentum_score(m),
        "reversal_score": compute_reversal_score(m),
        "liquidity_score": compute_liquidity_score(m),
        "tradability_score": compute_tradability_score(m),
        "catalyst_score": compute_catalyst_score(m),
        "crowding_score": compute_crowding_score(m),
        "inconsistency_score": m.get("scores", {}).get("inconsistency_score", 0.0),
        # Extended sub-scores
        "repricing_speed_score": compute_repricing_speed_score(m),
        "exit_probability_score": compute_exit_probability_score(m),
        "competition_score": compute_competition_score(m),
    }

    w = weights.to_dict()
    penalty = compute_risk_penalty(m)

    if mode == "multiplicative":
        # Trader mode:
        #   score = mispricing × repricing_speed × liquidity × exit_prob × confidence
        #   This rewards ONLY markets where ALL key factors are good simultaneously.
        #
        # mispricing_size: max of mispricing, momentum, inconsistency sub-scores
        # expected_repricing_speed: repricing_speed_score
        # available_liquidity_factor: liquidity_score
        # probability_of_exit: exit_probability_score
        # confidence_factor: derived from top sub-score average
        mispricing_size = max(
            sub_scores["mispricing_score"],
            sub_scores["momentum_score"] * 0.7,
            sub_scores["inconsistency_score"] * 0.8,
        )
        repricing_speed = sub_scores["repricing_speed_score"]
        liq_factor = sub_scores["liquidity_score"]
        exit_prob = sub_scores["exit_probability_score"]
        # Competition factor: inverse of competition = higher score when less competition
        comp_factor = 0.3 + 0.7 * sub_scores["competition_score"]

        raw_product = (
            mispricing_size
            * repricing_speed
            * liq_factor
            * exit_prob
            * comp_factor
        )

        # Subtract risk penalty (scaled)
        normalised = max(0.0, raw_product * 10 - penalty * w.get("risk_penalty", 2.0))

    else:
        # Additive mode (classic)
        positive = sum(sub_scores[k] * w.get(k, 1.0) for k in sub_scores)
        raw_score = positive - penalty * w.get("risk_penalty", 2.0)
        max_possible = sum(w.get(k, 1.0) for k in sub_scores)
        normalised = max(0.0, raw_score / max(max_possible, 1.0)) * 10

    opp_type = classify_opportunity_type(sub_scores, m)
    risk_level = classify_risk_level(penalty, m)
    confidence = classify_confidence(sub_scores)
    explanation = build_explanation(sub_scores, opp_type, m, penalty)

    return {
        **m,
        "scores": sub_scores,
        "opportunity_score": round(normalised, 2),
        "opportunity_type": opp_type,
        "risk_level": risk_level,
        "confidence": confidence,
        "explanation": explanation,
        "_risk_penalty": round(penalty, 3),
        "_scoring_mode": mode,
    }


def score_all(
    markets: list[dict],
    weights: ScoringWeights,
    mode: ScoringMode = "additive",
) -> list[dict]:
    """Score all markets and return sorted by opportunity_score descending."""
    scored = [score_market(m, weights, mode=mode) for m in markets]
    scored.sort(key=lambda x: x["opportunity_score"], reverse=True)
    return scored
