"""
Sentiment Bias Model
====================
Polymarket systematically overprices exciting narratives.

This module estimates an "optimism bias" for each market and computes an
adjusted probability.  The bias is stronger for:
  - Extreme upside scenarios (very high price targets)
  - Crypto / AI / technology categories
  - Highly publicised or hype-driven events
  - Markets with meme-like framing ("moon", "record", "all-time high")

Model
-----
    adjusted_probability = raw_probability − optimism_bias

Where optimism_bias ∈ [0, 0.35] is a sum of component biases:

    bias_category   : base bias from category (crypto > ai > tech > other)
    bias_hype_words : extra bias for hype keywords in question text
    bias_extreme    : extra bias when the threshold is far from current price
    bias_direction  : extra bias only for "long" / "upside" framing

The model is one-directional: it adjusts DOWN the probability of
exciting upside events only.  It does not inflate doom/downside scenarios
because those tend to be underpriced by the same crowd dynamic.

Use
---
The bias-adjusted score is used to:
  1. Prefer NO trades on overpriced narratives.
  2. De-rate mispricing scores on the long side for high-bias markets.
  3. Surface contrarian short candidates.

Calibration note
----------------
These are heuristic numbers derived from qualitative observation of
Polymarket behavior.  They are not statistically calibrated against a
resolution dataset.  Treat as directional guidance only.
"""

from __future__ import annotations

import re
from typing import Optional

# ─── category bias table ──────────────────────────────────────────────────────
# Keys match lowercased Polymarket category labels (partial match)
CATEGORY_BIAS: dict[str, float] = {
    "crypto":      0.12,
    "bitcoin":     0.12,
    "ethereum":    0.10,
    "defi":        0.10,
    "ai":          0.09,
    "artificial intelligence": 0.09,
    "tech":        0.07,
    "technology":  0.07,
    "sports":      0.04,   # lower bias — sports outcomes are hard-anchored
    "politics":    0.03,   # polls provide partial anchor
    "economy":     0.03,
    "science":     0.05,
    "space":       0.08,   # SpaceX hype, etc.
    "pop culture": 0.06,
    "meme":        0.14,
}

# ─── hype keyword bias ────────────────────────────────────────────────────────
HYPE_KEYWORDS: list[tuple[str, float]] = [
    # phrase, extra bias added
    (r"\ball[- ]time high\b",           0.08),
    (r"\bath\b",                         0.08),
    (r"\bmoon\b",                        0.07),
    (r"\b100[xX]\b",                     0.07),
    (r"\b10[xX]\b",                      0.05),
    (r"\brecord(?:[-\s]breaking)?\b",    0.05),
    (r"\bhistoric\b",                     0.04),
    (r"\bmilestone\b",                   0.04),
    (r"\bbreakthrough\b",                0.04),
    (r"\bhype\b",                        0.05),
    (r"\bviral\b",                       0.03),
    (r"\brunaway\b",                     0.04),
    (r"\bunprecedented\b",               0.04),
    (r"\bsupercycle\b",                  0.06),
    (r"\bbull run\b",                    0.05),
    (r"\bhyped?\b",                      0.04),
    (r"\bboom\b",                        0.04),
    (r"\blandslide\b",                   0.03),
    (r"\bcorrect(?:ly)?\b",              0.00),   # neutral
]

# ─── directional bias (only for "will X exceed / reach / surpass") ────────────
UPSIDE_KEYWORDS = re.compile(
    r"\b(above|exceed|surpass|reach|hit|over|higher|more than|"
    r"break(?:s)? out|all[- ]time|record)\b",
    re.IGNORECASE,
)

# Downside framing gets no bias adjustment (or very small one)
DOWNSIDE_KEYWORDS = re.compile(
    r"\b(below|under|less than|drop|fall|crash|decline|lower)\b",
    re.IGNORECASE,
)

# ─── extreme-threshold multiplier ────────────────────────────────────────────
# When the "target" is very far from current value, the market often
# still prices it at 20-30% when fundamentals suggest 5-10%.
# We detect this by looking for very large numbers in "Will X reach $Y?" markets.
# This is approximate — we compare price to a crude threshold check.
def _extreme_threshold_bias(question: str, market_price: float) -> float:
    """
    Add extra bias if the market is priced much higher than a naive base rate
    for reaching a very distant target.

    Heuristic: if price ≥ 0.25 but the question contains a "$100k", "$1M",
    "1 trillion", etc., it is likely overpriced.
    """
    big_targets = re.search(
        r"\$([\d,]+[kKmMbB]?)\s", question
    )
    if not big_targets:
        return 0.0

    raw = big_targets.group(1).lower().replace(",", "")
    try:
        if raw.endswith("b"):
            val = float(raw[:-1]) * 1e9
        elif raw.endswith("m"):
            val = float(raw[:-1]) * 1e6
        elif raw.endswith("k"):
            val = float(raw[:-1]) * 1e3
        else:
            val = float(raw)
    except ValueError:
        return 0.0

    # Very large targets (> $1M) that are still priced ≥ 20% = likely overpriced
    if val >= 1_000_000 and market_price >= 0.20:
        return 0.06
    if val >= 100_000 and market_price >= 0.30:
        return 0.04
    return 0.0


# ─── main bias computation ────────────────────────────────────────────────────

def compute_sentiment_bias(market: dict) -> dict:
    """
    Compute the full sentiment bias assessment for a single market.

    Returns:
    {
        "raw_probability"     : float   — market's current YES price
        "optimism_bias"       : float   — total bias (0–0.35)
        "adjusted_probability": float   — raw − bias
        "bias_components"     : dict    — breakdown of each component
        "bias_direction"      : str     — "upside" | "downside" | "neutral"
        "is_hype_market"      : bool
        "contrarian_signal"   : bool    — True if bias > 0.15 and price > 0.35
        "explanation"         : str
    }
    """
    question = (market.get("question") or "").lower()
    category = (market.get("category") or "").lower()
    tags = [t.lower() for t in (market.get("tags") or [])]
    raw_prob = market.get("price") or 0.5

    components: dict[str, float] = {}

    # ── category bias ──
    cat_bias = 0.0
    for cat_key, bias in CATEGORY_BIAS.items():
        if cat_key in category or any(cat_key in t for t in tags):
            cat_bias = max(cat_bias, bias)
    components["category"] = cat_bias

    # ── hype keywords ──
    hype_bias = 0.0
    for pattern, extra in HYPE_KEYWORDS:
        if extra > 0 and re.search(pattern, question, re.IGNORECASE):
            hype_bias += extra
    hype_bias = min(hype_bias, 0.15)  # cap hype contribution
    components["hype_words"] = hype_bias

    # ── directional framing ──
    is_upside = bool(UPSIDE_KEYWORDS.search(question))
    is_downside = bool(DOWNSIDE_KEYWORDS.search(question))
    if is_upside and not is_downside:
        direction = "upside"
        direction_bias = 0.03  # small extra for pure "go-up" framing
    elif is_downside and not is_upside:
        direction = "downside"
        direction_bias = 0.0  # no bias on downside
    else:
        direction = "neutral"
        direction_bias = 0.01
    components["direction"] = direction_bias

    # ── extreme threshold ──
    extreme_bias = _extreme_threshold_bias(market.get("question", ""), raw_prob)
    components["extreme_threshold"] = extreme_bias

    # ── total bias (only applies when upside-framed) ──
    if direction == "downside":
        # Downside markets are not systematically overpriced; minimal adjustment
        total_bias = 0.0
    else:
        total_bias = min(
            cat_bias + hype_bias + direction_bias + extreme_bias,
            0.35,  # hard cap
        )

    adjusted = max(0.01, min(0.99, raw_prob - total_bias))

    is_hype = total_bias >= 0.10
    contrarian = total_bias >= 0.12 and raw_prob >= 0.35

    explanation_parts = []
    if cat_bias >= 0.05:
        explanation_parts.append(f"category bias {cat_bias:.2f}")
    if hype_bias >= 0.03:
        explanation_parts.append(f"hype language {hype_bias:.2f}")
    if extreme_bias > 0:
        explanation_parts.append(f"extreme-target bias {extreme_bias:.2f}")
    if not explanation_parts:
        explanation_parts.append("minimal bias detected")

    explanation = (
        f"Optimism bias {total_bias:.3f}: {', '.join(explanation_parts)}. "
        f"Adjusted probability: {raw_prob:.3f} → {adjusted:.3f}."
    )

    return {
        "raw_probability": raw_prob,
        "optimism_bias": round(total_bias, 4),
        "adjusted_probability": round(adjusted, 4),
        "bias_components": components,
        "bias_direction": direction,
        "is_hype_market": is_hype,
        "contrarian_signal": contrarian,
        "explanation": explanation,
    }


def apply_bias_to_markets(markets: list[dict]) -> list[dict]:
    """
    Annotate each market with its sentiment bias assessment.
    Adds a "sentiment_bias" key to each market dict.
    """
    for m in markets:
        m["sentiment_bias"] = compute_sentiment_bias(m)
    return markets


def get_contrarian_markets(markets: list[dict], top_n: int = 30) -> list[dict]:
    """
    Return top contrarian NO candidates — markets that are probably
    overpriced due to narrative/sentiment bias.

    Sorted by (adjusted_probability - raw_probability) desc (largest downward
    correction first) after filtering for actionable liquidity.
    """
    candidates = []
    for m in markets:
        bias_data = m.get("sentiment_bias") or compute_sentiment_bias(m)
        if not bias_data.get("contrarian_signal"):
            continue
        if (m.get("liquidity") or 0) < 500:
            continue
        candidates.append({**m, "sentiment_bias": bias_data})

    candidates.sort(
        key=lambda x: -x["sentiment_bias"]["optimism_bias"]
    )
    return candidates[:top_n]
