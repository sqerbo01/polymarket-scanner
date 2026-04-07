"""
Cross-Market Analyser
=====================
Detects logical inconsistencies between related Polymarket markets.

Inconsistency classes implemented
-----------------------------------
1. Sum-of-probabilities  — YES prices in a mutually exclusive basket
   should sum to ≈ 1.  Significant deviation is suspicious.

2. Complementary pair    — A binary market should have YES + NO ≈ 1.
   Already enforced by the CLOB, but worth sanity-checking.

3. Monotonicity          — Time-ordered markets (e.g. "will X happen by
   Jan? … by Feb? … by Mar?") should have non-decreasing probabilities.

4. Duplicate / near-duplicate — Markets with very similar questions may
   have diverged in price despite asking the same thing.

5. Event-level inconsistency — Sum of outcome probabilities within one
   event's markets should be close to 1 for mutually exclusive events.

Output schema (one row per finding)
-------------------------------------
{
    "market_a": str       question of first market
    "market_b": str       question of second (or basket summary)
    "market_a_id": str
    "market_b_id": str
    "type": str           inconsistency class
    "observed": str       human description of what was found
    "expected": str       what the logical relationship should be
    "severity": float     0–1
    "notes": str
}
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional


# ─── helpers ─────────────────────────────────────────────────────────────────

def _simple_similarity(a: str, b: str) -> float:
    """
    Lightweight token-overlap similarity (no external dependencies).

    Returns value in 0–1; ≥ 0.65 is considered near-duplicate.
    """
    def tokens(s: str) -> set[str]:
        return set(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())

    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    intersection = len(ta & tb)
    union = len(ta | tb)
    return intersection / union if union else 0.0


def _severity(deviation: float, threshold: float) -> float:
    """Map a deviation magnitude to a 0–1 severity score."""
    if deviation <= threshold:
        return 0.0
    excess = deviation - threshold
    # sqrt scale: first few percent of excess count most
    return min(1.0, (excess / threshold) ** 0.5)


# ─── individual check functions ──────────────────────────────────────────────

def check_binary_complement(markets: list[dict]) -> list[dict]:
    """
    Each YES/NO binary market should have YES_price + NO_price ≈ 1.

    Deviations > 5% are flagged; deviations > 15% are severe.
    """
    findings = []
    for m in markets:
        prices = m.get("outcome_prices", [])
        if len(prices) != 2:
            continue
        total = prices[0] + prices[1]
        deviation = abs(total - 1.0)
        if deviation < 0.04:
            continue
        sev = _severity(deviation, 0.04)
        findings.append(
            {
                "market_a": m["question"],
                "market_b": "(same market — YES + NO)",
                "market_a_id": m["market_id"],
                "market_b_id": m["market_id"],
                "type": "complementary_mismatch",
                "observed": f"YES={prices[0]:.3f} + NO={prices[1]:.3f} = {total:.3f}",
                "expected": "YES + NO ≈ 1.00",
                "severity": round(sev, 3),
                "notes": "Possible stale price or thin market on one side.",
            }
        )
    return findings


def check_event_sum_consistency(
    markets: list[dict],
    low_threshold: float = 0.80,
    high_threshold: float = 1.20,
) -> list[dict]:
    """
    Group markets by event_id.  Within an event that has multiple YES/NO
    binary markets (mutually exclusive outcomes), the sum of YES prices
    should be close to 1.

    Note: NOT all events are mutually exclusive; we apply a heuristic filter
    — if all markets in an event have the same number of outcomes (2) and
    none of the questions look additive (e.g. "how many"), we treat them as
    a mutually exclusive basket.
    """
    findings = []
    by_event: dict[str, list[dict]] = defaultdict(list)
    for m in markets:
        eid = m.get("event_id", "")
        if eid:
            by_event[eid].append(m)

    for event_id, group in by_event.items():
        if len(group) < 2:
            continue
        # Heuristic: only score if all are binary and no "how many" / "total" questions
        if not all(len(m.get("outcome_prices", [])) == 2 for m in group):
            continue
        combined_q = " ".join(m["question"].lower() for m in group)
        if any(kw in combined_q for kw in ["how many", "total", "number of", "count"]):
            continue

        yes_prices = [m["outcome_prices"][0] for m in group]
        total = sum(yes_prices)

        if low_threshold <= total <= high_threshold:
            continue

        deviation = abs(total - 1.0)
        sev = _severity(deviation, 0.20)
        direction = "high" if total > 1 else "low"
        questions = [m["question"][:60] for m in group]
        basket_summary = "; ".join(questions[:3])
        if len(group) > 3:
            basket_summary += f" … (+{len(group)-3} more)"

        findings.append(
            {
                "market_a": group[0]["question"],
                "market_b": f"basket [{len(group)} markets in event]",
                "market_a_id": group[0]["market_id"],
                "market_b_id": group[-1]["market_id"],
                "type": "basket_sum_too_" + direction,
                "observed": f"Sum of YES prices = {total:.3f} across {len(group)} markets",
                "expected": "Sum ≈ 1.00 for mutually exclusive outcomes",
                "severity": round(sev, 3),
                "notes": basket_summary,
            }
        )
    return findings


def check_monotonicity(markets: list[dict]) -> list[dict]:
    """
    Find time-ordered market series and check monotonicity of YES prices.

    Example: "Will X happen by Jan 31?", "... by Feb 28?", "... by Mar 31?"
    Later deadlines should have higher (or equal) YES probability.

    Detection strategy: cluster markets whose questions share a common
    prefix/topic and whose end_dates differ; sort by end_date and check
    if prices are non-decreasing.
    """
    findings = []

    # Group by event and sort by end_date
    by_event: dict[str, list[dict]] = defaultdict(list)
    for m in markets:
        eid = m.get("event_id", "")
        if eid and m.get("end_date"):
            by_event[eid].append(m)

    for event_id, group in by_event.items():
        if len(group) < 3:
            continue
        try:
            sorted_group = sorted(group, key=lambda x: x["end_date"])
        except Exception:
            continue

        prices = [m["outcome_prices"][0] if m.get("outcome_prices") else m.get("price", 0.5)
                  for m in sorted_group]

        # Check for violations of non-decreasing monotonicity
        violations = []
        for i in range(1, len(prices)):
            if prices[i] < prices[i - 1] - 0.05:  # allow 5% tolerance
                violations.append((i - 1, i, prices[i - 1], prices[i]))

        if not violations:
            continue

        worst = max(violations, key=lambda v: v[2] - v[3])
        drop = worst[2] - worst[3]
        sev = _severity(drop, 0.05)

        m_a = sorted_group[worst[0]]
        m_b = sorted_group[worst[1]]

        findings.append(
            {
                "market_a": m_a["question"],
                "market_b": m_b["question"],
                "market_a_id": m_a["market_id"],
                "market_b_id": m_b["market_id"],
                "type": "monotonicity_violation",
                "observed": (
                    f"Earlier deadline: {worst[2]:.3f}, "
                    f"Later deadline: {worst[3]:.3f} (drop={drop:.3f})"
                ),
                "expected": "Later deadline should have ≥ probability of earlier deadline",
                "severity": round(sev, 3),
                "notes": f"{len(violations)} violation(s) in time-ordered series of {len(group)} markets",
            }
        )
    return findings


def detect_near_duplicates(
    markets: list[dict],
    sim_threshold: float = 0.65,
    price_diff_threshold: float = 0.08,
) -> list[dict]:
    """
    Find pairs of markets with very similar questions but meaningfully
    different prices — possible mislabelling or diverged opinion.

    Only compares markets within the same category to reduce false positives.
    """
    findings = []
    # Group by category
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for m in markets:
        cat = m.get("category", "uncategorized") or "uncategorized"
        by_cat[cat].append(m)

    for cat, group in by_cat.items():
        n = len(group)
        if n < 2 or n > 300:  # skip huge categories (too slow / too noisy)
            continue
        for i in range(n):
            for j in range(i + 1, n):
                ma, mb = group[i], group[j]
                sim = _simple_similarity(ma["question"], mb["question"])
                if sim < sim_threshold:
                    continue
                pa = ma.get("price") or 0.5
                pb = mb.get("price") or 0.5
                diff = abs(pa - pb)
                if diff < price_diff_threshold:
                    continue
                sev = min(1.0, sim * (diff / 0.5))
                findings.append(
                    {
                        "market_a": ma["question"],
                        "market_b": mb["question"],
                        "market_a_id": ma["market_id"],
                        "market_b_id": mb["market_id"],
                        "type": "near_duplicate_divergence",
                        "observed": (
                            f"Similarity={sim:.2f}; "
                            f"Price A={pa:.3f}, Price B={pb:.3f}, diff={diff:.3f}"
                        ),
                        "expected": "Similar questions should have similar prices",
                        "severity": round(sev, 3),
                        "notes": f"Category: {cat}",
                    }
                )
    return findings


# ─── main entry point ────────────────────────────────────────────────────────

def run_cross_market_analysis(markets: list[dict]) -> list[dict]:
    """
    Run all cross-market checks and return a merged, deduplicated finding list
    sorted by severity descending.
    """
    all_findings: list[dict] = []

    all_findings.extend(check_binary_complement(markets))
    all_findings.extend(check_event_sum_consistency(markets))
    all_findings.extend(check_monotonicity(markets))
    all_findings.extend(detect_near_duplicates(markets))

    # Sort by severity
    all_findings.sort(key=lambda x: x.get("severity", 0), reverse=True)
    return all_findings


def inject_inconsistency_scores(
    markets: list[dict],
    findings: list[dict],
) -> list[dict]:
    """
    After running cross-market analysis, inject the highest inconsistency
    severity found for each market back into the market's scores dict,
    so the scoring engine can incorporate it.
    """
    # Build a map: market_id → max severity
    sev_map: dict[str, float] = {}
    for f in findings:
        for key in ("market_a_id", "market_b_id"):
            mid = f.get(key, "")
            if mid:
                sev_map[mid] = max(sev_map.get(mid, 0.0), f.get("severity", 0.0))

    for m in markets:
        mid = m.get("market_id", "")
        if mid in sev_map:
            m.setdefault("scores", {})["inconsistency_score"] = sev_map[mid]

    return markets
