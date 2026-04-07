"""
Stale Order Detection
=====================
Compares the current Polymarket contract price to a theoretical probability
derived from the real-world underlying asset price.

When the market price significantly lags the theoretical probability, the
order may be stale — left by a participant who hasn't updated their quote.
These are among the most reliable mispricing opportunities because:
  1. The information asymmetry is resolvable in real time.
  2. Repricing is mechanically forced as other participants update.
  3. The edge comes from speed and data access, not subjective opinion.

Real-world data sources (all free, no auth)
--------------------------------------------
  Stocks / ETFs  : Yahoo Finance unofficial API
      https://query1.finance.yahoo.com/v7/finance/quote?symbols={TICKER}

  Crypto         : CoinGecko public API
      https://api.coingecko.com/api/v3/simple/price?ids={id}&vs_currencies=usd

Theoretical probability model
-------------------------------
For "Will X close above / below THRESHOLD?" binary markets, we use a
simple logistic model based on:
  - distance of current price from threshold (in % terms)
  - time remaining (hours)
  - a volatility proxy (fixed per asset class)

The model is deliberately simple and conservative; it is used only to flag
*large* discrepancies, not to fine-tune probabilities.

Score signal:
    signal = theoretical_prob - market_price
    Positive signal → market is underpriced relative to fundamentals → BUY signal
    Negative signal → market is overpriced relative to fundamentals → SELL/NO signal
"""

from __future__ import annotations

import logging
import re
import time
from typing import Optional

logger = logging.getLogger(__name__)

# ─── import with graceful degradation ────────────────────────────────────────
try:
    from modules.api_client import _safe_get
except ImportError:
    def _safe_get(url, params=None, default=None):  # type: ignore
        try:
            import requests
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception:
            return default

# ─── constants ────────────────────────────────────────────────────────────────

YAHOO_QUOTE_URL = "https://query1.finance.yahoo.com/v7/finance/quote"
COINGECKO_PRICE_URL = "https://api.coingecko.com/api/v3/simple/price"

# Asset-class annual volatility priors (used for theoretical prob estimation)
ASSET_VOL_PRIORS = {
    "stock": 0.30,    # 30% annualised vol ≈ typical S&P name
    "crypto": 0.90,   # 90% annualised vol ≈ BTC/ETH
    "index": 0.18,
    "commodity": 0.35,
    "unknown": 0.40,
}

# Minimum signal threshold to flag a stale order
SIGNAL_THRESHOLD_FLAG = 0.15       # 15% discrepancy = flag
SIGNAL_THRESHOLD_STRONG = 0.25    # 25% = strong signal

# Coingecko coin ID map for common tickers
COINGECKO_IDS = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "DOGE": "dogecoin",
    "ADA": "cardano",
    "XRP": "ripple",
    "BNB": "binancecoin",
    "AVAX": "avalanche-2",
    "LINK": "chainlink",
    "DOT": "polkadot",
    "MATIC": "matic-network",
    "LTC": "litecoin",
    "ATOM": "cosmos",
    "UNI": "uniswap",
    "NEAR": "near",
}

# Regex patterns for extracting asset info from market questions
_PRICE_PATTERNS = [
    # "Will BTC close above $100,000?"
    r"will\s+(\$?[A-Z]{1,6})\s+(?:close|trade|reach|hit|exceed|go above|be above|be over)\s+\$?([\d,\.]+)",
    # "Will Bitcoin be above 100k?"
    r"will\s+(bitcoin|ethereum|solana|dogecoin|ripple)\s+(?:be|reach|hit|exceed|go above)\s+\$?([\d,\.k]+)",
    # "Will stock X close above $200?"
    r"will\s+(?:the\s+)?([A-Z]{1,5})\s+stock\s+(?:close|be|trade)\s+(?:above|over|below|under)\s+\$?([\d,\.]+)",
    # "price above $X" anywhere
    r"([A-Z]{1,6})\s+price\s+(?:above|below|over|under)\s+\$?([\d,\.k]+)",
]

_DIRECTION_PATTERN = re.compile(
    r"\b(above|over|exceed|higher than|more than|reach|hit)\b", re.IGNORECASE
)
_BELOW_PATTERN = re.compile(
    r"\b(below|under|less than|lower than|drop(?:s)? (?:to|below))\b", re.IGNORECASE
)


# ─── asset price fetching ────────────────────────────────────────────────────

def fetch_stock_price(ticker: str) -> Optional[float]:
    """
    Fetch current stock/ETF price from Yahoo Finance.
    Returns None if unavailable.
    """
    url = YAHOO_QUOTE_URL
    params = {"symbols": ticker, "fields": "regularMarketPrice,currency"}
    raw = _safe_get(url, params=params, default={})
    try:
        result = raw["quoteResponse"]["result"]
        if result:
            return float(result[0].get("regularMarketPrice", 0) or 0)
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    return None


def fetch_crypto_price(ticker: str) -> Optional[float]:
    """
    Fetch crypto price from CoinGecko public API.
    Returns None if unavailable.
    """
    coin_id = COINGECKO_IDS.get(ticker.upper())
    if not coin_id:
        return None
    params = {"ids": coin_id, "vs_currencies": "usd"}
    raw = _safe_get(COINGECKO_PRICE_URL, params=params, default={})
    try:
        return float(raw[coin_id]["usd"])
    except (KeyError, TypeError, ValueError):
        return None


def fetch_asset_price(ticker: str) -> tuple[Optional[float], str]:
    """
    Try crypto first, then stock.
    Returns (price, asset_class) or (None, "unknown").
    """
    upper = ticker.upper().replace("$", "")
    if upper in COINGECKO_IDS:
        price = fetch_crypto_price(upper)
        if price:
            return price, "crypto"
    # Try Yahoo Finance
    price = fetch_stock_price(upper)
    if price:
        return price, "stock"
    return None, "unknown"


# ─── question parser ─────────────────────────────────────────────────────────

def _parse_k_suffix(value_str: str) -> float:
    """Convert '100k' or '100,000' or '1.5m' to float."""
    s = value_str.lower().replace(",", "")
    if s.endswith("m"):
        return float(s[:-1]) * 1_000_000
    if s.endswith("k"):
        return float(s[:-1]) * 1_000
    return float(s)


def parse_market_question(question: str) -> Optional[dict]:
    """
    Attempt to extract (ticker, threshold, direction) from a market question.

    Returns:
        {
            "ticker": str,
            "threshold": float,
            "direction": "above" | "below",
            "asset_class": str (heuristic)
        }
    or None if parsing fails.
    """
    q = question.strip()

    # Crypto name → ticker mapping
    crypto_names = {
        "bitcoin": "BTC", "ethereum": "ETH", "solana": "SOL",
        "dogecoin": "DOGE", "ripple": "XRP", "cardano": "ADA",
    }
    for name, sym in crypto_names.items():
        if name in q.lower():
            q = re.sub(name, sym, q, flags=re.IGNORECASE)

    for pattern in _PRICE_PATTERNS:
        m = re.search(pattern, q, re.IGNORECASE)
        if m:
            ticker_raw = m.group(1).replace("$", "").upper().strip()
            threshold_str = m.group(2)
            try:
                threshold = _parse_k_suffix(threshold_str)
            except ValueError:
                continue
            if threshold <= 0:
                continue
            # Direction
            direction = "above"
            q_lower = q.lower()
            if _BELOW_PATTERN.search(q_lower):
                direction = "below"
            # Asset class heuristic
            if ticker_raw in COINGECKO_IDS:
                asset_class = "crypto"
            elif len(ticker_raw) <= 4:
                asset_class = "stock"
            else:
                asset_class = "unknown"
            return {
                "ticker": ticker_raw,
                "threshold": threshold,
                "direction": direction,
                "asset_class": asset_class,
            }
    return None


# ─── theoretical probability ─────────────────────────────────────────────────

def theoretical_probability(
    current_price: float,
    threshold: float,
    direction: str,
    hours_remaining: float,
    asset_class: str = "unknown",
) -> float:
    """
    Estimate the probability that an asset crosses a threshold by market close.

    Uses a simple Gaussian approximation (lognormal returns):
        P(S_T > K) ≈ Φ(d)
        where d = [ln(S/K)] / (σ * sqrt(T))
        σ = annual vol prior for the asset class
        T = time remaining in years

    This is a rough heuristic — not Black-Scholes (no risk-free rate, no smile).
    Used only to detect large discrepancies, not for fine pricing.

    For very short time horizons (< 1h), the model becomes highly sensitive
    and we cap extreme probabilities at 0.97/0.03 to remain conservative.
    """
    import math

    if hours_remaining <= 0:
        return 1.0 if (
            (direction == "above" and current_price >= threshold) or
            (direction == "below" and current_price <= threshold)
        ) else 0.0

    vol_annual = ASSET_VOL_PRIORS.get(asset_class, ASSET_VOL_PRIORS["unknown"])
    T = max(hours_remaining / 8760.0, 1 / 8760.0)  # years, min 1h
    sigma_T = vol_annual * math.sqrt(T)

    if sigma_T == 0:
        return 1.0 if (
            (direction == "above" and current_price >= threshold) or
            (direction == "below" and current_price <= threshold)
        ) else 0.0

    try:
        ln_ratio = math.log(current_price / threshold)
    except (ValueError, ZeroDivisionError):
        return 0.5

    # d = distance to threshold in vol units
    d = ln_ratio / sigma_T

    if direction == "below":
        d = -d

    # Φ(d) via erf approximation
    prob = 0.5 * (1.0 + math.erf(d / math.sqrt(2)))

    # Conservative caps
    return max(0.03, min(0.97, prob))


# ─── main scanner ────────────────────────────────────────────────────────────

def scan_stale_orders(markets: list[dict]) -> list[dict]:
    """
    Scan markets for stale-order mispricing.

    For each market where a ticker + threshold can be parsed from the question:
      1. Fetch current asset price.
      2. Compute theoretical probability.
      3. Compare to market price.
      4. Flag if |signal| > SIGNAL_THRESHOLD_FLAG.

    This function makes external HTTP calls; results should be cached.
    Returns list of finding dicts sorted by |signal| descending.
    """
    findings = []

    for m in markets:
        question = m.get("question", "")
        parsed = parse_market_question(question)
        if not parsed:
            continue

        ticker = parsed["ticker"]
        threshold = parsed["threshold"]
        direction = parsed["direction"]
        asset_class = parsed["asset_class"]

        # Fetch live asset price
        live_price, detected_class = fetch_asset_price(ticker)
        if live_price is None:
            continue
        if detected_class != "unknown":
            asset_class = detected_class

        hours = m.get("hours_to_expiry") or float("inf")
        if hours == float("inf") or hours > 720:
            continue  # Only flag markets resolving within 30 days

        # Theoretical probability
        theo_prob = theoretical_probability(
            current_price=live_price,
            threshold=threshold,
            direction=direction,
            hours_remaining=hours,
            asset_class=asset_class,
        )

        market_price = m.get("price") or 0.5
        signal = theo_prob - market_price  # positive = market is cheap (BUY YES)

        if abs(signal) < SIGNAL_THRESHOLD_FLAG:
            continue

        strength = "strong" if abs(signal) >= SIGNAL_THRESHOLD_STRONG else "moderate"
        trade_side = "YES" if signal > 0 else "NO"
        action = f"BUY {trade_side}"

        findings.append(
            {
                "market_id": m.get("market_id", ""),
                "question": question,
                "category": m.get("category", ""),
                "hours_to_expiry": hours,
                "liquidity": m.get("liquidity") or 0.0,
                "spread": m.get("spread") or 0.0,
                # parsed info
                "ticker": ticker,
                "threshold": threshold,
                "direction": direction,
                "asset_class": asset_class,
                # prices
                "live_asset_price": live_price,
                "market_price": market_price,
                "theoretical_prob": round(theo_prob, 4),
                # signal
                "signal": round(signal, 4),
                "signal_abs": round(abs(signal), 4),
                "signal_strength": strength,
                "trade_side": trade_side,
                "action": action,
                # context
                "explanation": (
                    f"{ticker} is at {live_price:,.2f}; threshold={threshold:,.2f}; "
                    f"direction={direction}; "
                    f"theo={theo_prob:.3f} vs market={market_price:.3f}; "
                    f"signal={signal:+.3f} → {action}"
                ),
            }
        )

    findings.sort(key=lambda x: -x["signal_abs"])
    return findings


# ─── batch with caching hint ─────────────────────────────────────────────────

def get_stale_order_opportunities(
    markets: list[dict],
    max_calls: int = 30,
) -> list[dict]:
    """
    Rate-limited wrapper around scan_stale_orders.

    Limits external API calls to avoid rate limiting.
    Prioritises markets with smallest hours_to_expiry (most time-sensitive).
    """
    # Sort by urgency: shortest expiry first, but not already expired
    candidates = [
        m for m in markets
        if 0 < (m.get("hours_to_expiry") or float("inf")) <= 720
        and parse_market_question(m.get("question", "")) is not None
    ]
    candidates.sort(key=lambda x: x.get("hours_to_expiry") or float("inf"))
    candidates = candidates[:max_calls]
    return scan_stale_orders(candidates)
