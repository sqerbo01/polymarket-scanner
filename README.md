# Polymarket Opportunity Scanner

A market-intelligence workstation for Polymarket — scans for mispriced contracts,
arbitrage, stale orders, momentum plays, and near-expiry setups.

No API keys. No wallet. No sign-up. Public data only.

---

## Quickstart (Docker — recommended)

```bash
git clone https://github.com/YOUR_USERNAME/polymarket-scanner.git
cd polymarket-scanner
docker compose up
```

Open **http://localhost:8501** in your browser. That's it.

> **Requirements**: [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
> First build takes ~2 minutes (downloading Python + dependencies). Subsequent starts are instant.

---

## Quickstart (Python — no Docker)

```bash
git clone https://github.com/YOUR_USERNAME/polymarket-scanner.git
cd polymarket-scanner
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## What it does

The scanner continuously fetches live market data from Polymarket's public API
and surfaces opportunities across nine strategies:

| Tab | What you find there |
|---|---|
| 📋 Market Scanner | All active markets ranked by opportunity score |
| 🔍 Opportunity Detail | Full analysis for a selected market |
| 🔗 Cross-Market | Logical inconsistencies between related markets |
| 📈 Momentum & Vol | Biggest movers, reversal candidates, fragile signals |
| 💧 Liquidity | Spread / execution-risk dashboard |
| ★ Watchlist | Your tracked markets with price alerts |
| ⚡ Arbitrage | YES + NO < 1 guaranteed-profit setups |
| 🕐 Stale Orders | Markets whose price lags the real-world asset price |
| 🔄 Repricing | Buy-low/resell, near-expiry, contrarian, position tracker |

---

## How the opportunity engine works

Every market is scored on **0–10** using a multi-factor engine.

**Sub-scores (each 0–1):**

| Score | What it measures |
|---|---|
| `mispricing` | Sharp 24h move, price vs book-midpoint divergence |
| `momentum` | Directional move confirmed by volume |
| `reversal` | Overstretched price with fragility signals |
| `liquidity` | Raw liquidity depth |
| `tradability` | Spread tightness → execution quality |
| `catalyst` | Time-to-resolution urgency |
| `crowding` | One-sided sentiment (contrarian signal) |
| `inconsistency` | Cross-market logical conflict |
| `repricing_speed` | How fast is the market likely to correct? |
| `exit_probability` | Can you get out at the target price? |
| `competition` | How hard is this for other bots to price? |

**Two scoring modes** (toggle in sidebar):
- **Additive** — weighted sum; good for broad scanning
- **Multiplicative** — product of core factors; any single weak factor kills the score; best for high-conviction setups

**Four preset weight profiles**: Conservative · Balanced · Aggressive · Trader

---

## Project structure

```
polymarket-scanner/
├── app.py                      # Streamlit UI (9 tabs)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .streamlit/config.toml      # Headless / dark theme config
├── data/
│   ├── watchlist.json          # Auto-created; your watchlist
│   └── positions.json          # Auto-created; paper position tracker
└── modules/
    ├── api_client.py           # Gamma + CLOB HTTP client (retry, pagination)
    ├── data_processor.py       # Normalise raw API responses
    ├── scoring.py              # Multi-factor scoring engine
    ├── cross_market.py         # Inconsistency detection
    ├── arbitrage.py            # YES+NO < 1 scanner
    ├── stale_orders.py         # Live-price vs market-price gap detection
    ├── sentiment_bias.py       # Optimism-bias model for crypto/AI/tech
    ├── repricing.py            # Buy-low/resell + complex market finder
    ├── near_expiry.py          # Near-certain near-expiry strategy
    ├── position_manager.py     # Paper trade tracker
    └── watchlist.py            # Local watchlist + alerts
```

---

## Data sources

| Source | URL | Used for |
|---|---|---|
| Polymarket Gamma API | `gamma-api.polymarket.com` | Event + market discovery |
| Polymarket CLOB API | `clob.polymarket.com` | Orderbook, price history |
| Yahoo Finance (unofficial) | `query1.finance.yahoo.com` | Live stock/ETF prices for stale-order detection |
| CoinGecko (public) | `api.coingecko.com` | Live crypto prices |

No authentication or API keys are required for any of these.

---

## Known limitations

- Spread data from the Gamma API is approximate; CLOB orderbook data is more precise but requires a valid token ID
- Stale-order theoretical probabilities use a simple lognormal model — directional guidance only
- Cross-market basket detection is heuristic (shared event ID + binary structure)
- Score thresholds are not back-tested; treat scores as relative rankings
- No real-time streaming — the app polls on refresh (configurable interval)

---

## Disclaimer

> **This tool is for research and market monitoring only.**
> It does not guarantee profitability.
> Prediction markets involve substantial financial risk.
> Wide spreads and low liquidity can make apparent edges completely untradeable.
> Always do your own research before placing any trade.
