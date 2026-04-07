"""
Polymarket Opportunity Scanner
================================
A production-quality Streamlit workstation for discovering, ranking,
and monitoring trading opportunities on Polymarket.

Data sources (all public, no authentication required):
  - Gamma API  https://gamma-api.polymarket.com  — event/market discovery
  - CLOB API   https://clob.polymarket.com        — orderbook / price history

Sections:
  1. Market Scanner        — ranked opportunity table with filters
  2. Opportunity Detail    — full analysis for a selected market
  3. Cross-Market Analyzer — inconsistency detection across related markets
  4. Momentum & Volatility — biggest movers, fragile moves, reversals
  5. Liquidity & Execution — spread / execution-risk dashboard
  6. Watchlist             — tracked markets with alerts

DISCLAIMER:
  This tool is for research and market monitoring only.
  It does not guarantee profitability.  Prediction markets involve
  substantial risk.  Wide spreads and low liquidity can make apparent
  edges completely untradeable.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules import api_client as api
from modules import cross_market as cma
from modules import data_processor as dp
from modules.scoring import (
    PRESETS,
    ScoringWeights,
    score_all,
)
from modules.watchlist import WatchlistManager
from modules.arbitrage import scan_arbitrage, risk_adjusted_size
from modules.stale_orders import get_stale_order_opportunities
from modules.sentiment_bias import apply_bias_to_markets, get_contrarian_markets
from modules.repricing import find_buy_low_opportunities, find_complex_markets
from modules.near_expiry import scan_near_expiry
from modules.position_manager import PositionManager

# ─── logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ─── constants ────────────────────────────────────────────────────────────────
APP_TITLE = "Polymarket Opportunity Scanner"
VERSION = "2.0.0"
MAX_SCAN_PAGES = 12          # max event pages to fetch (100 events/page)
DEFAULT_MAX_MARKETS = 500    # soft cap on markets to score (UI performance)

# ─── colour palette ───────────────────────────────────────────────────────────
RISK_COLORS = {"low": "#2ecc71", "medium": "#f39c12", "high": "#e74c3c"}
CONF_COLORS = {"high": "#3498db", "medium": "#95a5a6", "low": "#bdc3c7"}
OPP_COLORS = {
    "probable_mispricing": "#9b59b6",
    "relative_value": "#1abc9c",
    "breakout_watch": "#e67e22",
    "mean_reversion_watch": "#3498db",
    "catalyst_watch": "#e74c3c",
    "liquidity_trap": "#7f8c8d",
    "execution_sensitive": "#f39c12",
    "contrarian_sentiment": "#2ecc71",
    "monitoring": "#bdc3c7",
    "stale_order": "#8e44ad",
    "arbitrage": "#27ae60",
    "buy_low_resell": "#e74c3c",
    "complex_mispricing": "#d35400",
    "unknown": "#bdc3c7",
}

OPP_LABELS = {
    "probable_mispricing": "Mispricing",
    "relative_value": "Relative Value",
    "breakout_watch": "Breakout",
    "mean_reversion_watch": "Mean Reversion",
    "catalyst_watch": "Catalyst",
    "liquidity_trap": "Liquidity Trap",
    "execution_sensitive": "Exec-Sensitive",
    "contrarian_sentiment": "Contrarian",
    "monitoring": "Monitoring",
    "stale_order": "Stale Order",
    "arbitrage": "Arbitrage",
    "buy_low_resell": "Buy-Low/Resell",
    "complex_mispricing": "Complex Misprice",
    "unknown": "—",
}


# ─── page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── custom CSS ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .metric-card {
        background: #1e1e2e; border-radius: 8px; padding: 12px 16px;
        margin: 4px 0; border-left: 4px solid #3498db;
    }
    .badge {
        display: inline-block; padding: 2px 8px; border-radius: 12px;
        font-size: 0.78em; font-weight: 600; margin: 2px;
    }
    .stDataFrame { font-size: 0.85em; }
    div[data-testid="stSidebarContent"] { padding-top: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─── session-state helpers ────────────────────────────────────────────────────

def _ss(key: str, default: Any = None) -> Any:
    """Get a session-state key with a default."""
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def _init_state() -> None:
    _ss("markets", [])
    _ss("findings", [])
    _ss("arb_results", [])
    _ss("stale_results", [])
    _ss("near_expiry_results", [])
    _ss("buy_low_results", [])
    _ss("last_fetch_ts", 0)
    _ss("selected_market_id", None)
    _ss("weights_preset", "Balanced")
    _ss("custom_weights", PRESETS["Balanced"].copy())
    _ss("scoring_mode", "additive")
    _ss("auto_refresh", False)
    _ss("refresh_interval", 120)


# ─── data loading (cached) ───────────────────────────────────────────────────

@st.cache_data(ttl=90, show_spinner=False)
def load_markets(max_pages: int = MAX_SCAN_PAGES) -> list[dict]:
    """
    Fetch active events, extract + normalise markets.
    Cached for 90 seconds to avoid hammering the API.
    """
    events = api.get_all_active_events(max_pages=max_pages)
    if not events:
        return []
    markets = dp.events_to_markets(events)
    markets = dp.filter_tradable(markets, active_only=True)
    # Cap to avoid browser performance issues
    return markets[:DEFAULT_MAX_MARKETS]


@st.cache_data(ttl=300, show_spinner=False)
def load_price_history(condition_id: str, fidelity: int = 60) -> list[dict]:
    """Fetch recent price history for a single market (5-day window)."""
    if not condition_id:
        return []
    now = int(time.time())
    start = now - 5 * 24 * 3600
    return api.get_price_history(condition_id, start, now, fidelity=fidelity)


@st.cache_data(ttl=30, show_spinner=False)
def load_orderbook(token_id: str) -> dict:
    if not token_id:
        return {}
    return api.get_orderbook(token_id)


# ─── badge helpers ────────────────────────────────────────────────────────────

def risk_badge(level: str) -> str:
    color = RISK_COLORS.get(level, "#bdc3c7")
    return f'<span class="badge" style="background:{color};color:#fff">{level.upper()}</span>'


def opp_badge(opp_type: str) -> str:
    color = OPP_COLORS.get(opp_type, "#bdc3c7")
    label = OPP_LABELS.get(opp_type, opp_type)
    return f'<span class="badge" style="background:{color};color:#fff">{label}</span>'


def conf_badge(conf: str) -> str:
    color = CONF_COLORS.get(conf, "#bdc3c7")
    return f'<span class="badge" style="background:{color};color:#111">{conf.upper()}</span>'


# ─── sidebar ─────────────────────────────────────────────────────────────────

def render_sidebar(wl: WatchlistManager) -> dict:
    """Render sidebar controls; return a dict of active filter values."""
    st.sidebar.title(f"📊 {APP_TITLE}")
    st.sidebar.caption(f"v{VERSION} — research tool only")

    st.sidebar.divider()
    st.sidebar.subheader("⚙ Scoring Preset")

    preset = st.sidebar.selectbox(
        "Preset", list(PRESETS.keys()),
        index=list(PRESETS.keys()).index(_ss("weights_preset", "Balanced")),
    )
    st.session_state["weights_preset"] = preset

    with st.sidebar.expander("Customise weights"):
        weights_raw = {}
        for key, default in PRESETS[preset].items():
            label = key.replace("_", " ").title()
            weights_raw[key] = st.slider(label, 0.0, 4.0, float(default), 0.1, key=f"w_{key}")
        st.session_state["custom_weights"] = weights_raw

    weights = ScoringWeights(**st.session_state["custom_weights"])

    st.sidebar.divider()
    st.sidebar.subheader("🔍 Filters")

    filters = {}
    filters["search"] = st.sidebar.text_input("Search question / title", "")
    filters["category"] = st.sidebar.text_input("Category (partial match)", "")
    filters["opp_type"] = st.sidebar.multiselect(
        "Opportunity type",
        options=list(OPP_LABELS.keys()),
        default=[],
        format_func=lambda x: OPP_LABELS.get(x, x),
    )
    filters["risk"] = st.sidebar.multiselect(
        "Risk level",
        options=["low", "medium", "high"],
        default=[],
    )
    filters["confidence"] = st.sidebar.multiselect(
        "Confidence",
        options=["high", "medium", "low"],
        default=[],
    )
    filters["min_score"] = st.sidebar.slider("Min opportunity score", 0.0, 10.0, 0.0, 0.5)
    filters["min_liquidity"] = st.sidebar.number_input("Min liquidity ($)", 0, 1_000_000, 0, 500)
    filters["min_volume_24h"] = st.sidebar.number_input("Min 24h volume ($)", 0, 500_000, 0, 100)
    filters["max_spread"] = st.sidebar.slider("Max spread", 0.0, 1.0, 1.0, 0.01)
    filters["max_hours"] = st.sidebar.number_input(
        "Max hours to expiry (0 = no limit)", 0, 8760, 0, 24,
    )

    st.sidebar.divider()
    st.sidebar.subheader("🧮 Scoring Mode")
    scoring_mode = st.sidebar.radio(
        "Formula",
        options=["additive", "multiplicative"],
        index=0 if _ss("scoring_mode", "additive") == "additive" else 1,
        help=(
            "**Additive**: weighted sum of all sub-scores (broad scanner).\n\n"
            "**Multiplicative** (Trader mode): product of core factors — "
            "any single weak factor kills the score. Surfaces only markets "
            "where mispricing, repricing speed, liquidity, AND exit probability "
            "are all strong simultaneously."
        ),
    )
    st.session_state["scoring_mode"] = scoring_mode

    st.sidebar.divider()
    st.sidebar.subheader("🔄 Refresh")
    filters["auto_refresh"] = st.sidebar.toggle("Auto-refresh", value=False)
    filters["refresh_interval"] = st.sidebar.select_slider(
        "Interval (s)", options=[30, 60, 90, 120, 180, 300], value=120,
    )
    if st.sidebar.button("🔄 Refresh now", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("🔬 Active Analysis Modules")
    filters["run_stale_orders"] = st.sidebar.checkbox(
        "Stale Order Detection",
        value=True,
        help="Compares market prices to live asset prices (Yahoo Finance / CoinGecko). Slow.",
    )
    filters["run_arb"] = st.sidebar.checkbox(
        "Arbitrage Scanner (YES+NO<1)",
        value=True,
    )
    filters["run_near_expiry"] = st.sidebar.checkbox(
        "Near-Expiry Strategy",
        value=True,
    )
    filters["run_buy_low"] = st.sidebar.checkbox(
        "Buy-Low / Resell Finder",
        value=True,
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "⚠️ **Disclaimer**: This tool is for research and market "
        "monitoring only. It does not guarantee profitability. "
        "Prediction markets involve substantial risk. "
        "Wide spreads and low liquidity can make apparent edges "
        "completely untradeable."
    )

    return filters, weights, scoring_mode


# ─── filter + sort markets ────────────────────────────────────────────────────

def apply_filters(markets: list[dict], f: dict) -> list[dict]:
    result = markets
    if f.get("search"):
        q = f["search"].lower()
        result = [m for m in result if q in m.get("question", "").lower()
                  or q in m.get("event_title", "").lower()]
    if f.get("category"):
        q = f["category"].lower()
        result = [m for m in result if q in m.get("category", "").lower()
                  or any(q in t.lower() for t in m.get("tags", []))]
    if f.get("opp_type"):
        result = [m for m in result if m.get("opportunity_type") in f["opp_type"]]
    if f.get("risk"):
        result = [m for m in result if m.get("risk_level") in f["risk"]]
    if f.get("confidence"):
        result = [m for m in result if m.get("confidence") in f["confidence"]]
    if f.get("min_score", 0) > 0:
        result = [m for m in result if m.get("opportunity_score", 0) >= f["min_score"]]
    if f.get("min_liquidity", 0) > 0:
        result = [m for m in result if m.get("liquidity", 0) >= f["min_liquidity"]]
    if f.get("min_volume_24h", 0) > 0:
        result = [m for m in result if m.get("volume_24h", 0) >= f["min_volume_24h"]]
    if f.get("max_spread", 1.0) < 1.0:
        result = [m for m in result if m.get("spread", 0) <= f["max_spread"]]
    max_h = f.get("max_hours", 0)
    if max_h and max_h > 0:
        result = [m for m in result
                  if m.get("hours_to_expiry", float("inf")) <= max_h]
    return result


# ─── scanner table ────────────────────────────────────────────────────────────

def build_scanner_df(markets: list[dict]) -> pd.DataFrame:
    rows = []
    for i, m in enumerate(markets, 1):
        hours = m.get("hours_to_expiry")
        if hours == float("inf") or hours is None:
            expiry_str = "—"
        elif hours < 24:
            expiry_str = f"{hours:.0f}h"
        else:
            expiry_str = f"{hours/24:.1f}d"

        rows.append(
            {
                "Rank": i,
                "Score": m.get("opportunity_score", 0),
                "Question": m.get("question", "")[:90],
                "Category": m.get("category", "—") or "—",
                "Price": m.get("price", 0),
                "Bid": m.get("best_bid", 0),
                "Ask": m.get("best_ask", 0),
                "Spread": m.get("spread", 0),
                "Liquidity": m.get("liquidity", 0),
                "Vol 24h": m.get("volume_24h", 0),
                "Expiry": expiry_str,
                "Type": OPP_LABELS.get(m.get("opportunity_type", ""), "—"),
                "Risk": m.get("risk_level", "—"),
                "Conf": m.get("confidence", "—"),
                "Explanation": m.get("explanation", ""),
                "_market_id": m.get("market_id", ""),
            }
        )
    return pd.DataFrame(rows)


def format_scanner_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a display-only copy with formatted columns."""
    disp = df.copy()
    for col in ["Price", "Bid", "Ask", "Spread"]:
        if col in disp.columns:
            disp[col] = disp[col].apply(lambda x: f"{x:.3f}" if isinstance(x, float) else x)
    for col in ["Liquidity", "Vol 24h"]:
        if col in disp.columns:
            disp[col] = disp[col].apply(
                lambda x: f"${x:,.0f}" if isinstance(x, (int, float)) else x
            )
    if "Score" in disp.columns:
        disp["Score"] = disp["Score"].apply(lambda x: f"{x:.2f}")
    return disp.drop(columns=["_market_id"], errors="ignore")


# ─── price chart ─────────────────────────────────────────────────────────────

def price_chart(history: list[dict], question: str) -> Optional[go.Figure]:
    if not history:
        return None
    try:
        df = pd.DataFrame(history)
        if "t" in df.columns and "p" in df.columns:
            df["ts"] = pd.to_datetime(df["t"], unit="s", utc=True)
            df = df.sort_values("ts")
            fig = px.line(
                df, x="ts", y="p",
                title=f"Price History — {question[:60]}",
                labels={"ts": "Time (UTC)", "p": "YES Price"},
            )
            fig.update_layout(
                yaxis_range=[0, 1],
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            fig.update_traces(line_color="#3498db", line_width=2)
            return fig
    except Exception as exc:
        logger.debug("Price chart failed: %s", exc)
    return None


# ─── orderbook chart ──────────────────────────────────────────────────────────

def orderbook_chart(book: dict, token_label: str = "YES") -> Optional[go.Figure]:
    if not book:
        return None
    try:
        bids = sorted(book.get("bids", []), key=lambda x: float(x.get("price", 0)), reverse=True)
        asks = sorted(book.get("asks", []), key=lambda x: float(x.get("price", 0)))
        if not bids and not asks:
            return None

        bid_prices = [float(b["price"]) for b in bids[:15]]
        bid_sizes = [float(b["size"]) for b in bids[:15]]
        ask_prices = [float(a["price"]) for a in asks[:15]]
        ask_sizes = [float(a["size"]) for a in asks[:15]]

        # Cumulative depth
        bid_cum = np.cumsum(bid_sizes[::-1])[::-1].tolist()
        ask_cum = np.cumsum(ask_sizes).tolist()

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=bid_prices, y=bid_cum, fill="tozeroy",
                name="Bid depth", line_color="#2ecc71", fillcolor="rgba(46,204,113,0.2)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ask_prices, y=ask_cum, fill="tozeroy",
                name="Ask depth", line_color="#e74c3c", fillcolor="rgba(231,76,60,0.2)",
            )
        )
        fig.update_layout(
            title=f"Orderbook — {token_label}",
            xaxis_title="Price",
            yaxis_title="Cumulative Size",
            height=280,
            margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig
    except Exception as exc:
        logger.debug("Orderbook chart failed: %s", exc)
    return None


# ─── score breakdown chart ────────────────────────────────────────────────────

def score_breakdown_chart(scores: dict) -> go.Figure:
    labels = [k.replace("_score", "").replace("_", " ").title() for k in scores]
    values = [round(v, 3) for v in scores.values()]
    colors = [
        "#3498db" if v >= 0.6 else "#f39c12" if v >= 0.35 else "#95a5a6"
        for v in values
    ]
    fig = go.Figure(
        go.Bar(
            x=values, y=labels, orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Signal Decomposition",
        xaxis_range=[0, 1.05],
        height=280,
        margin=dict(l=10, r=50, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ─── Tab 1: Market Scanner ────────────────────────────────────────────────────

def render_market_scanner(markets: list[dict], filters: dict, wl: WatchlistManager) -> None:
    filtered = apply_filters(markets, filters)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Markets scanned", len(markets))
    col2.metric("After filters", len(filtered))
    high_conf = sum(1 for m in filtered if m.get("confidence") == "high")
    col3.metric("High confidence", high_conf)
    on_watchlist = sum(1 for m in filtered if wl.contains(m.get("market_id", "")))
    col4.metric("On watchlist", on_watchlist)

    if not filtered:
        st.info("No markets match the current filters.  Try relaxing the sidebar constraints.")
        return

    df = build_scanner_df(filtered)
    display_df = format_scanner_df(df)

    # Sort control
    sort_col = st.selectbox(
        "Sort by", ["Score", "Vol 24h", "Liquidity", "Spread", "Price"], index=0,
        key="scanner_sort",
    )
    display_df = display_df.sort_values(sort_col, ascending=False)

    st.dataframe(
        display_df.drop(columns=["Explanation"], errors="ignore"),
        use_container_width=True,
        height=420,
        hide_index=True,
    )

    # CSV download
    csv = df.to_csv(index=False)
    st.download_button(
        "⬇ Download CSV", csv, "polymarket_opportunities.csv", "text/csv",
        use_container_width=False,
    )

    st.divider()
    st.subheader("Select a market for detail")
    options = {f"[{m.get('opportunity_score',0):.1f}] {m.get('question','')[:80]}":
               m.get("market_id") for m in filtered[:100]}
    chosen_label = st.selectbox("Market", ["— select —"] + list(options.keys()), key="detail_picker")
    if chosen_label != "— select —":
        st.session_state["selected_market_id"] = options[chosen_label]


# ─── Tab 2: Opportunity Detail ────────────────────────────────────────────────

def render_opportunity_detail(markets: list[dict], wl: WatchlistManager) -> None:
    mid = st.session_state.get("selected_market_id")
    market_map = {m["market_id"]: m for m in markets}

    if not mid:
        st.info("Select a market in the Market Scanner tab to view its detail here.")
        # Quick picker as fallback
        if markets:
            label_map = {f"[{m.get('opportunity_score',0):.1f}] {m.get('question','')[:80]}":
                         m["market_id"] for m in markets[:50]}
            chosen = st.selectbox("Or pick one now:", ["—"] + list(label_map.keys()))
            if chosen != "—":
                mid = label_map[chosen]
                st.session_state["selected_market_id"] = mid
        if not mid:
            return

    m = market_map.get(mid)
    if not m:
        st.warning("Market not found in current dataset.")
        return

    # ── header ──
    col_h1, col_h2 = st.columns([4, 1])
    with col_h1:
        st.subheader(m.get("question", ""))
        st.caption(f"Event: {m.get('event_title', '—')}  |  Category: {m.get('category', '—')}")
    with col_h2:
        if wl.contains(mid):
            if st.button("★ Remove from watchlist"):
                wl.remove(mid)
                st.toast("Removed from watchlist")
        else:
            if st.button("☆ Add to watchlist"):
                wl.add(m)
                st.toast("Added to watchlist")

    # ── badges ──
    badges_html = (
        opp_badge(m.get("opportunity_type", "unknown"))
        + risk_badge(m.get("risk_level", "medium"))
        + conf_badge(m.get("confidence", "low"))
    )
    st.markdown(badges_html, unsafe_allow_html=True)

    # ── key metrics ──
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("YES Price", f"{m.get('price', 0):.3f}")
    c2.metric("Best Bid", f"{m.get('best_bid', 0):.3f}")
    c3.metric("Best Ask", f"{m.get('best_ask', 0):.3f}")
    c4.metric("Spread", f"{m.get('spread', 0):.3f}")
    c5.metric("Liquidity", f"${m.get('liquidity', 0):,.0f}")
    c6.metric("Opp. Score", f"{m.get('opportunity_score', 0):.2f} / 10")

    hours = m.get("hours_to_expiry")
    if hours and hours != float("inf"):
        label = f"{hours:.0f}h" if hours < 48 else f"{hours/24:.1f}d"
        st.metric("Time to expiry", label)

    # ── price history chart ──
    st.divider()
    cid = m.get("condition_id", "")
    if cid:
        with st.spinner("Loading price history…"):
            hist = load_price_history(cid)
        fig = price_chart(hist, m.get("question", ""))
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No price history available for this market.")
    else:
        st.caption("No condition_id — price history unavailable.")

    # ── signal decomposition ──
    st.divider()
    col_score, col_book = st.columns(2)
    with col_score:
        scores = m.get("scores", {})
        if scores:
            st.plotly_chart(score_breakdown_chart(scores), use_container_width=True)
        else:
            st.caption("Score breakdown unavailable.")

    with col_book:
        token_ids = m.get("token_ids", [])
        if token_ids:
            with st.spinner("Loading orderbook…"):
                book = load_orderbook(token_ids[0])
            fig_ob = orderbook_chart(book, token_label="YES")
            if fig_ob:
                st.plotly_chart(fig_ob, use_container_width=True)
            else:
                st.caption("Orderbook data unavailable.")
        else:
            st.caption("No token_id — orderbook unavailable.")

    # ── analysis text ──
    st.divider()
    st.subheader("Analysis")
    col_thesis, col_risk = st.columns(2)
    with col_thesis:
        with st.expander("Why this market may be interesting", expanded=True):
            st.write(m.get("explanation", "No explanation generated."))

            opp_type = m.get("opportunity_type", "")
            type_guidance = {
                "probable_mispricing": (
                    "The price has moved sharply or diverges from the order-book midpoint. "
                    "If the move is an overreaction, fading it could be profitable."
                ),
                "relative_value": (
                    "A cross-market inconsistency was detected.  One side of the trade "
                    "may be mispriced relative to logically related markets."
                ),
                "breakout_watch": (
                    "Strong directional momentum is present.  If supported by genuine "
                    "information flow, the trend may continue."
                ),
                "mean_reversion_watch": (
                    "The market is at an extreme with signs of exhaustion. "
                    "A reversion toward fair value is possible."
                ),
                "catalyst_watch": (
                    "The market is approaching resolution.  Price may move sharply "
                    "as new information emerges close to the deadline."
                ),
                "contrarian_sentiment": (
                    "Extreme one-sided positioning detected.  If the crowd is wrong, "
                    "the move back can be violent."
                ),
                "liquidity_trap": (
                    "The spread is very wide.  Any apparent edge may be consumed "
                    "by transaction cost — trade with extreme caution or avoid."
                ),
            }
            if opp_type in type_guidance:
                st.info(type_guidance[opp_type])

    with col_risk:
        with st.expander("What could invalidate this", expanded=True):
            risk_notes = []
            spread = m.get("spread", 0)
            liq = m.get("liquidity", 0)
            hours = m.get("hours_to_expiry") or float("inf")

            if spread > 0.10:
                risk_notes.append(
                    f"Wide spread ({spread:.3f}) means execution cost is high — "
                    f"the edge must be larger than the spread to be profitable."
                )
            if liq < 1000:
                risk_notes.append(
                    f"Very thin market (${liq:,.0f} liquidity) — position size is "
                    f"severely limited and prices may not be reliable."
                )
            if hours < 12:
                risk_notes.append(
                    "Market resolves very soon — binary outcome risk is high; "
                    "exit options are limited."
                )
            if m.get("change_24h", 0) and abs(m.get("change_24h", 0)) > 0.15:
                risk_notes.append(
                    "The large recent move may already reflect fully informed pricing. "
                    "Fading momentum on a genuinely informed market is dangerous."
                )
            if m.get("confidence") == "low":
                risk_notes.append(
                    "Confidence is LOW — multiple signal factors are weak or absent. "
                    "Treat this as a monitoring candidate, not an active opportunity."
                )
            if not risk_notes:
                risk_notes.append(
                    "No major red flags detected, but always verify with additional "
                    "research before trading."
                )
            for note in risk_notes:
                st.warning(note)

    # ── metadata ──
    with st.expander("Full metadata"):
        meta_keys = [
            "market_id", "condition_id", "event_id", "slug", "category", "tags",
            "active", "closed", "end_date", "hours_to_expiry", "volume", "volume_24h",
            "outcomes", "outcome_prices", "token_ids",
        ]
        meta = {k: m.get(k) for k in meta_keys}
        st.json(meta)


# ─── Tab 3: Cross-Market Analyzer ────────────────────────────────────────────

def render_cross_market(findings: list[dict], markets: list[dict]) -> None:
    st.subheader("Cross-Market Inconsistency Analysis")
    st.caption(
        "Checks: complementary mismatch · basket sum · monotonicity violation · near-duplicate divergence"
    )

    if not findings:
        st.success("No significant cross-market inconsistencies detected in the current dataset.")
        return

    # Summary metrics
    type_counts: dict[str, int] = {}
    for f in findings:
        t = f.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    c1, c2, c3 = st.columns(3)
    c1.metric("Total findings", len(findings))
    c2.metric("Severe (≥ 0.6)", sum(1 for f in findings if f.get("severity", 0) >= 0.6))
    c3.metric("Types found", len(type_counts))

    # Filter by type
    types_present = sorted(type_counts.keys())
    sel_types = st.multiselect(
        "Filter by type", types_present, default=types_present, key="cma_type_filter"
    )
    filtered = [f for f in findings if f.get("type") in sel_types]

    min_sev = st.slider("Min severity", 0.0, 1.0, 0.0, 0.05, key="cma_sev")
    filtered = [f for f in filtered if f.get("severity", 0) >= min_sev]

    df = pd.DataFrame(filtered)[
        ["type", "severity", "market_a", "market_b", "observed", "expected", "notes"]
    ].rename(columns={
        "type": "Type", "severity": "Severity",
        "market_a": "Market A", "market_b": "Market B",
        "observed": "Observed", "expected": "Expected", "notes": "Notes",
    })
    df["Severity"] = df["Severity"].apply(lambda x: f"{x:.3f}")
    st.dataframe(df, use_container_width=True, height=380, hide_index=True)

    csv = df.to_csv(index=False)
    st.download_button("⬇ Download CSV", csv, "cross_market_findings.csv", "text/csv")

    # Severity distribution
    sev_vals = [f.get("severity", 0) for f in findings]
    if sev_vals:
        fig = px.histogram(
            x=sev_vals, nbins=20,
            title="Severity Distribution",
            labels={"x": "Severity", "y": "Count"},
            color_discrete_sequence=["#9b59b6"],
        )
        fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=20),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)


# ─── Tab 4: Momentum & Volatility ────────────────────────────────────────────

def render_momentum(markets: list[dict]) -> None:
    st.subheader("Momentum & Volatility Dashboard")

    tradable = [m for m in markets if m.get("liquidity", 0) > 200]

    def _sort(field: str, n: int = 15) -> list[dict]:
        return sorted(tradable, key=lambda x: abs(x.get(field) or 0), reverse=True)[:n]

    tab_mom, tab_rev, tab_vol, tab_frag = st.tabs(
        ["Biggest Movers", "Reversal Candidates", "High Volatility", "Fragile Moves"]
    )

    def _mini_table(items: list[dict], cols: list[str]) -> None:
        if not items:
            st.info("No data.")
            return
        rows = []
        for m in items:
            row = {"Question": m.get("question", "")[:70]}
            for c in cols:
                v = m.get(c)
                if isinstance(v, float):
                    row[c.replace("_", " ").title()] = f"{v:.3f}" if c != "volume_24h" else f"${v:,.0f}"
                else:
                    row[c.replace("_", " ").title()] = v
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_mom:
        movers = _sort("change_24h")
        st.caption("Markets with largest absolute 24h price moves (min $200 liquidity)")
        _mini_table(movers, ["change_24h", "price", "volume_24h", "liquidity"])

        if movers:
            df_m = pd.DataFrame({
                "Question": [m.get("question", "")[:40] for m in movers],
                "Change 24h": [m.get("change_24h", 0) for m in movers],
            })
            fig = px.bar(df_m, x="Change 24h", y="Question", orientation="h",
                         color="Change 24h", color_continuous_scale="RdYlGn",
                         title="24h Price Change")
            fig.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    with tab_rev:
        rev_sorted = sorted(tradable,
                            key=lambda x: x.get("scores", {}).get("reversal_score", 0),
                            reverse=True)[:15]
        st.caption("Markets with highest reversal score — potential mean-reversion setups")
        _mini_table(rev_sorted, ["price", "change_24h", "spread", "liquidity"])

    with tab_vol:
        vol_sorted = sorted(tradable, key=lambda x: x.get("volume_24h", 0), reverse=True)[:15]
        st.caption("Markets with highest 24h volume — most active trading")
        _mini_table(vol_sorted, ["volume_24h", "price", "change_24h", "liquidity"])

    with tab_frag:
        # Fragile = big price move but thin liquidity
        def fragility(m: dict) -> float:
            ch = abs(m.get("change_24h") or 0)
            liq = max(m.get("liquidity") or 1, 1)
            return ch / (liq ** 0.3)

        frag_sorted = sorted(tradable, key=fragility, reverse=True)[:15]
        st.caption("Markets where price moved significantly but liquidity is thin — fragile signals")
        _mini_table(frag_sorted, ["change_24h", "liquidity", "spread", "price"])


# ─── Tab 5: Liquidity & Execution ────────────────────────────────────────────

def render_liquidity(markets: list[dict]) -> None:
    st.subheader("Liquidity & Execution Risk Dashboard")

    tab_spread, tab_thin, tab_deep, tab_score = st.tabs(
        ["Widest Spreads", "Thinnest Books", "Deep Liquid Markets", "Tradability Scores"]
    )

    def _mini_table(items: list[dict], cols: list[str]) -> None:
        if not items:
            st.info("No data.")
            return
        rows = []
        for m in items:
            row = {"Question": m.get("question", "")[:70]}
            for c in cols:
                v = m.get(c)
                if isinstance(v, float):
                    if "liquidity" in c or "volume" in c:
                        row[c.replace("_", " ").title()] = f"${v:,.0f}"
                    else:
                        row[c.replace("_", " ").title()] = f"{v:.3f}"
                else:
                    row[c.replace("_", " ").title()] = v
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_spread:
        wide = sorted(markets, key=lambda x: x.get("spread") or 0, reverse=True)[:20]
        st.caption(
            "Markets with widest bid-ask spreads.  These may have apparent edge "
            "but execution cost is high — categorised as **liquidity_trap** or **execution_sensitive**."
        )
        _mini_table(wide, ["spread", "price", "liquidity", "volume_24h"])

        if wide:
            df_sp = pd.DataFrame({
                "Question": [m.get("question", "")[:45] for m in wide],
                "Spread": [m.get("spread", 0) for m in wide],
                "Liquidity": [m.get("liquidity", 0) for m in wide],
            })
            fig = px.scatter(df_sp, x="Spread", y="Liquidity", text="Question",
                             title="Spread vs Liquidity",
                             color="Spread", color_continuous_scale="Reds")
            fig.update_traces(textposition="top center", textfont_size=8)
            fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    with tab_thin:
        thin = sorted(
            [m for m in markets if m.get("liquidity", 0) < 5000],
            key=lambda x: x.get("liquidity") or 0,
        )[:20]
        st.caption("Markets with lowest liquidity — prices may be unreliable.")
        _mini_table(thin, ["liquidity", "spread", "volume_24h", "price"])

    with tab_deep:
        deep = sorted(markets, key=lambda x: x.get("liquidity") or 0, reverse=True)[:20]
        st.caption("Most liquid markets — best execution quality.")
        _mini_table(deep, ["liquidity", "spread", "volume_24h", "price"])

    with tab_score:
        scored = sorted(
            markets,
            key=lambda x: x.get("scores", {}).get("tradability_score", 0),
            reverse=True,
        )[:20]
        st.caption("Markets ranked by tradability score (tight spread + good liquidity).")
        rows = []
        for m in scored:
            ts = m.get("scores", {}).get("tradability_score", 0)
            rows.append({
                "Question": m.get("question", "")[:70],
                "Tradability": f"{ts:.2f}",
                "Spread": f"{m.get('spread', 0):.3f}",
                "Liquidity": f"${m.get('liquidity', 0):,.0f}",
                "Opp. Score": f"{m.get('opportunity_score', 0):.2f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ─── Tab 6: Watchlist ────────────────────────────────────────────────────────

def render_watchlist(markets: list[dict], wl: WatchlistManager) -> None:
    st.subheader("Watchlist")

    wl_data = wl.get_all()
    market_map = {m["market_id"]: m for m in markets}

    if not wl_data:
        st.info("Your watchlist is empty. Add markets from the Market Scanner or Detail tabs.")
        return

    st.metric("Markets watched", len(wl_data))

    for market_id, entry in wl_data.items():
        m = market_map.get(market_id)
        question = entry.get("question", market_id)

        with st.expander(f"{'★' if m else '?'} {question[:80]}"):
            col1, col2 = st.columns([3, 1])
            with col1:
                if m:
                    st.markdown(
                        f"**Score:** {m.get('opportunity_score', 0):.2f}  "
                        f"| **Price:** {m.get('price', 0):.3f}  "
                        f"| **Spread:** {m.get('spread', 0):.3f}  "
                        f"| **Liquidity:** ${m.get('liquidity', 0):,.0f}"
                    )
                    badges = (
                        opp_badge(m.get("opportunity_type", "unknown"))
                        + risk_badge(m.get("risk_level", "medium"))
                        + conf_badge(m.get("confidence", "low"))
                    )
                    st.markdown(badges, unsafe_allow_html=True)
                else:
                    st.caption("Market not in current scan — may have closed.")

                # Alerts
                if m:
                    wl.update_snapshot(m)
                    alerts = wl.check_alerts(m)
                    for alert in alerts:
                        sev = alert.get("severity", "medium")
                        msg = alert.get("message", "")
                        if sev == "high":
                            st.error(f"🚨 {msg}")
                        else:
                            st.warning(f"⚠ {msg}")

                # Snapshot history chart
                snaps = wl.get_snapshots(market_id)
                if len(snaps) >= 2:
                    snap_df = pd.DataFrame(snaps)
                    if "price" in snap_df.columns and snap_df["price"].notna().any():
                        snap_df["ts"] = pd.to_datetime(snap_df["ts"])
                        fig = px.line(snap_df, x="ts", y="price",
                                      title="Watchlist price tracking",
                                      labels={"ts": "Time", "price": "YES Price"})
                        fig.update_layout(
                            height=200, yaxis_range=[0, 1],
                            margin=dict(l=10, r=10, t=30, b=10),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.caption(f"Added: {entry.get('added_at', '')[:10]}")
                if st.button("Remove", key=f"rm_{market_id}"):
                    wl.remove(market_id)
                    st.rerun()


# ─── Tab 7: Arbitrage Scanner ────────────────────────────────────────────────

def render_arbitrage(arb_results: list[dict]) -> None:
    st.subheader("⚡ Arbitrage Scanner — YES + NO < 1")
    st.caption(
        "When YES_price + NO_price < 1, buying both sides guarantees a profit at resolution. "
        "Net profit = (1 − fee_rate) − (YES + NO).  Fee rate ≈ 2%."
    )

    if not arb_results:
        st.success("No YES+NO < 1 arbitrage detected in the current market scan.")
        return

    actionable = [r for r in arb_results if r.get("actionable")]
    marginal = [r for r in arb_results if not r.get("actionable")]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total detected", len(arb_results))
    col2.metric("Actionable (after fees + liquidity)", len(actionable))
    col3.metric("Marginal / illiquid", len(marginal))

    if actionable:
        st.markdown("#### Actionable Opportunities")
        rows = []
        for r in actionable:
            rows.append({
                "Question": r.get("question", "")[:70],
                "YES": f"{r.get('yes_price', 0):.4f}",
                "NO": f"{r.get('no_price', 0):.4f}",
                "Total Cost": f"{r.get('total_cost', 0):.4f}",
                "Net Profit %": f"{r.get('net_profit_pct', 0):.2f}%",
                "Liquidity": f"${r.get('liquidity', 0):,.0f}",
                "Suggested Size": f"${r.get('max_position_usd', 0):,.0f}",
                "Hours Left": f"{r.get('hours_to_expiry', 0):.0f}h",
                "Category": r.get("category", "—"),
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download CSV", df.to_csv(index=False), "arbitrage.csv", "text/csv")

    with st.expander(f"Marginal / illiquid ({len(marginal)} markets)"):
        rows = []
        for r in marginal:
            rows.append({
                "Question": r.get("question", "")[:70],
                "Total Cost": f"{r.get('total_cost', 0):.4f}",
                "Net Profit %": f"{r.get('net_profit_pct', 0):.2f}%",
                "Reason": r.get("liquidity_note", "—"),
                "Partial Fill Risk": r.get("partial_fill_warning") or "—",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.info(
        "**Risk note**: If only one side fills, the position becomes unhedged and directional. "
        "Size conservatively relative to available liquidity. "
        "Polymarket's ~2% fee is already deducted from the net profit figures above."
    )


# ─── Tab 8: Stale Orders ─────────────────────────────────────────────────────

def render_stale_orders(stale_results: list[dict]) -> None:
    st.subheader("🕐 Stale Order Detection")
    st.caption(
        "Compares Polymarket contract prices to theoretical probabilities derived from "
        "live asset prices (Yahoo Finance / CoinGecko).  Large gaps = stale order."
    )

    if not stale_results:
        st.info(
            "No stale orders detected.  Either no parseable ticker/threshold questions "
            "were found, or prices are consistent with live data."
        )
        return

    strong = [r for r in stale_results if r.get("signal_strength") == "strong"]
    moderate = [r for r in stale_results if r.get("signal_strength") == "moderate"]

    col1, col2 = st.columns(2)
    col1.metric("Strong signals (≥25% gap)", len(strong))
    col2.metric("Moderate signals (15-25% gap)", len(moderate))

    def _stale_table(items: list[dict]) -> None:
        if not items:
            st.info("None.")
            return
        rows = []
        for r in items:
            rows.append({
                "Question": r.get("question", "")[:70],
                "Ticker": r.get("ticker", ""),
                "Live Price": f"{r.get('live_asset_price', 0):,.2f}",
                "Threshold": f"{r.get('threshold', 0):,.2f}",
                "Direction": r.get("direction", ""),
                "Theo Prob": f"{r.get('theoretical_prob', 0):.3f}",
                "Market Price": f"{r.get('market_price', 0):.3f}",
                "Signal": f"{r.get('signal', 0):+.3f}",
                "Action": r.get("action", ""),
                "Hours Left": f"{r.get('hours_to_expiry', 0):.0f}h",
                "Liquidity": f"${r.get('liquidity', 0):,.0f}",
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

    if strong:
        st.markdown("#### Strong Signals")
        _stale_table(strong)
    if moderate:
        st.markdown("#### Moderate Signals")
        _stale_table(moderate)

    st.warning(
        "**Model caveat**: The theoretical probability uses a simple lognormal Gaussian model "
        "with fixed volatility priors — not a proper options pricing model.  "
        "Use as a directional flag only; always verify the live asset price independently."
    )


# ─── Tab 9: Buy-Low / Resell & Near-Expiry ────────────────────────────────────

def render_repricing_trades(
    buy_low: list[dict],
    near_expiry: list[dict],
    markets: list[dict],
    pm: PositionManager,
) -> None:
    st.subheader("🔄 Repricing & Near-Expiry Strategies")
    st.caption(
        "Two strategies that profit WITHOUT needing to predict the final outcome: "
        "(1) buy cheap contracts and sell after repricing; "
        "(2) capture near-certain near-expiry outcomes."
    )

    tab_bl, tab_ne, tab_complex, tab_contrarian, tab_positions = st.tabs([
        "Buy-Low / Resell",
        "Near-Expiry Deployment",
        "Complex Markets",
        "Contrarian (Bias-Adjusted)",
        "Position Tracker",
    ])

    # ── Buy-Low / Resell ──
    with tab_bl:
        st.markdown(
            "Markets where YES price is between 3% and 15%, with expected repricing "
            "to higher levels.  Target: sell at entry × 1.4 before resolution."
        )
        if not buy_low:
            st.info("No buy-low opportunities found under current filters.")
        else:
            rows = []
            for r in buy_low:
                rows.append({
                    "Question": r.get("question", "")[:70],
                    "Entry": f"{r.get('price', 0):.4f}",
                    "Target": f"{r.get('target_price', 0):.4f}",
                    "Stop": f"{r.get('stop_loss', 0):.4f}",
                    "Gain %": f"+{r.get('expected_gain_pct', 0):.0f}%",
                    "Exit Prob": f"{r.get('exit_probability', 0):.2f}",
                    "Reprice Spd": f"{r.get('repricing_speed', 0):.2f}",
                    "Complexity": f"{r.get('complexity_score', 0):.2f}",
                    "Liquidity": f"${r.get('liquidity', 0):,.0f}",
                    "Quality": f"{r.get('quality_score', 0):.2f}",
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.info(
                "**Entry logic**: buy when price is cheap and repricing is expected soon.  "
                "**Exit logic**: sell when current_price ≥ target_price.  "
                "**Stop-loss**: exit if price drops to 50% of entry.  "
                "This is NOT a hold-to-resolution strategy."
            )

            # Quick add-to-positions form
            market_map = {m.get("question", "")[:70]: m for m in markets}
            selected_q = st.selectbox(
                "Track a position (paper trade)", ["—"] + [r["Question"] for r in rows],
                key="bl_add_sel",
            )
            if selected_q != "—":
                opp = next((r for r in buy_low if r.get("question", "")[:70] == selected_q), None)
                if opp:
                    size = st.number_input("Size (USD)", 10.0, 10000.0, 100.0, 10.0, key="bl_size")
                    if st.button("Add to Position Tracker", key="bl_add_btn"):
                        m_full = market_map.get(selected_q, {"market_id": "", "question": selected_q})
                        pid = pm.open_position(
                            market=m_full,
                            entry_price=opp["price"],
                            side="YES",
                            target_price=opp["target_price"],
                            stop_loss=opp["stop_loss"],
                            size_usd=size,
                            strategy="buy_low_sell_before_resolution",
                            expected_holding_hours=24,
                            notes=opp.get("notes", ""),
                        )
                        st.success(f"Position {pid} added.")

    # ── Near-Expiry ──
    with tab_ne:
        st.markdown(
            "Near-expiry markets (< 24h) where one outcome is near-certain. "
            "Deploy capital for small but high-probability returns."
        )
        if not near_expiry:
            st.info("No near-expiry opportunities in the current scan.")
        else:
            act = [r for r in near_expiry if r.get("is_profitable")]
            marg = [r for r in near_expiry if not r.get("is_profitable")]
            st.metric("Profitable after fees", len(act))

            rows = []
            for r in act + marg:
                rows.append({
                    "Question": r.get("question", "")[:70],
                    "Side": r.get("side", ""),
                    "Entry": f"{r.get('entry_price', 0):.4f}",
                    "Net Profit %": f"{r.get('net_profit_pct', 0):.2f}%",
                    "Risk/Reward": f"{r.get('risk_reward_ratio', 0):.0f}:1",
                    "Certainty": r.get("certainty_confidence", ""),
                    "Hours": f"{r.get('hours_to_expiry', 0):.1f}h",
                    "Liquidity": f"${r.get('liquidity', 0):,.0f}",
                    "Suggested $": f"${r.get('suggested_size_usd', 0):,.0f}",
                    "Urgency": r.get("urgency", ""),
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.warning(
                "**Critical risk**: What looks near-certain may not be.  "
                "A single unexpected resolution against you erases many winning trades.  "
                "Always verify the underlying event state independently before trading.  "
                "Size with hard position limits."
            )

    # ── Complex Markets ──
    with tab_complex:
        st.markdown(
            "Markets requiring multiple variables or ranking computations — "
            "harder for other bots to price correctly in real-time."
        )
        complex_markets = find_complex_markets(markets, min_complexity=0.25)
        if not complex_markets:
            st.info("No complex markets detected above threshold.")
        else:
            rows = []
            for m in complex_markets[:30]:
                rows.append({
                    "Question": m.get("question", "")[:80],
                    "Complexity": f"{m.get('complexity_score', 0):.2f}",
                    "Price": f"{m.get('price', 0):.3f}",
                    "Opp. Score": f"{m.get('opportunity_score', 0):.2f}",
                    "Liquidity": f"${m.get('liquidity', 0):,.0f}",
                    "Category": m.get("category", "—"),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Contrarian (Sentiment Bias) ──
    with tab_contrarian:
        st.markdown(
            "Markets where sentiment/narrative bias is likely inflating the YES price.  "
            "Adjusted probability = raw_probability − optimism_bias.  "
            "Prefer **BUY NO** on these markets."
        )
        contrarian = get_contrarian_markets(markets)
        if not contrarian:
            st.info("No high-bias contrarian candidates found.")
        else:
            rows = []
            for m in contrarian:
                bias_data = m.get("sentiment_bias", {})
                rows.append({
                    "Question": m.get("question", "")[:70],
                    "Raw Prob": f"{bias_data.get('raw_probability', 0):.3f}",
                    "Bias": f"{bias_data.get('optimism_bias', 0):.3f}",
                    "Adjusted": f"{bias_data.get('adjusted_probability', 0):.3f}",
                    "Category": m.get("category", "—"),
                    "Liquidity": f"${m.get('liquidity', 0):,.0f}",
                    "Action": "BUY NO",
                    "Explanation": bias_data.get("explanation", "")[:80],
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.caption(
                "Bias components: category (crypto > AI > tech), hype keywords, "
                "extreme threshold, upside framing.  Max total bias capped at 35%.  "
                "These are heuristic adjustments — not statistically calibrated."
            )

    # ── Position Tracker ──
    with tab_positions:
        st.markdown("Paper position tracker — record buy-low entries; monitor targets and stops.")

        # Batch-update open positions
        changed = pm.batch_update(markets)
        for pos in changed:
            if pos.get("status") == "target_hit":
                st.success(f"🎯 TARGET HIT: {pos.get('question', '')[:60]} — "
                           f"at {pos.get('current_price', 0):.3f}")
            elif pos.get("status") == "stop_hit":
                st.error(f"🛑 STOP HIT: {pos.get('question', '')[:60]} — "
                         f"at {pos.get('current_price', 0):.3f}")

        # Stats
        stats = pm.summary_stats()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Closed positions", stats["total_closed"])
        c2.metric("Win rate", f"{stats['win_rate']:.1f}%")
        c3.metric("Total P&L", f"${stats['total_pnl_usd']:.2f}")
        c4.metric("Avg P&L %", f"{stats['avg_pnl_pct']:.2f}%")

        open_pos = pm.get_open()
        alerts = pm.get_alerts()

        if alerts:
            st.markdown("#### Alerts")
            for pos in alerts:
                if "target" in pos.get("status", ""):
                    st.success(
                        f"🎯 {pos.get('question', '')[:60]} — "
                        f"Target hit at {pos.get('current_price', 0):.3f}"
                    )
                else:
                    st.error(
                        f"🛑 {pos.get('question', '')[:60]} — "
                        f"Stop hit at {pos.get('current_price', 0):.3f}"
                    )
                col1, col2 = st.columns(2)
                if col1.button("Close (manual)", key=f"close_{pos['position_id']}"):
                    pm.close_position(pos["position_id"], pos["current_price"], "target_manual")
                    st.rerun()

        if open_pos:
            st.markdown("#### Open Positions")
            rows = []
            for pos in open_pos:
                pnl = pos.get("pnl_usd") or 0
                pnl_pct = pos.get("pnl_pct") or 0
                rows.append({
                    "ID": pos["position_id"],
                    "Question": pos.get("question", "")[:55],
                    "Side": pos.get("side", ""),
                    "Entry": f"{pos.get('entry_price', 0):.4f}",
                    "Current": f"{pos.get('current_price', 0):.4f}",
                    "Target": f"{pos.get('target_price', 0):.4f}",
                    "Stop": f"{pos.get('stop_loss', 0):.4f}",
                    "P&L USD": f"${pnl:+.2f}",
                    "P&L %": f"{pnl_pct:+.1f}%",
                    "Strategy": pos.get("strategy", ""),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        elif not open_pos and not alerts:
            st.info("No open positions.  Add entries from the Buy-Low / Resell tab.")

        # Manual close
        all_pos = pm.get_all()
        open_ids = [p["position_id"] for p in all_pos if p.get("status") == "open"]
        if open_ids:
            with st.expander("Manual close"):
                pid_close = st.selectbox("Position ID", open_ids, key="pos_close_sel")
                exit_px = st.number_input("Exit price", 0.001, 1.0, 0.1, 0.001, key="pos_exit_px")
                if st.button("Close position", key="pos_close_btn"):
                    pm.close_position(pid_close, exit_px, "manual")
                    st.rerun()


# ─── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    _init_state()
    wl = WatchlistManager()
    pm = PositionManager()

    # Render sidebar; get filters + weights + scoring_mode
    filters, weights, scoring_mode = render_sidebar(wl)

    # Auto-refresh
    if filters.get("auto_refresh"):
        interval = filters.get("refresh_interval", 120)
        if time.time() - st.session_state.get("last_fetch_ts", 0) > interval:
            st.cache_data.clear()

    # ── load + score markets ──
    with st.spinner("Fetching active markets from Polymarket…"):
        raw_markets = load_markets()

    st.session_state["last_fetch_ts"] = time.time()

    if not raw_markets:
        st.error(
            "Could not fetch markets from Polymarket.  "
            "Check your network connection or try again in a moment."
        )
        return

    # Apply sentiment bias annotations (mutates in place)
    apply_bias_to_markets(raw_markets)

    # Cross-market analysis (inject inconsistency scores before scoring)
    findings = cma.run_cross_market_analysis(raw_markets)
    cma.inject_inconsistency_scores(raw_markets, findings)
    st.session_state["findings"] = findings

    # Score all markets with selected mode
    scored_markets = score_all(raw_markets, weights, mode=scoring_mode)
    st.session_state["markets"] = scored_markets

    # ── run specialist analyses (conditionally) ──
    arb_results: list[dict] = []
    stale_results: list[dict] = []
    near_expiry_results: list[dict] = []
    buy_low_results: list[dict] = []

    if filters.get("run_arb", True):
        arb_results = scan_arbitrage(scored_markets)

    if filters.get("run_near_expiry", True):
        near_expiry_results = scan_near_expiry(scored_markets)

    if filters.get("run_buy_low", True):
        buy_low_results = find_buy_low_opportunities(scored_markets)

    if filters.get("run_stale_orders", True):
        with st.spinner("Checking stale orders (live asset prices)…"):
            stale_results = get_stale_order_opportunities(scored_markets, max_calls=25)

    # ── last-refresh indicator ──
    ts_str = datetime.now(tz=timezone.utc).strftime("%H:%M:%S UTC")
    mode_label = "Multiplicative" if scoring_mode == "multiplicative" else "Additive"
    st.caption(
        f"Last refreshed: {ts_str} · {len(scored_markets)} markets · "
        f"Scoring: {mode_label} · Preset: {_ss('weights_preset', 'Balanced')}"
    )

    # ── tabs ──
    (tab1, tab2, tab3, tab4,
     tab5, tab6, tab7, tab8, tab9) = st.tabs(
        [
            "📋 Market Scanner",
            "🔍 Opportunity Detail",
            "🔗 Cross-Market",
            "📈 Momentum & Vol",
            "💧 Liquidity",
            "★ Watchlist",
            "⚡ Arbitrage",
            "🕐 Stale Orders",
            "🔄 Repricing & Near-Expiry",
        ]
    )

    with tab1:
        render_market_scanner(scored_markets, filters, wl)
    with tab2:
        render_opportunity_detail(scored_markets, wl)
    with tab3:
        render_cross_market(findings, scored_markets)
    with tab4:
        render_momentum(scored_markets)
    with tab5:
        render_liquidity(scored_markets)
    with tab6:
        render_watchlist(scored_markets, wl)
    with tab7:
        render_arbitrage(arb_results)
    with tab8:
        render_stale_orders(stale_results)
    with tab9:
        render_repricing_trades(buy_low_results, near_expiry_results, scored_markets, pm)

    # Auto-refresh scheduling
    if filters.get("auto_refresh"):
        interval = filters.get("refresh_interval", 120)
        elapsed = time.time() - st.session_state.get("last_fetch_ts", 0)
        remaining = max(0, interval - elapsed)
        st.sidebar.caption(f"Auto-refresh in {remaining:.0f}s")
        time.sleep(min(remaining, 5))
        if remaining <= 5:
            st.rerun()


if __name__ == "__main__":
    main()
