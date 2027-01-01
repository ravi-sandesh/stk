#!/usr/bin/env python3
"""
Live Kite Connect paper-trading bot for the "Mother Candle" Experiment 3 strategy.

Strategy (identical to Experiment3_FullRange_2024_2026.py):
  * 15-minute Nifty 50 AND Bank Nifty spot candles (one position per index).
  * Mother candle = body >= 1.5x avg body of last 8 bars AND body >= 70% of range,
    levels carried forward for up to 50 bars.
  * Entry when a candle CLOSES beyond the active mother-candle high/low and price is
    on the correct side of EMA(50); ATM CE for longs, ATM PE for shorts.
  * Rule 7 : ADX(14) > 35 -> PAPER mode, ADX < 25 -> LIVE mode, one paper win unlocks LIVE.
    Both thresholds are configurable (--adx-heavy / --adx-calm); the expD arm
    runs 45 so the measured ADX 35-45 band still trades.
  * Rule 8 : scale in 50% at +20% premium when entry premium >= Rs.75,
    combined stop moved to breakeven.
  * Rule 9 : no new entry while India VIX is below vix_min (default 10.0).
  * Rule 1 : stop taking entries once the day's realized loss reaches
    max_daily_loss_pct of day-start capital (default 3.5%).
  * Late session: entries whose candle closes at/after 14:00 are skipped
    (measured -5.26R expB exits / -22.63R expC exits on the chain into the
    15:25 square-off). --no-late-entry-block allows them again.
  * Exit  : stop (default -20%, --sl-pct), target (default +40%, --target-pct),
    forced square-off before the close.

Fixes vs the previous draft
  ---------------------------
  1. Real entry point: KiteConnect / KiteTicker wiring + access-token loading.
  2. Correct tick -> 15m candle aggregation (bucket rollover, O(n), no second==0 guess).
  3. Indicator warm-up from historical_data so EMA50 / ADX are valid on the first bar.
  4. Rule 7 PAPER mode actually gates execution and tracks paper wins.
  5. End-of-day square-off (positions never carry overnight).
  6. Margin check, API retries, try/except guards, thread lock around shared state.
  7. Lot size read from the instrument master (Nifty moved 25 -> 75 in late 2024).
  8. UTF-8 log file, ASCII-only console output (Windows cp1252 safe).
  9. Handbook rule 9 - India VIX filter (subscribed as a second WebSocket token).
 10. Handbook rule 1 - daily loss kill switch (realized P&L, resets at day rollover).
 11. Restart safety - SIGTERM/SIGINT square off before exiting, open positions
     are mirrored to <trade log>_positions.json and resumed on startup, and the
     process stops itself at session_end (15:40) instead of relying on systemd
     RuntimeMaxSec, which used to kill it before the 15:25 square-off.

Usage
  -----
    python live_kite_api_paper_trading.py                 # live paper session (Nifty + Bank Nifty)
    python live_kite_api_paper_trading.py --login         # generate today's access token into .env
    python live_kite_api_paper_trading.py --paper-only    # explicit paper mode (already the default; no real orders are ever placed)
    python live_kite_api_paper_trading.py --self-test     # offline signal validation (Nifty 15m CSV)
    python live_kite_api_paper_trading.py --capital 500000 --risk 17500
    python live_kite_api_paper_trading.py --vix-min 12 --require-vix
    python live_kite_api_paper_trading.py --max-daily-loss-pct 3.0
    python live_kite_api_paper_trading.py --debug      # rule-by-rule candle trace

Credentials (first match wins)
  -----------------------------
    * .env next to this script (recommended) - see .env.example:
        KITE_API_KEY=...
        KITE_API_SECRET=...
        KITE_ACCESS_TOKEN=...        # filled by: python live_kite_api_paper_trading.py --login
        KITE_VIX_MIN=10              # optional, rule 9 threshold
        KITE_DAILY_LOSS_PCT=3.5      # optional, rule 1 daily cap (% of day-start capital)
    * real environment variables KITE_API_KEY / KITE_API_SECRET / KITE_ACCESS_TOKEN
    * legacy access_token.txt (JSON {"api_key","api_secret","access_token"} or a bare token)

  .env is listed in .gitignore, so the keys are never committed.

Requires: kiteconnect pandas numpy pandas_ta

Deliberate differences from the backtest
  -----------------------------------------
  * No entry is taken unless at least 15 minutes remain before square-off
    (the backtest's 15:00-candle signals, 22 of 567, would be forced out after
    10 minutes and are skipped).
  * Rule 7 PAPER mode skips signals (matching the Experiment 3 filters that
    excluded ADX > 35 bars). Set skip_signals_in_paper=False to paper-trade
    them, or raise the cap with --adx-heavy (expD runs 45).
  * Positions are always squared off at 15:25; the backtest silently dropped
    trades that had not exited by 15:29.
  * Sizing uses the lot size from the instrument master (Nifty=65, Bank Nifty=30),
    not the hard-coded 25 used in the 2024 backtest.
  * Rule 9 / rule 1 are not in the Experiment 3 backtest (it has no intraday VIX
    feed). The default thresholds were measured on its trade log with
    analyze_vix_daily_loss_impact.py: VIX < 10 removed 17 of 474 trades
    (-5.7% of net profit) and a 3.5% daily cap never triggered.
  * VIX data is fail-OPEN by default: if the VIX token or history is
    unavailable the bot keeps trading with a loud warning. Pass --require-vix
    (or vix_required=True) for fail-CLOSED behaviour.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import queue
import re
import signal
import sys
import threading
import time as time_mod
import urllib.request
import uuid
from shadow_early_exit import ShadowEarlyExitTracker
from constituent_impact import (fetch_constituent_impacts,
                                 format_constituent_impact,
                                 fetch_constituent_breakouts)
from soft_observability import (classify_gex_regime,
                                classify_vol_timing,
                                close_shadow_hedge,
                                compute_basis_arbitrage,
                                compute_confirmation_flags,
                                compute_gap_from_prev_close,
                                compute_hedge_overlay_impact,
                                compute_index_correlation,
                                compute_option_movement,
                                compute_option_positioning,
                                compute_vix1d_proxy,
                                compute_vix_change_pct,
                                compute_volume_ratio,
                                compute_vwap_proxy,
                                compute_whiplash_risk,
                                compute_wick_rejection_ratio,
                                evaluate_basket_hedge,
                                expiry_calendar,
                                fetch_fii_dii_flows,
                                format_basis_arbitrage,
                                format_basket_hedge,
                                format_flows,
                                format_option_positioning,
                                format_shadow_hedge,
                                format_whiplash,
                                mark_shadow_hedge,
                                open_shadow_hedge,
                                rebalance_window)
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, fields as dataclass_fields
from datetime import date, datetime, time as dtime, timedelta
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
# Global indexes (S&P 500, Dow, Nikkei, ...). Imported lazily so the bot still
# runs if yfinance is absent or the network is down - it then fails OPEN and
# trades without a global-index bias.
try:                                # pragma: no cover - optional dependency
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except Exception:                   # yfinance not installed / no network
    yf = None                       # type: ignore[assignment]
    YFINANCE_AVAILABLE = False
import pandas_ta as ta

try:
    from kiteconnect import KiteConnect, KiteTicker
    KITECONNECT_AVAILABLE = True
except ImportError:                     # allows --self-test without the SDK
    KiteConnect = None                  # type: ignore[assignment]
    KiteTicker = None                   # type: ignore[assignment]
    KITECONNECT_AVAILABLE = False


# =====================================================================
# 1. PATHS / CREDENTIALS
# =====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")
TOKEN_FILE = os.path.join(BASE_DIR, "access_token.txt")
LOG_CSV = os.path.join(BASE_DIR, "live_paper_trade_log_exp3.csv")
LOG_FILE = os.path.join(BASE_DIR, "live_paper_trader.log")
SPOT_CSV = os.path.join(BASE_DIR, "NSE_Nifty_50_Index_Minute_data", "NIFTY 50_15minute.csv")

IST = ZoneInfo("Asia/Kolkata")

# Hard bound on every Kite REST call. The SDK's default (None) means a hung
# request never returns; one of those on the ticker thread would silently
# disable stops for the rest of the session.
HTTP_TIMEOUT_SECONDS = 10.0

# Fallback contract specs (only used if the instrument master lacks the fields).
NIFTY_SPOT_TOKEN_FALLBACK = 256265
BANKNIFTY_SPOT_TOKEN_FALLBACK = 260105
SENSEX_SPOT_TOKEN_FALLBACK = 265     # BSE SENSEX index (Kite token 265)
INDIA_VIX_TOKEN_FALLBACK = 264969
FALLBACK_LOT_SIZE = 25
# Contract lot sizes used only when the instrument master omits `lot_size`.
# NIFTY is 65 (was 25), BANKNIFTY 30, SENSEX 20; a single global fallback
# would mis-size two of the three indices.
FALLBACK_LOT_SIZES = {"NIFTY": 65, "BANKNIFTY": 30, "SENSEX": 20}
STRIKE_STEP = 50                    # Nifty strike grid
BANKNIFTY_STRIKE_STEP = 100         # Bank Nifty strike grid
SENSEX_STRIKE_STEP = 100            # BSE SENSEX strike grid
# Soft observability breadcrumb windows (log-only, expE-style).
SOFT_OPTION_POSITIONING_INTERVAL_SECONDS = 900
SOFT_BREADTH_WINDOWS = (3, 5)

# Indices traded live (one position per index, per statergy.txt).
# SENSEX is opt-in (StrategyConfig.enable_sensex / --enable-sensex) because it
# trades on BSE's BFO exchange, not NFO, and has no local backtest data yet.
TRADE_INDICES = ("NIFTY", "BANKNIFTY")
INDEX_DISPLAY = {"NIFTY": "Nifty 50", "BANKNIFTY": "Bank Nifty",
                 "SENSEX": "BSE Sensex"}

# ---------------------------------------------------------------------------
# Global indexes whose trend biases Nifty / Bank Nifty. yfinance tickers; the
# India indices (NIFTY / BANKNIFTY) are already streamed live from Kite, but are
# listed here so their trend appears in the same global-index block for
# side-by-side comparison. Non-Indian indexes are fetched via yfinance (1d close)
# because Kite Connect only carries Indian instruments.
# Weight drives the Nifty movement probability: US markets move global risk
# sentiment most, then Asian (Nikkei / Hang Seng), then European. Crude oil and
# USD/INR carry negative weight (dearer oil / weaker rupee hurt India).
GLOBAL_INDEX_TICKERS = [
    # (display, yfinance ticker, weight in probability)
    ("Nifty 50",       "^NSEI",   0.00),   # live from Kite; listed for comparison only
    ("Bank Nifty",     "^NSEBANK",0.00),   # live from Kite; listed for comparison only
    ("S&P 500",        "^GSPC",   0.25),
    ("Nasdaq",         "^IXIC",   0.20),
    ("Dow Jones",      "^DJI",   0.15),
    ("Nikkei 225",     "^N225",   0.15),
    ("Hang Seng",      "^HSI",    0.10),
    ("FTSE 100",       "^FTSE",   0.05),
    ("DAX",            "^GDAXI",  0.05),
    ("Crude Oil",      "CL=F",   -0.05),
    ("USD / INR",      "INR=X",  -0.05),
]
# How often (seconds) to re-fetch global indexes and re-log the trend. The
# heartbeat runs every second, so this throttles the network calls.
GLOBAL_INDEX_LOG_INTERVAL_SECONDS = 900   # 15 minutes
# Constituent impact (NIFTY 50 / BANKNIFTY breadth + FF-weighted contributors),
# log-only. Refreshed every 5 minutes on its own cadence (independent of the
# 15-minute global-index refresh).
CONSTITUENT_IMPACT_LOG_INTERVAL_SECONDS = 300
# Each whole percent of weighted global move shifts the Nifty probability by
# this many points (clamped 0..100). Baseline 50% = neutral.
GLOBAL_INDEX_PROB_SCALE = 5.0
# Asia-led scheme (Nikkei + Hang Seng): a soft, alternate global read from the
# weight scheme with the best 2y correlation to Nifty next-day returns.
# Logged only; never changes the main bias.
GLOBAL_ASIA_WEIGHTS = {
    "Nikkei 225": 0.60,
    "Hang Seng":  0.40,
}

# ntfy push topic for mobile notifications (default; KITE_NTFY_TOPIC wins).
# Subscribe on your phone: https://ntfy.sh/MOTHERCANDLE_RAVI
NTFY_TOPIC_DEFAULT = "MOTHERCANDLE_RAVI"


def ntfy_topic() -> str:
    """Topic to push to, read at call time so the env file can change it."""
    return (os.environ.get("KITE_NTFY_TOPIC")
            or NTFY_TOPIC_DEFAULT).strip()


NTFY_TITLE = "Mother Candle Bot"


def clean_tag(tag: str) -> str:
    """Experiment label safe for an HTTP header (ASCII letters/digits/_.- only)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "", tag or "")[:24]


def derive_tag(log_csv: str) -> str:
    """Label an instance from its trade-log name, so A/B bots need no extra flag.

    live_paper_trade_log_expA.csv -> "expA"; the default log -> "exp3".
    """
    base = os.path.splitext(os.path.basename(log_csv or ""))[0]
    prefix = "live_paper_trade_log_"
    if base.startswith(prefix) and len(base) > len(prefix):
        base = base[len(prefix):]
    return clean_tag(base)


def ntfy_send(msg: str, tag: str = "", retries: int = 3, sleep: float = 1.0,
              timeout: float = 5.0) -> Optional[Exception]:
    """Blocking ntfy push. Returns None on success, else the last exception.

    The tag goes in the notification Title, so two bots sharing one topic stay
    distinguishable on the phone.
    """
    title = NTFY_TITLE + (f" [{clean_tag(tag)}]" if clean_tag(tag) else "")
    data = msg.encode("utf-8")
    last_exc: Optional[Exception] = None
    attempts = max(1, int(retries))
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(
                f"https://ntfy.sh/{ntfy_topic()}",
                data=data,
                method="POST",
                headers={"Content-Type": "text/plain; charset=utf-8",
                         "Title": title},
            )
            with urllib.request.urlopen(req, timeout=timeout) as _:
                pass
            return None
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
                time_mod.sleep(sleep)
    return last_exc


def alert_auth_failure(tag: str, detail: str = "") -> None:
    """Push ONE blocking alert when the bot exits because of its credentials.

    These paths exit 0 on purpose (no systemd restart loop) before the trader's
    async notifier exists, so without this the phone hears nothing and a missed
    token refresh is only noticed when no trades appear.
    """
    msg = ("[AUTH] Kite access token missing/expired - the bot exited WITHOUT "
           "trading. Run: python live_kite_api_paper_trading.py --login, then "
           "restart the service.")
    if detail:
        msg += f" ({detail[:120]})"
    # This runs on the main thread inside an `except` block in main(), where an
    # exception would skip logging.shutdown() and turn the deliberate exit 0
    # into exit 1 -> the 30s systemd restart loop this path exists to avoid.
    # A failed alert must never change the exit code.
    try:
        err = ntfy_send(msg, tag=tag, retries=2, sleep=1.0, timeout=5.0)
    except Exception as exc:               # pragma: no cover - defensive
        err = exc
    if err is not None:
        logging.warning("Could not push the auth alert: %s", err)


def now_ist() -> datetime:
    """Current IST time as a naive datetime (matches Kite historical_data output)."""
    return datetime.now(IST).replace(tzinfo=None)


def interval_bucket(ts: datetime, interval_seconds: int) -> int:
    """Wall-clock bucket index from midnight, for aligning refreshes to marks."""
    interval = max(1, int(interval_seconds))
    midnight = ts.replace(hour=0, minute=0, second=0, microsecond=0)
    return int((ts - midnight).total_seconds() // interval)


def zerodha_friction_components(qty_lots: int, lot_size: int,
                                entry_premium: float, exit_premium: float,
                                orders: int = 2) -> dict:
    """Zerodha options charge breakdown for one round trip.

    `orders` is the number of executed orders: 2 for a buy+exit, 3 for a
    scaled trade (entry, add, exit). Brokerage is Rs.20 per executed order
    (flat), so callers pass `orders` explicitly; turnover-based components
    (STT, txn, stamp, SEBI) stay exact per leg.

    STT on sold option premium: 0.15% from 1 Apr 2026 (0.125% was the old
    exercised-option rate). NSE options transaction charge ~0.03553% of
    premium; BSE differs, so revisit this before enabling SENSEX.
    """
    qty = qty_lots * lot_size
    buy_turnover = qty * entry_premium
    sell_turnover = qty * exit_premium
    total_turnover = buy_turnover + sell_turnover

    brokerage = 20.0 * orders
    stt = sell_turnover * 0.0015
    exchange_txn = total_turnover * 0.0003553
    stamp_duty = buy_turnover * 0.00003
    sebi_charges = total_turnover * 0.000001
    gst = 0.18 * (brokerage + exchange_txn + sebi_charges)

    return {"brokerage": brokerage, "stt": stt, "exchange_txn": exchange_txn,
            "stamp_duty": stamp_duty, "sebi_charges": sebi_charges, "gst": gst}


def calculate_zerodha_friction(qty_lots: int, lot_size: int,
                               entry_premium: float, exit_premium: float,
                               orders: int = 2) -> float:
    """Total Zerodha round-trip charges (sum of the components)."""
    return float(sum(zerodha_friction_components(
        qty_lots, lot_size, entry_premium, exit_premium, orders).values()))


def _short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def file_hash(path: str, n: int = 12) -> str:
    """Short hash of a file's bytes - the code version stamped into trades."""
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:n]
    except Exception:
        return "unknown"


# Hash of THIS file, computed once at import. Every trade row carries it, so
# a ledger written before a code change is never confused with one after.
CODE_VERSION = file_hash(os.path.abspath(__file__))


def config_hash(cfg) -> str:
    """Short stable hash of the strategy config (identifies the rule set)."""
    try:
        payload = {f.name: getattr(cfg, f.name) for f in dataclass_fields(cfg)}
        return _short_hash(repr(sorted(payload.items())))
    except Exception:
        return "unknown"


# Fixed schemas for the two high-frequency append-only logs. These use the csv
# module (not pandas) because they are written from the ticker thread and can
# grow to thousands of rows: a full pd.read_csv per append would be wasteful.
PATH_CSV_COLUMNS = ["trade_id", "signal_id", "tag", "index", "ts", "premium",
                    "spot", "lots", "scaled"]
OHLC_CSV_COLUMNS = ["index", "bar_start", "open", "high", "low", "close",
                    "volume", "live_high", "live_low", "d_high", "d_low"]


# =====================================================================
# 2. CONFIG
# =====================================================================
@dataclass
class StrategyConfig:
    initial_capital: float = 500000.0
    # Rupee risk per trade (1R) = 1.75% of Rs.5L. Two full stops now fit inside
    # the 3.5% daily cap, so one whipsaw no longer ends the session (on
    # 2026-11-23 a single stop hit rule 1 and blocked a winning re-entry).
    max_risk_per_trade: float = 8750.0
    # Bank Nifty trades monthly expiries only (no weeklies), so the >= 3 DTE
    # floor picks the next monthly (~30 DTE), whose ATM premium is ~Rs.1,500
    # instead of ~Rs.500 near expiry. With lot 30 and a 20% stop, 1 lot risks
    # 6 x premium = ~Rs.9,000, above the Nifty budget. 9,100 buys 1 lot at up to
    # Rs.1,516 (26-Nov premiums were Rs.1,458.50-1,504.65). The 3.5% daily cap
    # is measured on the current day-start capital, so a Nifty stop + a Bank
    # Nifty stop (17,850) fits from the second session on (cap >= 17,907).
    # Set equal to max_risk_per_trade to disable. See risk_for_index().
    max_risk_per_trade_banknifty: float = 9100.0

    # SENSEX is OFF by default. Its options trade on BSE's BFO exchange (a
    # separate instrument master and spot feed), and there is no local SENSEX
    # backtest data yet, so enabling it would trade unmeasured. This is
    # plumbing only until it has been measured. Enable with --enable-sensex or
    # KITE_ENABLE_SENSEX=1. The risk budget is a placeholder until measured.
    enable_sensex: bool = False
    max_risk_per_trade_sensex: float = 9100.0

    fallback_lot_size: int = FALLBACK_LOT_SIZE

    sl_pct: float = 0.20                   # stop, as a fraction of premium
    target_pct: float = 0.40               # target, as a fraction of premium
    scale_trigger_pct: float = 0.20        # scale at +20%
    min_premium_for_scale: float = 75.0
    # Fraction of the entry size added on the scale-in, FLOORED to whole lots
    # (q2 = int(q1 * ratio), never more than this fraction). A 1-lot trade adds
    # 0 and does not scale - half a lot is not tradable. The old max(1, round)
    # doubled 1-lot trades because round(0.5) == 0 in Python.
    scale_qty_ratio: float = 0.5

    # Where the stop goes after the scale-in. 0.0 = the lot-weighted combined
    # breakeven (no profit locked). 0.5 = lock half the distance between the
    # entry fill and the scale fill. Measured on 545 Nifty / 546 Bank Nifty
    # signals: 0.5 gave 0.15R vs 0.13R expectancy on Nifty (0.07R vs 0.06R on
    # Bank Nifty) and never books a loss on a scaled trade.
    scale_lock_pct: float = 0.5

    # Entry gate: skip when the ATM premium is below this multiple of the
    # index ATR(14). A stop of `sl_pct` of premium is only
    # ~0.4 x premium wide in spot
    # points, so a cheap short-dated option puts the stop inside the bar's own
    # range: 2026-11-23 entered at 73.20 with ATR 69 (stop 0.42 ATR) and was
    # stopped in 8 minutes. premium >= 2 x ATR keeps the stop at >= ~0.8 ATR,
    # where the measured stop rate falls from 69% to ~47%. Raised to 2.5 on
    # 13 Dec 2026: on the 373-trade chain set the 2.0-2.5 band was 19 trades
    # worth -4.68R, negative in both time halves (analyze_loss_patterns.py);
    # no live trade had fallen in the band (minimum live premium/ATR 2.70).
    # 0 = off.
    min_premium_atr_mult: float = 2.5

    # Expiry floor: buy the nearest expiry with at least this many days left.
    # 57% of the measured signals landed on an expiry with 0-2 days left, where
    # a `sl_pct` premium stop sits inside the bar's own noise. On the 129 signals
    # where the floor changes the contract (2024-10 .. 2026-03, gate ON) the
    # stop rate fell 52.7% -> 20.9% and mean R went -0.109 -> +0.094
    # (delta +0.203R, 95% CI -0.024 .. +0.430, t=1.75). Target rate also fell
    # 18.6% -> 7.8%: the rule trades fewer small losses for fewer big wins.
    # 0 = keep the nearest expiry (old behaviour). See analyze_dte_rule.py.
    min_days_to_expiry: int = 3

    # Entry filter: skip a breakout whose candle body is below this multiple of
    # the prior 8-bar average body. Weak breakout candles fail more often. On
    # the 530 real-chain trades (2024-10..2026-03, dte>=3, premium gate ON) the
    # filter removed 62 winners (+54.6R) and 95 losers (-69.0R), lifting total
    # P&L from -3.99R to +10.41R and cutting days <= -2R from 38 to 21. 0 = off.
    # See analyze_body_time4.py.
    min_breakout_body_mult: float = 0.6

    # Experimental regime-aware breakout body threshold (expD test arm).
    # When enabled, min_breakout_body_mult is adjusted per signal from the
    # soft regime inputs already computed at candle close:
    #   -step when whiplash_level == LOW
    #   -step when realized_vs_implied_ratio > 1.0
    #   +step when whiplash_level in (ELEVATED, HIGH)
    #   +step when |breadth_gap_pct| >= 10
    # Missing inputs leave the base threshold unchanged (fail-open to base).
    # The effective threshold and adjustments are logged to signals.csv.
    body_min_adaptive: bool = False
    body_min_adj_step: float = 0.2
    body_min_min: float = 0.2
    body_min_max: float = 1.4

    # Volume confirmation: require the breakout candle's volume to be at least
    # `volume_confirm_mult` x the prior `volume_lookback`-bar average volume.
    # The spot index publishes volume=0 on Kite, so the rule uses the front-month
    # index futures contract's volume (fetched at warm-up and archived per bar).
    # 0 = off.
    volume_confirm_mult: float = 0.0
    volume_lookback: int = 20

    # Failed-breakout exit: when spot re-enters the mother candle for
    # `mc_confirm_samples` consecutive samples, exit the trade. This is the
    # standard "structural invalidation" exit for a breakout that fails.
    mc_reentry_exit: bool = False
    mc_confirm_samples: int = 2

    # Stagnation time stop: for an unscaled trade that has not reached +1R
    # (entry premium + one stop-distance) within `stagnation_minutes`, exit.
    # Options bleed theta/IV while waiting, so a non-moving breakout is closed.
    stagnation_stop: bool = False
    stagnation_minutes: int = 45
    stagnation_mult_r: float = 1.0

    # Slippage in premium points per side (0.0 = off). The bot has no resting
    # stop order, so every fill is a market order against the live book: buys
    # fill above the mark and sells fill below it. Applied to entry, scale-in
    # and exit so paper P&L matches what a real order would have booked.
    slippage_points: float = 0.0

    trade_start: dtime = dtime(9, 30)      # first allowed entry
    trade_end: dtime = dtime(15, 15)       # last allowed entry
    # Late-session bleed: entries whose candle CLOSES at/after this time are
    # skipped. The 15:25 square-off truncates the upside (a 3+ DTE ATM option
    # rarely reaches the +20% scale trigger in the last hour) while the full
    # 1R downside stays. Measured 14 Dec 2026 at live filters
    # (analyze_late_cutoff.py): closes >=14:00 were 111 chain trades worth
    # -5.26R under expB exits and -22.63R under expC exits, negative in both
    # time halves; blocking lifted the chain totals to +13.98R / +4.48R and
    # beat half-sizing (+11.35R / -6.84R). Live agreed (5 trades, -Rs.10,102).
    # None = off (--no-late-entry-block / KITE_LATE_ENTRY_BLOCK=0).
    late_entry_block_from: Optional[dtime] = dtime(14, 0)
    # Shadow early-exit tracking (log-only, never modifies live exits).
    # Replays every open-trade tick through four hypothetical exits
    # (MC re-entry on tick / on 1-minute close, -6% SL, 30-min underwater
    # time-stop) and appends sh_* columns to the trade ledger. OFF by
    # default; enabled on expD via --shadow-tracking / KITE_SHADOW_TRACKING.
    shadow_tracking: bool = False
    # Shadow tracking parameters (log-only, expD only when enabled).
    shadow_atr_trigger_k: float = 1.0        # ATR-normalized scale: k x ATR
    shadow_premium_atr_cap: float = 7.0      # premium_atr upper ceiling
    shadow_body_ratio_hi: float = 0.70       # raised body filter threshold
    shadow_break_atr_hi: float = 0.50        # raised break_atr threshold
    shadow_daily_cap: int = 3                # max entries per arm per day
    square_off: dtime = dtime(15, 25)      # forced exit
    market_close: dtime = dtime(15, 35)
    # Wall-clock stop for the process itself. systemd used to kill the bot with
    # RuntimeMaxSec, measured from whenever the service started; a pre-market
    # token refresh at 08:38 therefore killed it at 15:08, 17 minutes before the
    # square-off, and the restart forgot the two open positions. The bot now
    # exits cleanly on its own after the square-off, so RuntimeMaxSec is only a
    # backstop (see deploy/mothercandle.service).
    session_end: dtime = dtime(15, 40)

    adx_heavy: float = 35.0
    adx_calm: float = 25.0
    # Experiment 3 (the validated backtest) simply skips signals while ADX > 35.
    # Set False to paper-trade them instead and unlock LIVE after one paper win.
    skip_signals_in_paper: bool = True

    # Soft observability (log-only, never gates entries/exits). expE runs with
    # this ON; expC/expD can opt in via --soft-observability.
    soft_observability: bool = False
    option_positioning_strikes: int = 10

    # Failed-gap -> mother-bar shadow arms (expD only, paper-only, log-only,
    # never gate expD entries/exits/risk). Separate virtual ledgers.
    #
    # SHORT arm (--failed-gap-shadow): index gaps up >= fg_gap_min_pct, a 15m
    # bar closes below the day open (failure), then the first 15m close below
    # the 09:30 mother-bar low triggers a short at the next bar open; stop is
    # the highest high from 09:15 through the signal bar (morning high so far);
    # hold to session close or stop. One short per index per day.
    #
    # LONG arm (--failed-gap-down-shadow): index gaps down >= fg_gap_min_pct
    # (absolute), a 15m bar closes above the day open (failure), then the first
    # 15m close above the 09:30 mother-bar high triggers a long at the next bar
    # open; stop is the lowest low from 09:15 through the signal bar (morning
    # low so far); hold to session close or stop. One long per index per day.
    #
    # Both arms: no EMA50 gate, no soft-signal gate, no expiry-day block. Soft
    # signals are logged only.
    failed_gap_shadow: bool = False
    failed_gap_down_shadow: bool = False
    fg_gap_min_pct: float = 0.10          # minimum absolute gap percent
    fg_last_signal_time: dtime = dtime(13, 0)  # no new signals at/after (13:00 beats 14:00 in backtest: +5.15R vs +3.67R, 2024)
    # Shadow option REST quote budget (seconds). Prefetched outside the
    # ticker lock with one attempt; a slow/hung quote fails open as no_ltp.
    fg_quote_wait_seconds: float = 1.0

    # Handbook rule 9: stay out when India VIX is extremely low.
    # VIX < 10 occurred on 3.6% of sessions in Sep-2024..Mar-2026 and the filter
    # removed 17 of 474 trades (-5.7% of net profit). Raise to 11-12 to be stricter
    # (see analyze_vix_daily_loss_impact.py for the full trade-off table).
    vix_filter: bool = True
    vix_min: float = 10.0
    vix_required: bool = False          # True = block entries if VIX data is missing

    # Global-index trend bias (logged to daily.csv and the main log). Fetches
    # S&P 500, Dow, Nasdaq, Nikkei, ... via yfinance and combines their 1-day
    # change into a Nifty movement probability. OFF by default; enable with
    # --global-index-trend or KITE_GLOBAL_INDEX_TREND=1.
    global_index_trend: bool = False
    # Seconds between global-index re-fetches (default 900 = 15 min).
    global_index_log_interval_seconds: int = GLOBAL_INDEX_LOG_INTERVAL_SECONDS

    # Constituent breadth / impact snapshot for NIFTY 50 / BANKNIFTY
    # (log-only, fail-open). Uses cached FF weights and the bot's Kite quote
    # session; logs the top FF-weighted contributors/detractors each refresh.
    # OFF by default; enable with --constituent-impact or
    # KITE_CONSTITUENT_IMPACT=1.
    constituent_impact: bool = False
    # Seconds between constituent-impact re-fetches (default 300 = 5 min).
    constituent_impact_interval_seconds: int = CONSTITUENT_IMPACT_LOG_INTERVAL_SECONDS

    # Handbook rule 1: maximum daily loss 3-4% of capital, then stop for the day.
    # 3.5% never triggered in the 474-trade backtest (worst day was -3.13% of
    # starting capital), so it acts as a pure kill switch.
    daily_loss_limit: bool = True
    max_daily_loss_pct: float = 0.035
    # Rule 1, enforcement. The limit is checked on PORTFOLIO mark-to-market
    # equity (every open position), not on realised P&L, and a breach flattens
    # the book. Realised-only checking let expC carry a 9.2% open drawdown on
    # 3 Dec 2026 without tripping its 3.5% limit.
    flatten_on_halt: bool = True

    # Post-scale ratchet. Once the +scale_trigger_pct add has filled, trail the
    # stop at this fraction of the peak gain:
    #     stop = max(stop, mfe - pct * (mfe - entry))
    # 0 keeps the fixed scale_lock_pct stop. 0.30 measured on 3 Dec 2026 paths:
    # net Rs.40,786 vs Rs.13,005 and max MTM drawdown 3.42% vs 9.17%.
    trail_giveback_pct: float = 0.30

    # Arm the lock + ratchet at the +scale_trigger_pct crossing even when no
    # lots are added (int(q1 x 0.5) floors to 0 on a 1-lot trade, or the add
    # is margin-blocked). Before this, whether a position trailed depended on
    # its integer lot count: expB's whole Bank Nifty book (1 lot by design)
    # ran a fixed stop while its Nifty book trailed. Measured on the 7 expB
    # Bank Nifty paths: -3,935 as run -> +4,972 armed (one trade is +7,926 of
    # the +7,688). False restores the old behaviour exactly.
    arm_trail_without_add: bool = True

    warmup_days: int = 20
    min_candles: int = 60
    quote_retries: int = 3
    quote_retry_sleep: float = 1.0
    # A candle is emitted only when the NEXT bucket's first tick arrives. After a
    # feed gap the 10:00 candle can close at 10:31; entering then pays the
    # current (10:31) premium on a 15-min-old signal, with the stop/target sized
    # off that inflated price. Skip a signal whose candle closed more than this
    # many seconds ago. 0 disables the guard.
    max_candle_lag_seconds: float = 60.0
    # If an open position's option feed goes quiet (no tick) for this long, the
    # heartbeat prices it over REST and runs the stop/target/scale logic, so a
    # dead option subscription cannot leave a position with no stop until the
    # 15:25 square-off. 0 disables the fallback.
    option_feed_stale_seconds: float = 20.0
    # If the SPOT feed goes silent (no tick) for this long while the socket still
    # reports connected, force a WebSocket reconnect: a silently dead-but-open
    # socket (observed 24 Nov: connected, zero ticks all day) otherwise produces
    # no candles and no signals until the 15:25 square-off, with only a log line.
    # The library reconnects on its own (we send a close frame, not stop_retry).
    # 0 disables the watchdog.
    spot_feed_reconnect_seconds: float = 300.0
    # Cap forced reconnects per day (a market holiday with zero ticks would
    # otherwise force one every spot_feed_reconnect_seconds; the timers fire
    # Mon-Fri). Reset in _roll_day_if_needed; one alert when the cap is hit.
    spot_feed_reconnect_max_per_day: int = 3
    # Live bars are built from LTP ticks (~1/sec); warm-up and backtest bars are
    # exchange OHLC. A tick-sampled high/low slightly understates the range, which
    # can flip the mother-candle 70%/1.5x tests and shift the stored level. The
    # heartbeat reconciles each just-closed bar against the exchange OHLC and
    # logs the drift. reconcile_live_bars also REPLACES the live bar with the
    # exchange OHLC so later indicators use true data (default off = log only,
    # no behaviour change).
    #
    # reconcile_before_signal is different and is ON: it replaces the bar BEFORE
    # that bar's signal is evaluated, so the decision is taken on the exchange's
    # bar, exactly like the backtest and --self-test. The tick-sampled close is
    # just the last tick before the boundary, and one index point is ~1.5pp of a
    # 15m bar's body/range ratio. On 11 Dec 2026 the two arms sampled 25712.7
    # (expB) and 25711.2 (expC) for the same 09:30 NIFTY close - exchange
    # 25714.60. That is 70.2% vs 67.9% of range against a 70% threshold, so expB
    # saw a mother candle and took a breakout that expC never saw. Same input,
    # different strategy, decided by tick arrival.
    #
    # The fetch runs on a helper thread and is awaited for at most
    # reconcile_wait_seconds, so a slow or hung REST call cannot stall the
    # ticker thread (the only path that enforces stops). A miss is fail-open: the
    # live bar is traded and the heartbeat still archives the exchange bar.
    reconcile_before_signal: bool = True
    reconcile_wait_seconds: float = 2.5
    reconcile_drift_log: bool = True
    reconcile_live_bars: bool = False
    margin_check: bool = True
    strict_margin: bool = False            # abort entry if the margin API fails
    # This bot never places real orders, so the entry check uses the simulated
    # capital from --capital by default. Set True to gate entries on the real
    # Kite cash balance instead (only useful if real orders are ever wired up).
    margin_from_broker: bool = False

    # Detailed per-candle rule trace (--debug). Logs every gate and why a
    # signal was taken or rejected. Does not change any trading behaviour.
    debug_signals: bool = False

    # Strike selection: never take a contract more than this many strike steps
    # from ATM. A thin chain can otherwise leave a far-OTM strike (no bid) as
    # the nearest listed one, which used to be accepted with only a warning.
    # 4 steps = 200 NIFTY points / 400 BANKNIFTY-SENSEX points. Deliberately
    # more than one step: a one-step limit rejects a normal chain that has a
    # listing gap around ATM, silently turning signals into no-ops.
    max_strike_distance_steps: int = 4

    # ntfy push retries. A single 5s attempt with a bare `except: pass` lost
    # every alert during a network blip, with no trace in the log.
    notify_retries: int = 3
    notify_retry_sleep: float = 1.0
    # How long stop() waits for queued pushes to flush before exiting anyway.
    notify_flush_seconds: float = 8.0
    # Bound on the pending-push queue, so a dead worker cannot grow it forever.
    notify_queue_max: int = 100

    # Warm-up history fetch. Kite caps historical_data at 3 requests/second per
    # API key, and two bots started in the same second (the A/B timers) can trip
    # it. A failed warm-up used to be logged once and never retried, which left
    # the bot with no indicators (and only a DEBUG line saying so) for ~2
    # sessions. Linear back-off: warmup_retry_sleep, 2x, 3x ...
    warmup_retries: int = 4
    warmup_retry_sleep: float = 2.0

    # Per-trade report: a plain-text file with one block per closed trade
    # explaining the entry (why this option, the stop, the target), the exit
    # (what triggered it) and whether the target was met. Written in addition to
    # the CSV row. Disable with --no-trade-report or KITE_TRADE_REPORT=0.
    trade_report: bool = True

    # Premium path sampling (Tier 3). While a position is open, write one row
    # per interval to <log-csv>_path.csv (trade_id, time, premium, spot). This
    # is what lets a stop/target/trailing rule be replayed on the same entries
    # without new trades. 0 disables it. 30s over a 6h session is ~720 rows.
    path_sample_seconds: float = 30.0
    # Refresh daily.csv every N seconds from the heartbeat, so the day row is
    # trustworthy intraday and survives a crash instead of only being written
    # at session end. 0 disables the periodic refresh.
    daily_csv_refresh_seconds: float = 300.0
    # Manual event-day marker (budget day, RBI policy, expiry-day chaos, ...).
    # Stamped onto every trade and the daily row so those sessions can be
    # filtered out of an analysis instead of trusted equally. Set by hand with
    # --event-day / KITE_EVENT_DAY.
    event_day: bool = False
    event_label: str = ""


# =====================================================================
# 3. LOGGING
# =====================================================================
def setup_logging(log_file: str = LOG_FILE, verbose: bool = False) -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    logging.getLogger("kiteconnect").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


# =====================================================================
# 4. INDICATORS + SIGNAL LOGIC (shared by live loop and self-test)
# =====================================================================
def _body_pct(open_: float, high: float, low: float, close: float) -> float:
    """Body as a percent of range, or NaN for a zero-range bar.

    The mother-candle test compares this against 70%, so it is the number to
    log whenever a live bar is replaced by the exchange bar.
    """
    try:
        rng = float(high) - float(low)
    except (TypeError, ValueError):
        return float("nan")
    if not rng or not np.isfinite(rng):
        return float("nan")
    return 100.0 * abs(float(close) - float(open_)) / rng


def _valid_option_price(value) -> Optional[float]:
    """Return a finite, positive option price, else None.

    MODE_FULL depth payloads can briefly carry 0/NaN/stale prices; treating
    them as real fills produced zero-premium entries and Rs.0.01 exits.
    """
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(price) or price <= 0:
        return None
    return price


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add mother-candle, EMA50 trend and ADX columns to an OHLC dataframe."""
    out = df.copy()
    out["body"] = (out["close"] - out["open"]).abs()
    out["length"] = out["high"] - out["low"]
    out["avg_body_8"] = out["body"].rolling(window=8).mean().shift(1)
    out["is_mc"] = (out["body"] >= 1.5 * out["avg_body_8"]) & \
                   (out["body"] >= 0.70 * out["length"])

    out["mc_high"] = np.where(out["is_mc"], out["high"], np.nan)
    out["mc_low"] = np.where(out["is_mc"], out["low"], np.nan)
    out["active_mc_high"] = out["mc_high"].ffill(limit=50)
    out["active_mc_low"] = out["mc_low"].ffill(limit=50)

    out["ema_50"] = out["close"].ewm(span=50, adjust=False).mean()
    out["trend"] = np.where(out["close"] > out["ema_50"], "UP", "DOWN")

    try:
        adx = ta.adx(high=out["high"], low=out["low"], close=out["close"], length=14)
        out["ADX_14"] = adx["ADX_14"] if adx is not None and "ADX_14" in adx else np.nan
    except Exception:                                    # pragma: no cover - defensive
        out["ADX_14"] = np.nan

    # ATR(14) sizes the "is the stop inside the noise?" entry gate.
    try:
        atr = ta.atr(high=out["high"], low=out["low"], close=out["close"], length=14)
        out["ATR_14"] = atr.values if atr is not None else np.nan
    except Exception:                                    # pragma: no cover - defensive
        out["ATR_14"] = np.nan
    return out


def detect_signal(curr: pd.Series, prev: pd.Series) -> tuple[Optional[str], Optional[str]]:
    """Mother-candle breakout on a CLOSED candle. Returns (side, option_type)."""
    mc_high = curr.get("active_mc_high")
    mc_low = curr.get("active_mc_low")
    if pd.isna(mc_high) or pd.isna(mc_low):
        return None, None

    prev_mc_high = prev.get("active_mc_high")
    prev_mc_low = prev.get("active_mc_low")

    close = float(curr["close"])
    prev_close = float(prev["close"])

    if (not pd.isna(prev_mc_high)
            and close > mc_high
            and prev_close <= prev_mc_high
            and curr.get("trend") == "UP"):
        return "LONG", "CE"

    if (not pd.isna(prev_mc_low)
            and close < mc_low
            and prev_close >= prev_mc_low
            and curr.get("trend") == "DOWN"):
        return "SHORT", "PE"

    return None, None


def breakout_body_ratio(curr: pd.Series) -> float:
    """Breakout candle body as a multiple of the prior 8-bar average body.

    Returns NaN when the average is unavailable. The live entry filter treats
    NaN as a failure (skip), matching the measured backtest.
    """
    body = curr.get("body")
    avg8 = curr.get("avg_body_8")
    if body is None or avg8 is None or pd.isna(body) or pd.isna(avg8):
        return float("nan")
    avg8 = float(avg8)
    if avg8 <= 0:
        return float("nan")
    return float(body) / avg8


def adaptive_body_threshold(base: float, *, whiplash_level=None,
                            realized_vs_implied=None, breadth_gap_pct=None,
                            step: float = 0.2, min_mult: float = 0.2,
                            max_mult: float = 1.4) -> Tuple[float, list]:
    """Regime-aware breakout-body threshold for the experimental arm.

    Pure and fail-open to `base`: an adjustment is applied only when its
    regime input is present. Returns (effective_multiplier, reasons) where
    `reasons` are short strings logged for offline evaluation.
    """
    try:
        base_f = float(base)
    except (TypeError, ValueError):
        return 0.0, []
    if not np.isfinite(base_f) or base_f <= 0:
        return 0.0, []

    eff = base_f
    reasons = []
    lvl = str(whiplash_level or "").strip().upper()
    if lvl == "LOW":
        eff -= step
        reasons.append(f"whiplash_LOW({-step:+.2f})")
    elif lvl in ("ELEVATED", "HIGH"):
        eff += step
        reasons.append(f"whiplash_{lvl}({step:+.2f})")

    try:
        rvi = float(realized_vs_implied)
    except (TypeError, ValueError):
        rvi = None
    if rvi is not None and np.isfinite(rvi) and rvi > 1.0:
        eff -= step
        reasons.append(f"realized_gt_implied({-step:+.2f})")

    try:
        gap = float(breadth_gap_pct)
    except (TypeError, ValueError):
        gap = None
    if gap is not None and np.isfinite(gap) and abs(gap) >= 10.0:
        eff += step
        reasons.append(f"breadth_gap{abs(gap):.1f}pp({step:+.2f})")

    eff = max(float(min_mult), min(float(max_mult), round(eff, 4)))
    return eff, reasons


def signal_quality_class(side: str, *, whiplash_level=None,
                         realized_vs_implied=None, breadth_divergence=None,
                         breadth_gap_pct=None, pcr_oi=None, gex_regime=None,
                         option_straddle_pct=None, arb_basis_direction=None,
                         option_flow_bias=None, adx=None) -> Tuple[str, float, list]:
    """Classify a signal's probability-of-profit direction from soft signals.

    Returns (label, score, reasons) where:
      label   = "POSITIVE" (high POP), "NEGATIVE" (low POP), or "NEUTRAL"
      score   = net bullish (+) / bearish (-) soft-signal score
      reasons = short strings logged for offline evaluation

    Convention (LONG side): bearish soft reads lower POP, bullish reads raise it.
    SHORT side inverts every read. Missing inputs are treated as neutral (0).
    """
    try:
        side_up = str(side or "").strip().upper()
    except AttributeError:
        side_up = ""
    if side_up not in ("LONG", "SHORT"):
        return "NEUTRAL", 0.0, []

    # Each rule contributes +1 (bullish for LONG) or -1 (bearish for LONG).
    # Missing inputs contribute 0.
    score = 0.0
    reasons = []

    def _add(condition: bool, bullish: bool, tag: str) -> None:
        nonlocal score
        if not condition:
            return
        score += 1.0 if bullish else -1.0
        reasons.append(tag)

    lvl = str(whiplash_level or "").strip().upper()
    # Whiplash: LOW = trending (good for breakouts), ELEVATED/HIGH = choppy.
    _add(lvl == "LOW", True, "whiplash_LOW(+bullish)")
    _add(lvl in ("ELEVATED", "HIGH"), False, f"whiplash_{lvl}(-bearish)")

    # Realized vs implied: >1 = vol realizing (breakouts follow through),
    # <0.5 = theta decay (long premium bleeds).
    try:
        rvi = float(realized_vs_implied)
        rvi_ok = np.isfinite(rvi)
    except (TypeError, ValueError):
        rvi_ok = False
        rvi = None
    _add(rvi_ok and rvi > 1.0, True, "realized_gt_implied(+bullish)")
    _add(rvi_ok and rvi < 0.5, False, "realized_lt_implied(-bearish)")

    # Breadth divergence: index_up_breadth_weak = narrow participation (bad for longs).
    _add(breadth_divergence == "aligned_up", True, "breadth_aligned_up(+bullish)")
    _add(breadth_divergence == "index_up_breadth_weak", False,
         "breadth_index_up_weak(-bearish)")
    try:
        gap = float(breadth_gap_pct)
        gap_ok = np.isfinite(gap)
    except (TypeError, ValueError):
        gap_ok = False
        gap = None
    _add(gap_ok and gap >= -5.0, True, "breadth_gap_not_weak(+bullish)")
    _add(gap_ok and gap <= -10.0, False, "breadth_gap_weak(-bearish)")

    # PCR: >1 = put skew (bearish for longs), <1 = call skew (bullish).
    try:
        pcr = float(pcr_oi)
        pcr_ok = np.isfinite(pcr)
    except (TypeError, ValueError):
        pcr_ok = False
        pcr = None
    _add(pcr_ok and pcr < 1.0, True, "pcr_call_skew(+bullish)")
    _add(pcr_ok and pcr > 1.0, False, "pcr_put_skew(-bearish)")

    # GEX regime: positive = dealers support breakouts, negative = dampen them.
    g = str(gex_regime or "").strip().lower()
    _add(g == "positive", True, "gex_positive(+bullish)")
    _add(g == "negative", False, "gex_negative(-bearish)")

    # Straddle pct: <1% = low IV theta headwind for long premium (bearish).
    try:
        sp = float(option_straddle_pct)
        sp_ok = np.isfinite(sp)
    except (TypeError, ValueError):
        sp_ok = False
        sp = None
    _add(sp_ok and sp >= 1.0, True, "straddle_iv_adequate(+bullish)")
    _add(sp_ok and sp < 1.0, False, "straddle_low_iv(-bearish)")

    # Arb basis: index_rich = distortion vs futures basket (caution).
    abd = str(arb_basis_direction or "").strip().lower()
    _add(abd != "index_rich" and abd != "", True, "basis_not_index_rich(+bullish)")
    _add(abd == "index_rich", False, "basis_index_rich(-bearish)")

    # Option flow bias.
    ofb = str(option_flow_bias or "").strip().lower()
    _add(ofb == "bullish", True, "flow_bullish(+bullish)")
    _add(ofb == "bearish", False, "flow_bearish(-bearish)")

    # ADX trend strength.
    try:
        adx_v = float(adx)
        adx_ok = np.isfinite(adx_v)
    except (TypeError, ValueError):
        adx_ok = False
        adx_v = None
    _add(adx_ok and adx_v > 25.0, True, "adx_trending(+bullish)")
    _add(adx_ok and adx_v < 20.0, False, "adx_choppy(-bearish)")

    # Invert for SHORT side.
    if side_up == "SHORT":
        score = -score
        reasons = [r.replace("(+bullish)", "(-bearish-for-short)")
                   .replace("(-bearish)", "(+bullish-for-short)") for r in reasons]

    label = "NEUTRAL"
    if score >= 1.0:
        label = "POSITIVE"
    elif score <= -1.0:
        label = "NEGATIVE"

    return label, round(score, 2), reasons


def strike_step_for(index: str) -> int:
    """Strike grid for one index (NIFTY 50, BANKNIFTY/SENSEX 100)."""
    if index == "BANKNIFTY":
        return BANKNIFTY_STRIKE_STEP
    if index == "SENSEX":
        return SENSEX_STRIKE_STEP
    return STRIKE_STEP


def option_exchange(index: str) -> str:
    """Exchange an index's options trade on (SENSEX -> BFO, others -> NFO)."""
    return "BFO" if index == "SENSEX" else "NFO"


def fallback_lot_size_for(index: str, configured: int = FALLBACK_LOT_SIZE) -> int:
    """Lot size to use when the instrument master omits it (per index)."""
    return int(FALLBACK_LOT_SIZES.get(index, configured))


def risk_for_index(index: str, cfg: StrategyConfig) -> float:
    """Rupee risk budget (1R) for one trade on `index`.

    Bank Nifty and SENSEX can carry their own budget because their monthly-only
    expiries make the premium (and therefore 1 lot's 20% stop) larger than
    Nifty's.
    """
    if index == "BANKNIFTY":
        return float(cfg.max_risk_per_trade_banknifty)
    if index == "SENSEX":
        return float(cfg.max_risk_per_trade_sensex)
    return float(cfg.max_risk_per_trade)


def explain_no_signal(curr: pd.Series, prev: pd.Series) -> str:
    """Human-readable reason detect_signal() returned nothing (used by --debug)."""
    mc_high = curr.get("active_mc_high")
    mc_low = curr.get("active_mc_low")
    if pd.isna(mc_high) or pd.isna(mc_low):
        return "no active mother candle (none yet, or older than 50 bars)"

    close = float(curr["close"])
    prev_close = float(prev["close"])
    prev_high = prev.get("active_mc_high")
    prev_low = prev.get("active_mc_low")
    trend = curr.get("trend")
    ema = curr.get("ema_50")
    ema_txt = f"{float(ema):.1f}" if ema is not None and not pd.isna(ema) else "n/a"

    long_break = close > float(mc_high)
    long_fresh = (not pd.isna(prev_high)) and prev_close <= float(prev_high)
    short_break = close < float(mc_low)
    short_fresh = (not pd.isna(prev_low)) and prev_close >= float(prev_low)

    if long_break and long_fresh and trend != "UP":
        return (f"long breakout close {close:.1f} > MC high {float(mc_high):.1f}, "
                f"but trend {trend} != UP (EMA50 {ema_txt})")
    if short_break and short_fresh and trend != "DOWN":
        return (f"short breakout close {close:.1f} < MC low {float(mc_low):.1f}, "
                f"but trend {trend} != DOWN (EMA50 {ema_txt})")
    if long_break and not long_fresh:
        return (f"close {close:.1f} > MC high {float(mc_high):.1f} but the previous "
                f"close was already above (no fresh breakout)")
    if short_break and not short_fresh:
        return (f"close {close:.1f} < MC low {float(mc_low):.1f} but the previous "
                f"close was already below (no fresh breakout)")
    return (f"close {close:.1f} inside MC range "
            f"{float(mc_low):.1f}-{float(mc_high):.1f}")


def is_session_start(ts: datetime) -> bool:
    """15:30 closing-auction bars and pre-open bars are not part of the session."""
    t = ts.time()
    return dtime(9, 15) <= t <= dtime(15, 15)


# =====================================================================
# 5. TICK -> CANDLE AGGREGATOR
# =====================================================================
class CandleBuilder:
    """Aggregates ticks into fixed-interval candles, emitting only CLOSED candles."""

    def __init__(self, interval_minutes: int = 15, maxlen: int = 800):
        self.interval = interval_minutes
        self.candles: deque[dict] = deque(maxlen=maxlen)
        self.current: Optional[dict] = None

    def _bucket(self, ts: datetime) -> datetime:
        minute = (ts.minute // self.interval) * self.interval
        return ts.replace(minute=minute, second=0, microsecond=0)

    def prime(self, df: pd.DataFrame) -> int:
        """Seed with historical candles (index = candle start timestamp)."""
        self.candles.clear()
        self.current = None
        if df is None or df.empty:
            return 0
        for ts, row in df.iterrows():
            ts = pd.Timestamp(ts).to_pydatetime()
            if not is_session_start(ts):
                continue
            self.candles.append({
                "start": ts,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            })
        return len(self.candles)

    def add_tick(self, ts: datetime, price: float) -> Optional[dict]:
        """Feed one tick; returns the just-closed candle, if this tick closed one."""
        if price is None or not np.isfinite(price):
            return None
        if not (dtime(9, 15) <= ts.time() <= dtime(15, 30)):
            return None

        bucket = self._bucket(ts)

        if self.current is None:
            # A mid-session restart primes history that already contains the
            # in-progress bucket (Kite returns it). Resume that bar instead of
            # opening a second one with the same start, which used to create a
            # duplicate candle and corrupt EMA/ADX/ATR for the rest of the day.
            if self.candles and bucket < self.candles[-1]["start"]:
                # Older than the primed history (a late/stale tick, or a replay).
                # Appending it would put an out-of-order bar at the end of the
                # deque and corrupt every EMA/ADX/ATR computed from it.
                return None
            if self.candles and bucket == self.candles[-1]["start"]:
                self.current = self.candles.pop()
                self.current["high"] = max(self.current["high"], price)
                self.current["low"] = min(self.current["low"], price)
                self.current["close"] = price
                return None
            self.current = {"start": bucket, "open": price, "high": price,
                            "low": price, "close": price}
            return None

        if bucket == self.current["start"]:
            self.current["high"] = max(self.current["high"], price)
            self.current["low"] = min(self.current["low"], price)
            self.current["close"] = price
            return None

        if bucket > self.current["start"]:
            closed = self.current
            self.candles.append(closed)
            self.current = {"start": bucket, "open": price, "high": price,
                            "low": price, "close": price}
            return closed

        return None                      # stale / out-of-order tick

    def flush(self) -> Optional[dict]:
        """Force-close the in-progress candle (end of day)."""
        if self.current is None:
            return None
        closed = self.current
        self.candles.append(closed)
        self.current = None
        return closed

    def closed_dataframe(self) -> pd.DataFrame:
        if not self.candles:
            return pd.DataFrame(columns=["open", "high", "low", "close"])
        df = pd.DataFrame(list(self.candles))
        df["start"] = pd.to_datetime(df["start"])
        return df.set_index("start")[["open", "high", "low", "close"]]


# =====================================================================
# 6. LIVE TRADER
# =====================================================================
class LivePaperTrader:
    def __init__(self, kite: KiteConnect, access_token: str, api_key: str,
                 cfg: StrategyConfig, log_csv: str = LOG_CSV,
                 force_paper: bool = False, restore_state: bool = True,
                 state_file: Optional[str] = None, tag: Optional[str] = None):
        self.kite = kite
        self.access_token = access_token
        self.cfg = cfg
        self.log_csv = log_csv
        self.force_paper = force_paper
        # Instance label for notifications (A/B bots share one ntfy topic).
        self.tag = derive_tag(log_csv) if tag is None else clean_tag(tag)
        # Open positions are mirrored here so a restart can resume them. Keyed
        # off the trade CSV, so parallel experiments keep separate state files.
        self.state_file = state_file or (os.path.splitext(self.log_csv)[0]
                                         + "_positions.json")

        self.kws: Optional[KiteTicker] = None
        self._api_key = api_key
        # Provenance stamps for the ledger: which code + config produced a trade.
        self.code_version = CODE_VERSION
        self.config_hash = config_hash(cfg)
        # Serialises the CSV writers (trades/signals/daily) across the ticker,
        # heartbeat and entry-pool threads. RLock so nested callers are fine.
        self._csv_lock = threading.RLock()
        # Companion logs, keyed off the trade CSV so A/B runs stay separate.
        self._signals_csv_path = os.path.splitext(self.log_csv)[0] + "_signals.csv"
        self._daily_csv_path = os.path.splitext(self.log_csv)[0] + "_daily.csv"
        self._path_csv_path = os.path.splitext(self.log_csv)[0] + "_path.csv"
        self._ohlc_csv_path = os.path.splitext(self.log_csv)[0] + "_ohlc.csv"

        self.lock = threading.RLock()
        self.running = False
        self.stopping = False
        self.stop_requested = False
        self._last_position_save: Optional[datetime] = None

        # Per-index state: one CandleBuilder, indicator frame and position per index.
        self.indices = list(TRADE_INDICES)
        if cfg.enable_sensex and "SENSEX" not in self.indices:
            self.indices.append("SENSEX")
        self.spot_token: dict[str, Optional[int]] = {i: None for i in self.indices}
        # Front-month index futures token per index, used only to source REAL
        # 15m volume (the spot index publishes volume=0 on Kite). The volume
        # confirmation rule reads this series.
        self.fut_token: dict[str, Optional[int]] = {i: None for i in self.indices}
        # Bar-start -> futures volume, populated at warm-up and refreshed on
        # the heartbeat thread. The ticker/lock path only reads this cache.
        self._fut_vol_cache: dict[str, dict] = {i: {} for i in self.indices}
        self._last_fut_vol_refresh: Optional[datetime] = None
        self._fut_vol_last_bucket: dict[str, Optional[datetime]] = {
            i: None for i in self.indices
        }
        self.vix_token: Optional[int] = None
        self.instruments_nse = pd.DataFrame()
        self.instruments_nfo = pd.DataFrame()
        # BSE masters, fetched only when SENSEX is enabled.
        self.instruments_bse = pd.DataFrame()
        self.instruments_bfo = pd.DataFrame()

        self.candles: dict[str, CandleBuilder] = {
            i: CandleBuilder(interval_minutes=15) for i in self.indices
        }
        self.indicator_df: dict[str, pd.DataFrame] = {
            i: pd.DataFrame() for i in self.indices
        }
        self.last_spot_tick: dict[str, Optional[datetime]] = {
            i: None for i in self.indices
        }
        # Last spot LTP per index, stamped onto the premium path samples so a
        # trade can be replayed against the index move as well as the premium.
        self.last_spot_price: dict[str, Optional[float]] = {
            i: None for i in self.indices
        }
        # ATR(14) of the index 15m chart, refreshed on every closed candle.
        self.index_atr: dict[str, Optional[float]] = {i: None for i in self.indices}

        # One position per index: None = flat, dict = open trade.
        self.positions: dict[str, Optional[dict]] = {i: None for i in self.indices}
        self.active_token_to_index: dict[int, str] = {}
        self.last_option_ltp: dict[int, float] = {}
        # Last option tick time per index, for the heartbeat REST fallback: if
        # the option feed dies, spot ticks keep the bot alive but the stop is
        # never evaluated. The heartbeat compares this to now and re-prices.
        self.last_option_tick: dict[str, Optional[datetime]] = {
            i: None for i in self.indices
        }
        # Throttle the REST re-price so a dead feed does not hammer kite.ltp.
        self._last_option_rest: dict[str, Optional[datetime]] = {
            i: None for i in self.indices
        }
        # Shadow early-exit tracker (log-only): replays open-trade ticks
        # through hypothetical exits without touching live stops. Only active
        # when cfg.shadow_tracking is set (expD unit).
        self.shadow: Optional[ShadowEarlyExitTracker] = (
            ShadowEarlyExitTracker(slippage_per_side=cfg.slippage_points,
                                   atr_trigger_k=cfg.shadow_atr_trigger_k)
            if cfg.shadow_tracking else None)
        # Daily trade count per arm (log-only shadow filter). Keyed by date
        # string, incremented on each entry; used for sh_daily_trade_num.
        self._shadow_daily_trade_count: dict[str, int] = {}
        # Set when an index's candle series has a hole (a same-day gap between
        # closed bars, or a WebSocket reconnect). The heartbeat re-primes that
        # index from history to fill the gap, so EMA/ADX/ATR are not computed
        # across missing bars. Detection only sets the flag; the network re-fetch
        # runs on the main thread, never on the ticker thread.
        self._reprime_requested: dict[str, bool] = {i: False for i in self.indices}
        # Throttle re-primes (a genuinely empty bar has no history to fill it, so
        # the gap would otherwise re-trigger a fetch every candle).
        self._last_reprime: dict[str, Optional[datetime]] = {
            i: None for i in self.indices
        }
        # First on_connect is the initial connect (initialize already warmed up);
        # only a LATER on_connect is a reconnect that needs a re-prime.
        self._ws_ever_connected = False
        # When the process started. Used as the spot-feed watchdog baseline
        # until the socket has connected: if on_connect never fires (socket
        # stalls before the handshake) the feed is "dead since startup".
        self._started_at = now_ist()
        # Throttle the spot-feed watchdog so a dead feed forces at most one
        # reconnect per spot_feed_reconnect_seconds.
        self._last_force_reconnect: Optional[datetime] = None
        # Forced reconnects used today (holiday guard); reset in
        # _roll_day_if_needed. One alert is pushed when the cap is hit.
        self._force_reconnects_today = 0
        self._force_reconnect_cap_alerted = False
        # When the socket last (re)connected. on_connect stamps this; the
        # watchdog falls back to it when an index has never ticked (24 Nov).
        self._feed_since: Optional[datetime] = None
        # Last closed-bar start reconciled against exchange OHLC, per index, so
        # each bar is fetched (and its drift logged) at most once.
        self._last_reconciled: dict[str, Optional[datetime]] = {
            i: None for i in self.indices
        }
        # _enter does blocking REST calls (LTP fetch with retries, maybe a
        # broker margin call). Running it on the ticker thread stalls every
        # option tick - the stop check included - for the other index too, so
        # entries are submitted here: one worker keeps margin checks serial,
        # and the commit-time re-check under the lock covers the race with the
        # heartbeat. Shut down in stop() BEFORE squaring off.
        self._entry_pool: Optional[ThreadPoolExecutor] = None

        # ntfy pushes happen on a daemon thread so a slow/blocked network can
        # never stall the WebSocket callback (and with it the stop-loss). The
        # queue is bounded: if the worker dies, an unbounded queue would grow
        # for the whole session and add notify_flush_seconds to every shutdown.
        self._notify_queue: "queue.Queue[str]" = queue.Queue(
            maxsize=self.cfg.notify_queue_max)
        # Makes the "drop the oldest, keep the newest" step atomic when the
        # WebSocket thread and the heartbeat thread both find the queue full.
        self._notify_lock = threading.Lock()
        self._notify_thread: Optional[threading.Thread] = None

        self.execution_mode: dict[str, str] = {
            i: ("PAPER" if force_paper else "LIVE") for i in self.indices
        }
        self.active_heavy_trend: dict[str, bool] = {i: False for i in self.indices}
        self.paper_win_count: dict[str, int] = {i: 0 for i in self.indices}

        self.capital = cfg.initial_capital
        self.realized_pnl = 0.0
        self.trades_today = 0
        self.day_start_capital = cfg.initial_capital
        self.current_day = now_ist().date()

        # Handbook rule 9 / rule 1 state (global, shared across indices).
        self.india_vix: Optional[float] = None
        self.last_vix_time: Optional[datetime] = None
        # Previous session's India VIX close, used only for the log-only
        # vix_change_pct soft field.
        self.vix_prev_close: Optional[float] = None
        # Global-index trend snapshot (fetched via yfinance, keyed by display
        # name): {"price": float, "prev_close": float, "change_pts": float,
        # "change_pct": float, "trend": "UP"/"DOWN"/"FLAT", "ts": datetime}
        self.global_index_trend: dict[str, dict] = {}
        # Weighted global sentiment and derived Nifty movement probability.
        self.global_index_weighted_pct: Optional[float] = None
        self.global_index_nifty_prob: Optional[float] = None
        self.global_index_bias: str = "NEUTRAL"
        self.global_index_asia_pct: Optional[float] = None
        self.global_index_asia_prob: Optional[float] = None
        self.global_index_asia_bias: str = "NEUTRAL"
        self._last_global_index_fetch: Optional[datetime] = None
        # Constituent breadth / FF-weighted impact snapshots (log-only),
        # keyed by index ("NIFTY"/"BANKNIFTY").
        self.constituent_impact_snapshots: dict[str, dict] = {}
        self._last_constituent_impact_fetch: Optional[datetime] = None
        # Constituent mother-candle breakout status (log-only, soft),
        # keyed by index -> {symbol: {body_ratio, mc_breakout, direction, ...}}.
        self.constituent_breakouts: dict[str, dict[str, dict]] = {}
        # Soft observability state (log-only): breadth history per candle,
        # option positioning snapshot, FII/DII flows and calendar context.
        self.constituent_breadth_history: dict[str, deque] = {
            i: deque(maxlen=max(SOFT_BREADTH_WINDOWS)) for i in self.indices
        }
        self._last_breadth_history_key: dict[str, Optional[datetime]] = {
            i: None for i in self.indices
        }
        self.soft_latest: dict[str, dict] = {i: {} for i in self.indices}
        # Last signal-bar soft metrics per index (log-only), surfaced in the
        # daily.csv summary row.
        self.soft_signal_latest: dict[str, dict] = {
            i: {} for i in self.indices}
        self.arbitrage_latest: dict[str, dict] = {i: {} for i in self.indices}
        self.basket_hedge_latest: dict[str, dict] = {i: {} for i in self.indices}
        self.whiplash_latest: dict[str, dict] = {i: {} for i in self.indices}
        # Paper-only shadow hedge accounting (log-only; never touches the
        # trade ledger or live orders): one candidate hedge per index,
        # marked with the Black-Scholes VIX/spot proxy.
        self.shadow_hedge_active: dict[str, Optional[dict]] = {
            i: None for i in self.indices}
        self.shadow_hedge_closed_history: list[dict] = []
        self.shadow_hedge_latest: dict[str, dict] = {
            i: {} for i in self.indices}
        self.option_positioning: dict[str, dict] = {}
        self._last_option_positioning_fetch: Optional[datetime] = None
        # OI history for build-up type classification (log-only, soft),
        # keyed by index -> {"call_oi": float, "put_oi": float, "spot": float, "ts": datetime}.
        self.oi_history: dict[str, dict] = {}
        # Daily close cache and live gap references for soft gap computation.
        self._daily_closes_cache: dict[str, Optional[pd.Series]] = {}
        self._prev_close: dict[str, Optional[float]] = {
            i: None for i in self.indices}
        self._today_open: dict[str, Optional[float]] = {
            i: None for i in self.indices}
        self.flow_snapshot: dict = {}
        self._last_flow_attempt_date: Optional[date] = None
        self._flows_inflight = False
        # Breakout tracking for log-only entry-confirmation counterfactuals
        # (would_pass_second_close / would_pass_retest). Never gates entries.
        self._breakout_level: dict[str, Optional[float]] = {
            i: None for i in self.indices}
        self._breakout_side: dict[str, Optional[str]] = {
            i: None for i in self.indices}
        self._breakout_close_count: dict[str, int] = {
            i: 0 for i in self.indices}
        self._breakout_retest_seen: dict[str, bool] = {
            i: False for i in self.indices}
        # Failed-gap -> mother-bar breakdown short shadow arm state (expD only,
        # paper-only, log-only). One state machine per index per day:
        #   idle -> armed (gap up >= threshold at 09:15)
        #   armed -> failed (close below day open)
        #   failed -> signaled (first close below 09:30 mother-bar low)
        #   signaled -> in_trade (enter at next bar open)
        #   in_trade -> done (stop hit or EOD close)
        self._fg_state: dict[str, Optional[str]] = {i: None for i in self.indices}
        self._fg_day_open: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fg_gap_pct: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fg_morning_high: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fg_mc_low: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fg_failure_time: dict[str, Optional[datetime]] = {i: None for i in self.indices}
        self._fg_signal_time: dict[str, Optional[datetime]] = {i: None for i in self.indices}
        self._fg_signal_close: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fg_stop: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fg_entry_price: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fg_entry_time: dict[str, Optional[datetime]] = {i: None for i in self.indices}
        # Option-trade simulation for the shadow arm (paper/log-only). Filled
        # at signal time (next-bar-open quote) and carried through entry/exit.
        self._fg_option: dict[str, Optional[dict]] = {i: None for i in self.indices}
        self._fg_signals_csv_path = os.path.splitext(self.log_csv)[0] + "_fg_signals.csv"
        self._fg_trades_csv_path = os.path.splitext(self.log_csv)[0] + "_fg.csv"
        # Failed-gap-down fade LONG shadow arm state (expD only, paper-only,
        # log-only). Parallel to the short arm above, with its own virtual
        # ledger so the two directions never mix.
        self._fgd_state: dict[str, Optional[str]] = {i: None for i in self.indices}
        self._fgd_day_open: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fgd_gap_pct: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fgd_morning_low: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fgd_mc_high: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fgd_failure_time: dict[str, Optional[datetime]] = {i: None for i in self.indices}
        self._fgd_signal_time: dict[str, Optional[datetime]] = {i: None for i in self.indices}
        self._fgd_signal_close: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fgd_stop: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fgd_entry_price: dict[str, Optional[float]] = {i: None for i in self.indices}
        self._fgd_entry_time: dict[str, Optional[datetime]] = {i: None for i in self.indices}
        self._fgd_option: dict[str, Optional[dict]] = {i: None for i in self.indices}
        # Per-bar shadow option quote/plan prefetch caches. Populated before
        # self.lock in _on_candle_close so the shadow state machine never
        # blocks the ticker thread with a REST call while holding the lock.
        self._fg_quote_cache: dict[str, dict[str, tuple[datetime, Optional[float]]]] = {
            i: {} for i in self.indices}
        self._fg_plan_cache: dict[str, dict[str, tuple[datetime, Optional[dict]]]] = {
            i: {} for i in self.indices}
        self._fg_prefetch_bar: dict[str, Optional[datetime]] = {
            i: None for i in self.indices}
        # Shadow option quotes share one reusable worker per process instead
        # of spawning a new daemon thread per REST call. At most one request
        # is in flight; a timed-out caller fails open and later calls wait for
        # the worker to finish rather than overlapping Kite REST calls.
        self._fg_quote_pool: Optional[ThreadPoolExecutor] = None
        self._fg_quote_pool_lock = threading.Lock()
        self._fg_quote_inflight = None
        # Shadow state machines run on a dedicated daemon worker so their
        # network prefetch never blocks the WebSocket ticker thread.
        self._fg_shadow_queue: "queue.Queue[Optional[tuple[dict, str]]]" = queue.Queue()
        self._fg_shadow_thread: Optional[threading.Thread] = None
        self._fg_shadow_thread_lock = threading.Lock()
        self._fgd_signals_csv_path = os.path.splitext(self.log_csv)[0] + "_fgd_signals.csv"
        self._fgd_trades_csv_path = os.path.splitext(self.log_csv)[0] + "_fgd.csv"
        self.day_realized_pnl = 0.0
        self.trading_halted_today = False
        self.halt_reason = ""
        # Set by _trip_daily_halt (ticker thread, lock held) and drained by the
        # heartbeat, which can call _square_off without deadlocking on self.lock.
        self._pending_halt_flatten = False
        self._halt_flatten_attempt: Optional[datetime] = None

        self.last_stale_warning: Optional[datetime] = None
        self.last_vix_warning: Optional[datetime] = None
        self._last_square_off_attempt: Optional[datetime] = None
        # Price already committed to for an index whose square-off failed, so a
        # retry (heartbeat at session_end, then stop()) books the same number.
        self._square_off_price: dict[str, float] = {}
        # Indices already warned about a too-short candle history (once each).
        self._short_history_warned: set[str] = set()
        # daily.csv counters for the running session (best effort: a restart
        # resets them, while signal/trade counts are recovered from the CSVs).
        self._day_session_start = now_ist()
        # Set only when the session actually ends (15:40, stop, day roll);
        # blank while the day is still running, even on a periodic refresh.
        self._day_session_end: Optional[datetime] = None
        self._day_reconnects = 0
        self._day_rest_fallbacks = 0
        self._day_reprimes = 0
        self._day_warmup_misses = 0
        self._day_missed_candles = 0
        self._day_drift_bars = 0
        self._day_drift_dhigh = 0.0
        self._day_drift_dlow = 0.0
        # Bars whose exchange OHLC was applied before the signal ran, and bars
        # where it could not be fetched in time (fail-open). A non-zero miss
        # count means that day's decisions ran on tick-sampled bars.
        self._day_reconcile_bars = 0
        self._day_reconcile_misses = 0
        # Per-index warm-up status for daily.csv (True once history was primed
        # this process; a failed initial warm-up or re-prime clears it).
        self._warmup_ok: dict[str, bool] = {i: False for i in self.indices}
        # Intraday equity curve (mark-to-market). The peak starts at the
        # session's opening capital; drawdown is peak-minus-current in rupees
        # and percent. Reset on the day roll.
        self._day_equity_peak: float = self.capital
        self._day_max_dd: float = 0.0
        self._day_max_dd_pct: float = 0.0
        # Gap at the open, per index: (points, percent) vs the prior close.
        self._day_open_gap: dict[str, Optional[tuple]] = {
            i: None for i in self.indices
        }
        # Throttles for the premium-path sampler and the periodic daily refresh.
        self._path_last_sample: dict[str, Optional[datetime]] = {
            i: None for i in self.indices
        }
        self._last_daily_write: Optional[datetime] = None
        # Best bid/ask seen for the active option token. Populated from the
        # MODE_FULL depth tick payload; falls back to LTP + slippage when depth
        # is unavailable (e.g. before the first depth tick arrives).
        self.last_option_depth: dict[int, tuple] = {}

        # The trade CSV is the durable ledger: a restart must not reset capital
        # or hand back a fresh rule-1 daily budget.
        if restore_state:
            self._restore_state_from_log()

    # ---------------------------------------------------------------- setup
    def initialize(self) -> None:
        logging.info("Downloading instrument master...")
        try:
            self.instruments_nse = pd.DataFrame(self.kite.instruments("NSE"))
            self.instruments_nfo = pd.DataFrame(self.kite.instruments("NFO"))
            if self.cfg.enable_sensex:
                # BSE SENSEX: spot lives in the BSE master, options in BFO.
                self.instruments_bse = pd.DataFrame(self.kite.instruments("BSE"))
                self.instruments_bfo = pd.DataFrame(self.kite.instruments("BFO"))
        except Exception as exc:
            # An expired token often surfaces HERE (403 on instruments()) rather
            # than in profile(). Wrapping it in RuntimeError made main() exit 1,
            # so Restart=on-failure hammered the API every 30s for hours - the
            # 25 Nov restart loop all over again. Classify it like connect_kite.
            msg = f"{type(exc).__name__}: {exc}"
            if _is_auth_failure(exc):
                raise KiteAuthError(
                    f"Instrument master download failed: {msg}\n"
                    "Run: python live_kite_api_paper_trading.py --login") from exc
            raise KiteConnectError(
                f"Could not download instruments: {msg}") from exc

        # Everything from here on runs outside the instrument-master try block,
        # so an auth error (or any other failure) would escape as a plain
        # exception and main() would exit 1 -> 30s restart loop. Classify the
        # whole tail the same way as the download above, not just one call.
        try:
            for index in self.indices:
                self.spot_token[index] = self._resolve_spot_token(index)
                self.fut_token[index] = self._resolve_futures_token(index)
                logging.info("Spot token %s: %s | futures token %s: %s | NFO instruments: %d",
                             index, self.spot_token[index], index,
                             self.fut_token[index], len(self.instruments_nfo))
                self._warmup(index)
                if self.fut_token[index] is not None:
                    self._load_futures_volume(index)

            if self.cfg.vix_filter:
                self.vix_token = self._resolve_vix_token()
                logging.info("India VIX token: %s | filter < %.2f (%s)",
                             self.vix_token, self.cfg.vix_min,
                             "required" if self.cfg.vix_required else "fail-open")
                self._warmup_vix()

            # Global-index trend snapshot (S&P 500, Dow, Nikkei, ...). Logged at
            # startup and re-fetched on the heartbeat cadence so the Nifty
            # movement probability stays current through the session.
            self._fetch_global_index_trends()
            # Constituent breadth/impact snapshot (log-only, fail-open).
            self._fetch_constituent_impact()
            # Daily close cache for soft gap-from-prev-close computation.
            from soft_observability import load_index_daily_closes
            for idx in self.indices:
                try:
                    self._daily_closes_cache[idx] = load_index_daily_closes(idx)
                except Exception:
                    self._daily_closes_cache[idx] = None

            # Start the ntfy worker BEFORE the restore: the restore queues
            # alerts (booked / left open), and starting the worker afterwards
            # meant a failure in the restore itself dropped them unsent.
            if self._notify_thread is None:
                self._notify_thread = threading.Thread(
                    target=self._notify_worker, name="ntfy", daemon=True)
                self._notify_thread.start()

            # A previous process may have died with a position open. Resume it
            # (or book it, if it is stale) before accepting any new signal.
            self._restore_open_positions()
            # Failed-gap shadow ledgers are independent of the main ledger,
            # but open rows need the same restart treatment: adopt today's
            # open shadow trade or close stale rows from earlier sessions.
            try:
                self._reconcile_failed_gap_ledgers()
            except Exception:
                logging.exception("[FG-SHADOW] Startup ledger reconciliation failed.")
        except (KiteAuthError, KiteConnectError):
            raise
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if _is_auth_failure(exc):
                raise KiteAuthError(
                    f"Startup failed after the master download: {msg}\n"
                    "Run: python live_kite_api_paper_trading.py --login") from exc
            raise KiteConnectError(f"Startup failed: {msg}") from exc

        self._notify(
            f"[START] Paper trader online ({self.tag or 'untagged'}) | "
            f"indices {', '.join(self.indices)} | "
            f"mode {self.execution_mode} | capital Rs.{self.capital:,.0f} | "
            f"risk Rs.{self.cfg.max_risk_per_trade:,.0f} per index | "
            f"VIX min {self.cfg.vix_min} | daily loss {self.cfg.max_daily_loss_pct*100:.0f}%"
        )

    def _resolve_spot_token(self, index: str) -> int:
        # SENSEX is a BSE index; everything else is NSE.
        df = self.instruments_bse if index == "SENSEX" else self.instruments_nse
        if not df.empty and "tradingsymbol" in df.columns:
            if index == "NIFTY":
                candidates = ("NIFTY 50", "NIFTY50", "NIFTY 50 INDEX")
            elif index == "BANKNIFTY":
                candidates = ("NIFTY BANK", "NIFTYBANK", "NIFTY BANK INDEX")
            elif index == "SENSEX":
                candidates = ("SENSEX", "BSE SENSEX", "SENSEX 30")
            else:
                candidates = (index,)

            for symbol in candidates:
                rows = df[df["tradingsymbol"].astype(str).str.upper() == symbol]
                if not rows.empty:
                    return int(rows.iloc[0]["instrument_token"])
            if "segment" in df.columns:
                rows = df[(df["segment"] == "INDICES") &
                          (df["tradingsymbol"].astype(str).str.contains(index, case=False))]
                if not rows.empty:
                    return int(rows.iloc[0]["instrument_token"])

        if index == "BANKNIFTY":
            fallback = BANKNIFTY_SPOT_TOKEN_FALLBACK
        elif index == "SENSEX":
            fallback = SENSEX_SPOT_TOKEN_FALLBACK
        else:
            fallback = NIFTY_SPOT_TOKEN_FALLBACK
        logging.warning("%s index token not found in master; using fallback %s.",
                        index, fallback)
        return fallback

    def _resolve_vix_token(self) -> int:
        """India VIX is an NSE index; find it in the master, else use the known token."""
        df = self.instruments_nse
        if not df.empty and "tradingsymbol" in df.columns:
            names = df["tradingsymbol"].astype(str).str.upper().str.replace(" ", "")
            rows = df[names == "INDIAVIX"]
            if rows.empty and "segment" in df.columns:
                rows = df[(df["segment"] == "INDICES") & (names.str.contains("INDIAVIX"))]
            if not rows.empty:
                return int(rows.iloc[0]["instrument_token"])

        logging.warning("India VIX token not found in master; using fallback %s.",
                        INDIA_VIX_TOKEN_FALLBACK)
        return INDIA_VIX_TOKEN_FALLBACK

    def _resolve_futures_token(self, index: str) -> Optional[int]:
        """Front-month (nearest expiry >= today) index futures token for volume.

        Spot index volume is 0 on Kite, so the volume-confirmation rule reads
        the futures contract's 15m volume instead. Returns None if no tradable
        futures is found (rule then fails open - no volume filter).
        """
        if index == "SENSEX":
            df, segment = self.instruments_bfo, "BFO-FUT"
        else:
            df, segment = self.instruments_nfo, "NFO-FUT"
        if df.empty:
            return None
        fut = df[(df["name"] == index) & (df["segment"] == segment)
                 & (df["instrument_type"] == "FUT")].copy()
        if fut.empty:
            return None
        fut["expiry"] = pd.to_datetime(fut["expiry"])
        today = now_ist().date()
        fut = fut[fut["expiry"].dt.date >= today]
        if fut.empty:
            return None
        row = fut.sort_values("expiry").iloc[0]
        return int(row["instrument_token"])

    def _load_futures_volume(self, index: str) -> None:
        """Load recent futures 15m volume into the per-bar cache."""
        token = self.fut_token.get(index)
        if token is None:
            return
        try:
            rows = self._fetch_history(token, f"{index} futures volume",
                                       continuous=False)
        except Exception:
            rows = None
        if not rows:
            return
        # Build a fresh dict and swap it in so a reader iterating the old cache
        # on the ticker thread never sees a concurrent mutation.
        cache = dict(self._fut_vol_cache.get(index) or {})
        for r in rows:
            ts = r.get("date")
            if isinstance(ts, pd.Timestamp):
                ts = ts.to_pydatetime()
            if ts.tzinfo is not None:
                ts = ts.astimezone(IST).replace(tzinfo=None)
            cache[ts] = float(r.get("volume") or 0.0)
        self._fut_vol_cache[index] = cache

    def _futures_volume(self, index: str, bar_start: datetime) -> Optional[float]:
        """Cached futures 15m volume for `bar_start` (never does network I/O).

        Called from the ticker thread under `self.lock` (candle-close volume
        filter and soft fields). A REST fetch here stalled all option ticks and
        stops; the cache is warmed at startup and refreshed on the heartbeat.
        """
        cache = self._fut_vol_cache.get(index)
        if not cache:
            return None
        return cache.get(bar_start)

    def _refresh_futures_volume(self, now: Optional[datetime] = None) -> None:
        """Refresh cached futures volumes on the heartbeat thread (fail-open).

        Refreshes the in-progress 15m futures bar every 5s and finalizes the
        just-closed bucket once after rollover, so the volume filter still has
        near-complete data at candle close without any ticker-thread REST call.
        """
        now = now or now_ist()
        last = self._last_fut_vol_refresh
        if last is not None and (now - last).total_seconds() < 5:
            return
        self._last_fut_vol_refresh = now
        bucket = now.replace(minute=(now.minute // 15) * 15,
                             second=0, microsecond=0)
        for index in self.indices:
            token = self.fut_token.get(index)
            if token is None:
                continue
            starts = [bucket]
            prev_bucket = self._fut_vol_last_bucket.get(index)
            if prev_bucket is not None and prev_bucket != bucket:
                starts.append(prev_bucket)
            self._fut_vol_last_bucket[index] = bucket
            cache = dict(self._fut_vol_cache.get(index) or {})
            changed = False
            for bar_start in starts:
                try:
                    oh = self._fetch_bar(token, bar_start, retries=1)
                except Exception as exc:
                    logging.debug("Futures volume refresh %s %s failed "
                                  "(fail-open): %s",
                                  index, bar_start, exc)
                    oh = None
                if oh is not None:
                    cache[bar_start] = float(oh.get("volume") or 0.0)
                    changed = True
            if changed:
                self._fut_vol_cache[index] = cache

    def _fetch_history(self, token: int, label: str, **kwargs):
        """historical_data(15minute) with retries; rows, or None if all fail.

        An auth failure is re-raised at once (retrying cannot help, and
        initialize() turns it into KiteAuthError). Anything else - rate limit,
        network blip, empty reply - is retried with a growing sleep.
        """
        attempts = max(1, int(self.cfg.warmup_retries))
        reason = "unknown"
        for attempt in range(1, attempts + 1):
            if self.stop_requested:
                return None
            to_date = now_ist()
            from_date = to_date - timedelta(days=self.cfg.warmup_days)
            try:
                rows = self.kite.historical_data(token, from_date, to_date,
                                                 "15minute", **kwargs)
                if rows:
                    if attempt > 1:
                        logging.info("Warm-up %s succeeded on attempt %d/%d.",
                                     label, attempt, attempts)
                    return rows
                reason = "no candles returned"
            except Exception as exc:
                if _is_auth_failure(exc):
                    raise
                reason = f"{type(exc).__name__}: {exc}"
            if attempt < attempts:
                wait = self.cfg.warmup_retry_sleep * attempt
                logging.warning("Warm-up %s attempt %d/%d failed (%s); retrying in "
                                "%.1fs.", label, attempt, attempts, reason, wait)
                time_mod.sleep(wait)
        logging.error("Warm-up %s failed after %d attempt(s): %s",
                      label, attempts, reason)
        return None

    def _warmup_vix(self) -> None:
        """Seed India VIX from history so the filter works before the first tick."""
        rows = self._fetch_history(self.vix_token, "India VIX")
        if not rows:
            logging.warning("India VIX warm-up unavailable. Filter will fail-%s until "
                            "the first live VIX tick arrives.",
                            "closed" if self.cfg.vix_required else "open")
            return

        last = rows[-1]
        self.india_vix = float(last["close"])
        ts = last.get("date")
        if ts is not None:
            self.last_vix_time = pd.Timestamp(ts).to_pydatetime().replace(tzinfo=None)
        # Capture the prior session's close for the log-only vix_change_pct
        # soft field. On a pre-open start every row is from a prior day, so the
        # last row is the prior close; on a mid-session restart skip today's
        # bars and use the last prior-day bar.
        try:
            today = now_ist().date()
            prev_close = None
            for row in reversed(rows):
                row_ts = pd.Timestamp(row.get("date"))
                if pd.isna(row_ts):
                    continue
                if row_ts.tzinfo is not None:
                    row_ts = row_ts.tz_localize(None)
                if row_ts.date() < today:
                    prev_close = float(row.get("close"))
                    break
            if prev_close is None and len(rows) >= 2:
                prev_close = float(rows[-2].get("close"))
            if prev_close is not None and np.isfinite(prev_close) \
                    and prev_close > 0:
                self.vix_prev_close = prev_close
        except Exception:
            pass
        logging.info("India VIX warm-up: %.2f (as of %s) | prev_close %s | "
                     "min allowed %.2f",
                     self.india_vix, self.last_vix_time,
                     "n/a" if self.vix_prev_close is None
                     else f"{self.vix_prev_close:.2f}",
                     self.cfg.vix_min)

    # ---------------------------------------------------- global index trend
    def _fetch_global_index_trends(self) -> None:
        """Fetch 1-day close/previous-close for each global index via yfinance.

        Populates self.global_index_trend, the weighted global move, the Nifty
        movement probability and the bias. Fails OPEN: a network/parse problem
        leaves the previous snapshot (or empty dict) in place and the bot keeps
        trading. Runs on the main (heartbeat) thread, never on the ticker thread.
        """
        if not self.cfg.global_index_trend or not YFINANCE_AVAILABLE:
            return
        now = now_ist()
        if (self._last_global_index_fetch is not None
                and (now - self._last_global_index_fetch).total_seconds()
                < self.cfg.global_index_log_interval_seconds):
            return
        trends: dict[str, dict] = {}
        weighted = 0.0
        weight_sum = 0.0
        for display, ticker, weight in GLOBAL_INDEX_TICKERS:
            try:
                hist = yf.Ticker(ticker).history(period="2d", interval="1d")
                if hist is None or hist.empty:
                    continue
                closes = hist["Close"].dropna()
                if len(closes) < 1:
                    continue
                price = float(closes.iloc[-1])
                prev = float(closes.iloc[-2]) if len(closes) >= 2 else price
                change_pts = price - prev
                change_pct = (change_pts / prev * 100.0) if prev else 0.0
                trend = ("UP" if change_pts > 0 else
                         "DOWN" if change_pts < 0 else "FLAT")
                trends[display] = {
                    "price": round(price, 2),
                    "prev_close": round(prev, 2),
                    "change_pts": round(change_pts, 2),
                    "change_pct": round(change_pct, 4),
                    "trend": trend,
                    "ts": now.isoformat(sep=" "),
                }
                if weight != 0.0:
                    weighted += weight * change_pct
                    weight_sum += abs(weight)
            except Exception as exc:
                logging.debug("Global index %s (%s) fetch failed: %s",
                              display, ticker, exc)
        self.global_index_trend = trends
        self.global_index_weighted_pct = (
            round(weighted / weight_sum, 4) if weight_sum > 0 else None)
        # Probability: 50% neutral baseline; each 1% weighted global move shifts
        # by GLOBAL_INDEX_PROB_SCALE points, clamped to [0, 100].
        if self.global_index_weighted_pct is not None:
            prob = 50.0 + self.global_index_weighted_pct * GLOBAL_INDEX_PROB_SCALE
            self.global_index_nifty_prob = round(max(0.0, min(100.0, prob)), 1)
            self.global_index_bias = ("BULLISH" if self.global_index_nifty_prob > 55 else
                                      "BEARISH" if self.global_index_nifty_prob < 45 else
                                      "NEUTRAL")
        else:
            self.global_index_nifty_prob = None
            self.global_index_bias = "NEUTRAL"
        # Asia-led scheme (Nikkei + Hang Seng): a soft, alternate global read
        # from the weight scheme with the best 2y correlation to Nifty next-day
        # returns. Logged only; never changes the main bias.
        asia_move = 0.0
        asia_wsum = 0.0
        for name, weight in GLOBAL_ASIA_WEIGHTS.items():
            t = trends.get(name)
            if t is not None:
                asia_move += weight * t["change_pct"]
                asia_wsum += abs(weight)
        if asia_wsum > 0:
            self.global_index_asia_pct = round(asia_move / asia_wsum, 4)
            aprob = 50.0 + self.global_index_asia_pct * GLOBAL_INDEX_PROB_SCALE
            self.global_index_asia_prob = round(max(0.0, min(100.0, aprob)), 1)
            self.global_index_asia_bias = (
                "BULLISH" if self.global_index_asia_prob > 55 else
                "BEARISH" if self.global_index_asia_prob < 45 else "NEUTRAL")
        else:
            self.global_index_asia_pct = None
            self.global_index_asia_prob = None
            self.global_index_asia_bias = "NEUTRAL"
        self._last_global_index_fetch = now
        self._log_global_index_trends()

    def _log_global_index_trends(self) -> None:
        """Emit the global-index trend snapshot to the main log."""
        if not self.global_index_trend:
            return
        parts = []
        for display, _ticker, _weight in GLOBAL_INDEX_TICKERS:
            t = self.global_index_trend.get(display)
            if t is None:
                continue
            parts.append(f"{display} {t['price']} ({t['change_pct']:+.2f}%, {t['trend']})")
        weighted_txt = (f"{self.global_index_weighted_pct:+.2f}%"
                        if self.global_index_weighted_pct is not None else "n/a")
        prob_txt = (f"{self.global_index_nifty_prob:.1f}%"
                    if self.global_index_nifty_prob is not None else "n/a")
        asia_txt = (f"{getattr(self, 'global_index_asia_pct', None):+.2f}%"
                    if getattr(self, 'global_index_asia_pct', None) is not None
                    else "n/a")
        asia_prob = (f"{getattr(self, 'global_index_asia_prob', None):.1f}%"
                     if getattr(self, 'global_index_asia_prob', None) is not None
                     else "n/a")
        logging.info(
            "[GLOBAL INDEX] %s | weighted move %s | Nifty up-probability %s (%s) | "
            "Asia(Nikkei+HSI) %s -> %s (%s)",
            " | ".join(parts), weighted_txt, prob_txt, self.global_index_bias,
            asia_txt, asia_prob, getattr(self, 'global_index_asia_bias', 'NEUTRAL'))

    def _global_index_daily_row(self) -> dict:
        """Flatten the global-index snapshot into daily.csv column values."""
        row: dict = {}
        for display, _ticker, _weight in GLOBAL_INDEX_TICKERS:
            key = (display.lower()
                   .replace(" & ", " ")
                   .replace("&", "")
                   .replace("/", " ")
                   .replace(" ", "_"))
            key = "_".join(p for p in key.split("_") if p)   # collapse __
            t = self.global_index_trend.get(display)
            if t is None:
                row[f"gi_{key}_price"] = None
                row[f"gi_{key}_chg_pct"] = None
                row[f"gi_{key}_trend"] = None
                continue
            row[f"gi_{key}_price"] = t["price"]
            row[f"gi_{key}_chg_pct"] = t["change_pct"]
            row[f"gi_{key}_trend"] = t["trend"]
        row["gi_weighted_move_pct"] = self.global_index_weighted_pct
        row["gi_nifty_up_prob_pct"] = self.global_index_nifty_prob
        row["gi_nifty_bias"] = self.global_index_bias
        row["gi_asia_move_pct"] = getattr(self, "global_index_asia_pct", None)
        row["gi_asia_up_prob_pct"] = getattr(self, "global_index_asia_prob", None)
        row["gi_asia_bias"] = getattr(self, "global_index_asia_bias", "NEUTRAL")
        return row

    # ----------------------------------------------- constituent impact
    def _fetch_constituent_impact(self) -> None:
        """Log free-float-weighted constituent breadth/impact (log-only).

        Fetch the latest quotes for NIFTY 50 / BANKNIFTY constituents through
        the existing Kite Connect session using the cached FF weights from
        constituent_analysis.py, then emit one [CONSTITUENTS] line per index
        with breadth, FF-weighted move and top positive/negative contributors.
        Fails OPEN: network/parse errors are ignored and the trading loop
        continues unaffected. Runs on the main (heartbeat) thread, never on the
        ticker thread.
        """
        if not self.cfg.constituent_impact:
            return
        now = now_ist()
        interval = int(self.cfg.constituent_impact_interval_seconds)
        # Align to wall-clock marks (e.g. 09:15, 09:20 for a 300s interval)
        # instead of drifting relative to startup/last fetch. The startup
        # snapshot is still taken immediately; later refreshes land on marks.
        if (interval > 0 and self._last_constituent_impact_fetch is not None
                and interval_bucket(now, interval)
                == interval_bucket(self._last_constituent_impact_fetch,
                                   interval)):
            return
        self._last_constituent_impact_fetch = now
        indices = [i for i in self.indices if i in ("NIFTY", "BANKNIFTY")]
        if not indices:
            return
        try:
            snapshots = fetch_constituent_impacts(self.kite, indices)
        except Exception as exc:
            logging.debug("Constituent impact fetch failed: %s: %s",
                          type(exc).__name__, exc)
            return
        for snap in snapshots:
            self.constituent_impact_snapshots[snap["index"]] = snap
            logging.info(format_constituent_impact(snap))

    def _fetch_option_positioning(self) -> None:
        """Best-effort PCR(OI) and gamma-exposure proxy via Kite (log-only).

        One batched quote request across NIFTY/BANKNIFTY nearest-expiry options
        around the money. GEX is a Black-Scholes proxy using India VIX as the
        IV input because Kite quotes do not carry IV/greeks. Fails OPEN.
        """
        if not getattr(self.cfg, "soft_observability", False):
            return
        now = now_ist()
        interval = SOFT_OPTION_POSITIONING_INTERVAL_SECONDS
        if (self._last_option_positioning_fetch is not None
                and interval_bucket(now, interval)
                == interval_bucket(self._last_option_positioning_fetch, interval)):
            return
        self._last_option_positioning_fetch = now
        df = self.instruments_nfo
        if df is None or df.empty:
            return
        rows_by_index: dict[str, list[dict]] = {}
        today = now.date()
        strikes_each_side = max(1, int(getattr(
            self.cfg, "option_positioning_strikes", 10)))
        for index in self.indices:
            if index not in ("NIFTY", "BANKNIFTY"):
                continue
            spot = self.last_spot_price.get(index)
            if spot is None or not np.isfinite(float(spot)) or float(spot) <= 0:
                continue
            spot = float(spot)
            try:
                chain = df[(df["name"] == index) &
                           (df["segment"] == "NFO-OPT")].copy()
                if chain.empty:
                    continue
                chain["expiry"] = pd.to_datetime(chain["expiry"], errors="coerce")
                chain = chain[chain["expiry"].dt.date >= today]
                if chain.empty:
                    continue
                nearest = chain["expiry"].dt.date.min()
                chain = chain[chain["expiry"].dt.date == nearest]
                chain["strike"] = pd.to_numeric(chain["strike"], errors="coerce")
                chain = chain.dropna(subset=["strike"])
                strikes = sorted(chain["strike"].unique())
                if not strikes:
                    continue
                atm = min(strikes, key=lambda s: abs(float(s) - spot))
                atm_idx = strikes.index(atm)
                lo = max(0, atm_idx - strikes_each_side)
                hi = min(len(strikes), atm_idx + strikes_each_side + 1)
                selected = set(strikes[lo:hi])
                chain = chain[chain["strike"].isin(selected) &
                              chain["instrument_type"].isin(["CE", "PE"])]
                rows = chain[[
                    "tradingsymbol", "strike", "instrument_type",
                    "lot_size", "expiry"]].to_dict("records")
                if rows:
                    rows_by_index[index] = rows
            except Exception as exc:
                logging.debug("Option chain selection failed for %s: %s", index, exc)
        if not rows_by_index:
            return
        keys = [f"NFO:{r['tradingsymbol']}"
                for rows in rows_by_index.values() for r in rows]
        try:
            quotes = self.kite.quote(keys)
        except Exception as exc:
            logging.debug("Option positioning quote failed (fail-open): %s: %s",
                          type(exc).__name__, exc)
            return
        for index, rows in rows_by_index.items():
            spot = self.last_spot_price.get(index)
            try:
                pos = compute_option_positioning(
                    rows, quotes if isinstance(quotes, dict) else {},
                    float(spot) if spot is not None else None,
                    vix_pct=self.india_vix, now=now)
            except Exception as exc:
                logging.debug("Option positioning compute failed for %s: %s",
                              index, exc)
                pos = None
            if pos is None:
                continue
            prev_pos = self.option_positioning.get(index)
            # OI build-up type (log-only, soft): compares current OI vs previous
            # and spot change to classify market structure.
            prev = self.oi_history.get(index)
            spot = self.last_spot_price.get(index)
            if prev is not None and spot is not None:
                try:
                    spot_change_pct = (float(spot) - float(prev["spot"])) / float(prev["spot"]) * 100.0
                    total_oi_now = float(pos.get("call_oi", 0) or 0) + float(pos.get("put_oi", 0) or 0)
                    total_oi_prev = float(prev.get("call_oi", 0) or 0) + float(prev.get("put_oi", 0) or 0)
                    oi_change_pct = (total_oi_now - total_oi_prev) / total_oi_prev * 100.0 if total_oi_prev else 0.0
                    if spot_change_pct > 0 and oi_change_pct > 0:
                        buildup = "long_build_up"
                    elif spot_change_pct > 0 and oi_change_pct < 0:
                        buildup = "short_covering"
                    elif spot_change_pct < 0 and oi_change_pct > 0:
                        buildup = "short_build_up"
                    elif spot_change_pct < 0 and oi_change_pct < 0:
                        buildup = "long_unwinding"
                    else:
                        buildup = "neutral"
                    pos["oi_buildup"] = buildup
                    pos["oi_change_pct"] = round(oi_change_pct, 2)
                    pos["spot_change_pct"] = round(spot_change_pct, 2)
                except Exception:
                    pass
            # Option-market movement vs previous snapshot (log-only, soft):
            # straddle premium proxy, OI build-up, PCR/GEX shift and spot move.
            try:
                pos.update(compute_option_movement(pos, prev_pos))
            except Exception as exc:
                logging.debug("Option movement failed for %s: %s", index, exc)
            self.option_positioning[index] = pos
            self.oi_history[index] = {
                "call_oi": pos.get("call_oi"),
                "put_oi": pos.get("put_oi"),
                "spot": float(spot) if spot is not None else None,
                "ts": now.isoformat(),
            }
            logging.info(format_option_positioning(index, pos))

    def _maybe_fetch_flows(self) -> None:
        """Refresh daily FII/DII net flows off-thread (log-only, fail-open)."""
        if not getattr(self.cfg, "soft_observability", False):
            return
        today = now_ist().date()
        if self._last_flow_attempt_date == today or self._flows_inflight:
            return
        self._last_flow_attempt_date = today
        self._flows_inflight = True

        def _worker():
            try:
                flow = fetch_fii_dii_flows()
                if flow:
                    self.flow_snapshot = flow
                    logging.info(format_flows(flow))
            except Exception as exc:
                logging.debug("FII/DII fetch failed (fail-open): %s", exc)
            finally:
                self._flows_inflight = False

        try:
            threading.Thread(target=_worker, name="flows-fetch",
                             daemon=True).start()
        except Exception:
            self._flows_inflight = False

    def _warmup(self, index: str, notify: bool = True) -> bool:
        """Load recent 15m history so EMA50 / ADX are valid at the first live bar.

        Returns True on success, False when no history came back. `notify`
        controls the blocking startup push: the heartbeat re-prime passes
        False (the ntfy worker is running by then, and a mid-session failure
        is not the "no signals until 60 candles" case the startup alert
        describes - the old series is kept).
        """
        token = self.spot_token[index]
        rows = self._fetch_history(token, index, continuous=False)
        if not rows:
            logging.error("Warm-up failed for %s. Indicators will need %d live "
                          "candles (about %.1f sessions) before any signal.",
                          index, self.cfg.min_candles, self.cfg.min_candles / 25.0)
            self._short_history_warned.add(index)      # one alert is enough
            self._day_warmup_misses += 1
            self._warmup_ok[index] = False
            if notify:
                # Blocking push, not _notify: this runs inside initialize(),
                # before start() creates the ntfy worker, so a queued message
                # would be dropped if start() then fails - exactly when the
                # alert matters.
                ntfy_send(f"[WARMUP] {self.tag or 'bot'} {index} history "
                          f"unavailable after {self.cfg.warmup_retries} attempts "
                          f"- no signals until {self.cfg.min_candles} live "
                          f"candles accumulate; it retries at the next service "
                          f"start.",
                          tag=self.tag, retries=2, sleep=1.0)
            return False

        # Apply under the lock: _warmup now also runs from the heartbeat (gap /
        # reconnect re-prime) concurrently with the ticker thread, so the swap of
        # candles + indicators must be atomic. The network fetch above stays
        # OUTSIDE the lock so a slow re-fetch never blocks live ticks.
        with self.lock:
            df = pd.DataFrame(rows).rename(columns={"date": "start"})
            df["start"] = pd.to_datetime(df["start"])
            if getattr(df["start"].dt, "tz", None) is not None:
                df["start"] = df["start"].dt.tz_localize(None)
            df = df.set_index("start")[["open", "high", "low", "close"]]
            now = now_ist()
            today = now.date()
            # Previous session close for live gap computation: strictly a bar
            # from before today. On a mid-session restart today's bars are in
            # the history, so the last row overall is today's price, not the
            # prior close.
            prior = df[df.index.date < today]
            self._prev_close[index] = None
            if len(prior):
                try:
                    prev_close_val = float(prior["close"].iloc[-1])
                    self._prev_close[index] = prev_close_val
                    logging.debug("Warm-up %s: prev_close=%.2f from %s",
                                  index, prev_close_val, prior.index[-1])
                except (IndexError, ValueError, TypeError):
                    self._prev_close[index] = None
            # Today's open from today's first bar, so live soft gap fields work
            # immediately after a mid-session restart instead of waiting for a
            # day-boundary candle that may already have passed.
            today_rows = df[df.index.date == today]
            try:
                self._today_open[index] = (
                    float(today_rows["open"].iloc[0])
                    if len(today_rows) else None)
            except (IndexError, ValueError, TypeError):
                self._today_open[index] = None
            # Mid-session restart: Kite's history already contains the in-progress
            # 15m bar. Hand it to CandleBuilder as `current` so the next tick resumes
            # it; otherwise the first live bar is a duplicate of the same bucket and
            # every EMA/ADX/ATR value for the rest of the day is computed on it.
            #
            # Session hours are checked explicitly (is_session_start alone is not
            # enough: its 15:15 upper bound is inside the 15:15-15:30 bucket).
            last_start = df.index[-1].to_pydatetime()
            in_session = dtime(9, 15) <= now.time() < dtime(15, 30)
            resumed_current = None
            if in_session and last_start <= now < last_start + timedelta(minutes=15):
                row = df.iloc[-1]
                resumed_current = {
                    "start": last_start,
                    "open": float(row["open"]), "high": float(row["high"]),
                    "low": float(row["low"]), "close": float(row["close"]),
                }
                df = df.iloc[:-1]
                logging.info("Warm-up %s: resumed the in-progress %s bar.",
                             index, last_start.strftime("%H:%M"))

            # prime() clears the builder (and with it `current`), so the in-progress
            # bar has to be attached AFTER priming.
            count = self.candles[index].prime(df)
            if resumed_current is not None:
                self.candles[index].current = resumed_current
            self.indicator_df[index] = compute_indicators(self.candles[index].closed_dataframe())

            last = self.indicator_df[index].index[-1] if not self.indicator_df[index].empty else "n/a"
            logging.info("Warm-up: primed %d candles for %s (last: %s), ADX available: %s",
                         count, index, last,
                         bool(self.indicator_df[index]["ADX_14"].notna().any()))
            # Warm-up bars are already exchange OHLC; mark the last one reconciled
            # so the heartbeat does not re-fetch it.
            self._last_reconciled[index] = (
                self.candles[index].candles[-1]["start"]
                if self.candles[index].candles else None)
            self._warmup_ok[index] = True
        return True

    # ------------------------------------------------------------ rule 7
    def _update_rule7(self, curr: pd.Series, index: str) -> None:
        if self.force_paper:
            self.execution_mode[index] = "PAPER"
            return

        adx = curr.get("ADX_14")
        if adx is None or pd.isna(adx):
            return

        if adx > self.cfg.adx_heavy and not self.active_heavy_trend[index]:
            self.active_heavy_trend[index] = True
            self.execution_mode[index] = "PAPER"
            self.paper_win_count[index] = 0
            logging.info("[RULE 7] %s ADX %.2f > %.0f -> PAPER mode.",
                         index, adx, self.cfg.adx_heavy)
        elif adx < self.cfg.adx_calm and self.active_heavy_trend[index]:
            self.active_heavy_trend[index] = False
            self.execution_mode[index] = "LIVE"
            self.paper_win_count[index] = 0
            logging.info("[RULE 7] %s ADX %.2f < %.0f -> LIVE mode.",
                         index, adx, self.cfg.adx_calm)

    # -------------------------------------------------------------- ticks
    def on_tick(self, tick: dict) -> None:
        token = tick.get("instrument_token")
        price = tick.get("last_price")
        ts = tick.get("timestamp") or now_ist()
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        if ts.tzinfo is not None:
            ts = ts.astimezone(IST).replace(tzinfo=None)

        # Route the tick to the index it belongs to. Every configured index
        # (including SENSEX when enabled) gets its own spot token; hard-coding
        # NIFTY/BANKNIFTY silently dropped SENSEX ticks, so it never formed a
        # candle and could never trade.
        index = next(
            (i for i in self.indices
             if self.spot_token.get(i) is not None
             and token == self.spot_token[i]),
            None,
        )
        if index is not None:
            with self.lock:
                self.last_spot_tick[index] = ts
                if price is not None and np.isfinite(price):
                    self.last_spot_price[index] = float(price)
                    # Retest tracking for the log-only confirmation flags
                    # (would_pass_retest). Never gates entries.
                    lvl = self._breakout_level[index]
                    side = self._breakout_side[index]
                    if (lvl is not None and side is not None
                            and not self._breakout_retest_seen[index]):
                        spot = float(price)
                        buf = max(1.0, spot * 0.001)
                        if side == "LONG" and spot <= lvl + buf:
                            self._breakout_retest_seen[index] = True
                            self._dbg("%s retest seen at Rs.%.2f vs breakout Rs.%.2f",
                                      index, spot, lvl)
                        elif side == "SHORT" and spot >= lvl - buf:
                            self._breakout_retest_seen[index] = True
                            self._dbg("%s retest seen at Rs.%.2f vs breakout Rs.%.2f",
                                      index, spot, lvl)
                closed = self.candles[index].add_tick(ts, price)
            if closed is not None:
                self._on_candle_close(closed, index)
            return

        if self.cfg.vix_filter and token == self.vix_token:
            if price is not None and np.isfinite(price):
                self.india_vix = float(price)
                self.last_vix_time = ts
            return

        if token in self.active_token_to_index:
            # Best bid/ask from MODE_FULL depth tick payload. Falls back to
            # tick.get("bid") / tick.get("ask") when depth is absent.
            depth = tick.get("depth") or {}
            buy = depth.get("buy") or []
            sell = depth.get("sell") or []
            raw_bid = buy[0].get("price") if buy and isinstance(buy[0], dict) \
                else tick.get("bid")
            raw_ask = sell[0].get("price") if sell and isinstance(sell[0], dict) \
                else tick.get("ask")
            bid = _valid_option_price(raw_bid)
            ask = _valid_option_price(raw_ask)
            if bid is not None or ask is not None:
                with self.lock:
                    self.last_option_depth[token] = (bid, ask)
            self._on_option_tick(self.active_token_to_index[token], price, ts)
            return
        # Unknown / unsubscribed token.

    def _dbg(self, msg: str, *args) -> None:
        """Rule-trace output, only when --debug / debug_signals is enabled."""
        if self.cfg.debug_signals:
            logging.info("[DBG] " + msg, *args)

    def _log_candle_trace(self, df: pd.DataFrame, curr: pd.Series,
                          prev: pd.Series, candle_start: datetime,
                          close_time: dtime, index: str) -> None:
        """One compact block per closed candle explaining every rule."""
        body = float(curr["body"])
        rng = float(curr["length"])
        avg8 = curr.get("avg_body_8")
        ratio = (body / float(avg8)) if avg8 is not None and not pd.isna(avg8) \
            and float(avg8) > 0 else float("nan")
        body_pct = (100.0 * body / rng) if rng else 0.0
        mc_flag = bool(curr["is_mc"])

        mc_age = None
        flags = df["is_mc"].to_numpy()
        idxs = np.flatnonzero(flags)
        if len(idxs):
            mc_age = len(df) - 1 - int(idxs[-1])

        mc_high = curr.get("active_mc_high")
        mc_low = curr.get("active_mc_low")
        mc_high_txt = f"{float(mc_high):.1f}" if not pd.isna(mc_high) else "n/a"
        mc_low_txt = f"{float(mc_low):.1f}" if not pd.isna(mc_low) else "n/a"
        ema = curr.get("ema_50")
        ema_txt = f"{float(ema):.1f}" if ema is not None and not pd.isna(ema) else "n/a"
        adx = curr.get("ADX_14")
        adx_txt = f"{float(adx):.1f}" if adx is not None and not pd.isna(adx) else "n/a"
        atr = curr.get("ATR_14")
        atr_txt = f"{float(atr):.1f}" if atr is not None and not pd.isna(atr) else "n/a"
        vix_txt = f"{self.india_vix:.2f}" if self.india_vix is not None else "n/a"
        day_cap = self.day_start_capital * self.cfg.max_daily_loss_pct

        # Position summary across all indices.
        pos_summary = ", ".join(
            f"{i}:{(self.positions[i] or {}).get('symbol', 'no')}"
            for i in self.indices
        )

        logging.info(
            "[DBG] %s %s bar | O %.1f H %.1f L %.1f C %.1f | body %.1f (%.2fx avg8 %s) "
            "%.0f%% of range | mother-candle %s",
            index, candle_start.strftime("%H:%M"), float(curr["open"]), float(curr["high"]),
            float(curr["low"]), float(curr["close"]), body, ratio,
            f"{float(avg8):.1f}" if avg8 is not None and not pd.isna(avg8) else "n/a",
            body_pct, "YES" if mc_flag else "no")

        logging.info(
            "[DBG] %s indicators | active MC high %s low %s (age %s bars) | "
            "EMA50 %s trend %s | ADX %s | ATR %s | mode %s",
            index, mc_high_txt, mc_low_txt, "n/a" if mc_age is None else mc_age,
            ema_txt, curr.get("trend"), adx_txt, atr_txt, self.execution_mode[index])

        late_from = self.cfg.late_entry_block_from
        late_blocked = late_from is not None and close_time >= late_from
        window_ok = (self.cfg.trade_start <= close_time < self.cfg.trade_end
                     and not late_blocked)
        pos = self.positions[index]
        logging.info(
            "[DBG] %s gates | time %s (%s, window %s-%s) | in_trade %s | VIX %s (%s min %.2f) | "
            "day P&L Rs.%.0f (cap Rs.-%.0f, %s)",
            index, close_time.strftime("%H:%M"), "OK" if window_ok else "BLOCKED",
            self.cfg.trade_start.strftime("%H:%M"), self.cfg.trade_end.strftime("%H:%M"),
            (pos or {}).get("symbol", "no"),
            vix_txt, ">=" if (self.india_vix is None or self.india_vix >= self.cfg.vix_min)
            else "<", self.cfg.vix_min,
            self.day_realized_pnl, day_cap,
            "HALTED" if self.trading_halted_today else "OK")

        signal, opt_type = detect_signal(curr, prev)
        if signal:
            mult = self.cfg.min_breakout_body_mult
            if mult <= 0:
                verdict = "off"
            elif np.isfinite(ratio) and ratio >= mult:
                verdict = "PASS"
            else:
                verdict = "BLOCK"
            logging.info("[DBG] %s signal | %s %s (close %s broke MC) | "
                         "body %.2fx avg8 (min %.2f) -> %s",
                         index, signal, opt_type, f"{float(curr['close']):.1f}",
                         ratio, mult, verdict)
        else:
            logging.info("[DBG] %s signal | none - %s", index,
                         explain_no_signal(curr, prev))

    def _effective_body_mult(self, index: str) -> Tuple[float, list]:
        """Effective breakout-body threshold for `index` at the current bar.

        Returns (base, []) unless --body-min-adaptive is enabled, in which
        case the soft regime snapshot refreshed by _record_soft_candle on this
        bar adjusts the threshold. Fail-open to the base threshold when any
        soft input is missing.
        """
        base = float(self.cfg.min_breakout_body_mult)
        if not getattr(self.cfg, "body_min_adaptive", False):
            return base, []
        whip = self.whiplash_latest.get(index) or {}
        arb = self.arbitrage_latest.get(index) or {}
        snap = self.constituent_impact_snapshots.get(index) or {}
        return adaptive_body_threshold(
            base,
            whiplash_level=whip.get("whiplash_level"),
            realized_vs_implied=arb.get("realized_vs_implied_ratio"),
            breadth_gap_pct=snap.get("breadth_gap_pct"),
            step=float(getattr(self.cfg, "body_min_adj_step", 0.2)),
            min_mult=float(getattr(self.cfg, "body_min_min", 0.2)),
            max_mult=float(getattr(self.cfg, "body_min_max", 1.4)),
        )

    def _signal_quality(self, index: str, side: str, ev: Optional[dict] = None) -> Tuple[str, float, list]:
        """Classify signal probability-of-profit from soft regime fields.

        Returns (label, score, reasons): POSITIVE / NEGATIVE / NEUTRAL.
        Reads whiplash, breadth, PCR, GEX, straddle IV, arb basis, option flow,
        and ADX from the in-memory soft snapshots refreshed at candle close.
        Fail-open to NEUTRAL when inputs are missing.
        """
        whip = self.whiplash_latest.get(index) or {}
        arb = self.arbitrage_latest.get(index) or {}
        snap = self.constituent_impact_snapshots.get(index) or {}
        latest = self.soft_latest.get(index, {})
        pos = self.option_positioning.get(index) or {}
        return signal_quality_class(
            side,
            whiplash_level=whip.get("whiplash_level"),
            realized_vs_implied=arb.get("realized_vs_implied_ratio"),
            breadth_divergence=latest.get("breadth_divergence"),
            breadth_gap_pct=snap.get("breadth_gap_pct"),
            pcr_oi=pos.get("pcr_oi"),
            gex_regime=classify_gex_regime(pos.get("gex_proxy_cr")),
            option_straddle_pct=arb.get("option_straddle_pct"),
            arb_basis_direction=arb.get("basis_direction"),
            option_flow_bias=arb.get("option_flow_bias"),
            adx=ev.get("adx") if ev else None,
        )

    def _on_candle_close(self, candle: dict, index: str) -> None:
        # The decision for this bar must be taken on the bar the exchange
        # published: the close we have is the last tick before the boundary,
        # and that jitter is enough to flip the mother-candle tests (see
        # reconcile_before_signal). Network work happens here, outside the
        # lock, and is bounded so the ticker thread cannot be stalled.
        try:
            self._reconcile_signal_bar(index)
        except Exception as exc:
            if _is_auth_failure(exc):
                raise
            logging.exception("[RECON] %s bar reconcile crashed; trading the "
                              "live bar.", index)
        decision = None
        with self.lock:
            df = compute_indicators(self.candles[index].closed_dataframe())
            self.indicator_df[index] = df
            if len(df) < self.cfg.min_candles:
                if index not in self._short_history_warned:
                    self._short_history_warned.add(index)
                    logging.warning("[WARMUP] %s has only %d candles buffered (need "
                                    "%d); no signals until it has enough.",
                                    index, len(df), self.cfg.min_candles)
                    # _notify is safe here: this runs on the WebSocket thread,
                    # long after start() created the worker. Queueing (never
                    # blocking the tick loop) is the right choice.
                    self._notify(f"[WARMUP] {self.tag or 'bot'} {index} has only "
                                 f"{len(df)} candles (need {self.cfg.min_candles}) "
                                 f"- not trading yet.")
                else:
                    logging.debug("Only %d candles buffered for %s, need %d.",
                                  len(df), index, self.cfg.min_candles)
                return

            curr = df.iloc[-1]
            prev = df.iloc[-2]
            atr_val = curr.get("ATR_14")
            self.index_atr[index] = (float(atr_val)
                                     if atr_val is not None and pd.notna(atr_val) else None)
            self._update_rule7(curr, index)

            # --- Breakout state for log-only confirmation flags ---
            # Tracks consecutive closes beyond the active mother-candle level
            # so would_pass_second_close / would_pass_retest can be recorded.
            # expC/expD keep entry_confirmation="none" (no gate change).
            mc_h = curr.get("active_mc_high")
            mc_l = curr.get("active_mc_low")
            close = float(curr["close"])
            if pd.notna(mc_h) and close > mc_h:
                self._breakout_close_count[index] += 1
                if self._breakout_side[index] != "LONG":
                    self._breakout_level[index] = mc_h
                    self._breakout_side[index] = "LONG"
                    self._breakout_close_count[index] = 1
                    self._breakout_retest_seen[index] = False
            elif pd.notna(mc_l) and close < mc_l:
                self._breakout_close_count[index] += 1
                if self._breakout_side[index] != "SHORT":
                    self._breakout_level[index] = mc_l
                    self._breakout_side[index] = "SHORT"
                    self._breakout_close_count[index] = 1
                    self._breakout_retest_seen[index] = False
            else:
                if self._breakout_side[index] == "LONG" and pd.notna(mc_h) \
                        and close <= mc_h:
                    self._breakout_close_count[index] = 0
                    self._breakout_side[index] = None
                    self._breakout_level[index] = None
                    self._breakout_retest_seen[index] = False
                elif self._breakout_side[index] == "SHORT" and pd.notna(mc_l) \
                        and close >= mc_l:
                    self._breakout_close_count[index] = 0
                    self._breakout_side[index] = None
                    self._breakout_level[index] = None
                    self._breakout_retest_seen[index] = False

            candle_start = df.index[-1].to_pydatetime()
            # Gap at the open: the first bar of the day's open vs the prior
            # session's last close, for regime analysis.
            if len(df) >= 2 and candle_start.date() == self.current_day:
                prev_row = df.iloc[-2]
                if prev_row.name.date() < candle_start.date():
                    try:
                        prev_close = float(prev_row["close"])
                        gap = float(curr["open"]) - prev_close
                        self._day_open_gap[index] = (
                            gap,
                            (gap / prev_close * 100.0) if prev_close else None)
                        # Capture today's open for live gap computation in
                        # soft signal fields.
                        self._today_open[index] = float(curr["open"])
                    except Exception:
                        pass
            # Failed-gap shadow arms (expD only, paper-only, log-only). Run on
            # every closed candle from 09:15 so the gap, 09:30 mother bar and
            # failure detection all work. Never touch expD entries/exits/risk;
            # each direction has its own virtual ledger. The state machine and
            # its REST quote prefetch run on a background worker so option
            # latency cannot stall the WebSocket ticker thread.
            self._enqueue_failed_gap_shadow(candle, index)
            if candle_start.time() == dtime(9, 15):
                self._dbg("%s skip %s: 09:15 opening bar (backtest skips bar 1)",
                          index, candle_start.strftime("%H:%M"))
                return                                     # backtest skips bar 1

            # Gap detection: a missing bar (e.g. 10:15 after a feed pause) leaves
            # a hole in the series, so EMA/ADX/ATR for every later bar are wrong.
            # Flag a re-prime (the heartbeat re-fetches history off this thread).
            if len(df) >= 2:
                prev_start = df.index[-2].to_pydatetime()
                interval = timedelta(minutes=self.candles[index].interval)
                if (prev_start.date() == candle_start.date()
                        and (candle_start - prev_start) > interval
                        and not self._reprime_requested[index]):
                    logging.warning("[GAP] %s missing candle(s) between %s and %s; "
                                    "requesting a history re-prime.", index,
                                    prev_start.strftime("%H:%M"),
                                    candle_start.strftime("%H:%M"))
                    self._reprime_requested[index] = True
                    self._day_missed_candles += 1

            close_time = (candle_start + timedelta(minutes=15)).time()

            if self.cfg.debug_signals:
                self._log_candle_trace(df, curr, prev, candle_start, close_time, index)

            # Soft, log-only breadth history / divergence update (never gates).
            self._record_soft_candle(index, curr, prev, df, candle_start)

            signal, opt_type = detect_signal(curr, prev)
            if not signal:
                return

            # One row per detected signal, traded or not (signals.csv), so the
            # filters can be measured offline. detect_signal is pure, so it
            # now runs BEFORE the flat/window checks: a signal that fires
            # while a position is open is logged as skipped instead of being
            # invisible (survivorship bias in the skip analysis).
            body_ratio = breakout_body_ratio(curr)
            ev = self._signal_evidence(curr, index, body_ratio)
            body_mult, body_adj = self._effective_body_mult(index)
            if getattr(self.cfg, "body_min_adaptive", False):
                body_base = float(self.cfg.min_breakout_body_mult)
                ev.update({
                    "body_min_base": body_base,
                    "body_min_eff": body_mult,
                    "body_min_delta": round(body_mult - body_base, 4),
                    "body_min_adjust": ";".join(body_adj) if body_adj else "none",
                })
            sig_base = self._signal_row_base(index, signal, opt_type,
                                             candle_start, body_ratio, ev)

            if close_time < self.cfg.trade_start or close_time >= self.cfg.trade_end:
                self._dbg("%s skip %s: outside the trade window %s-%s", index, close_time,
                          self.cfg.trade_start.strftime("%H:%M"),
                          self.cfg.trade_end.strftime("%H:%M"))
                self._append_signal_row("SKIPPED", skip_reason="window", **sig_base)
                return

            late_from = self.cfg.late_entry_block_from
            if late_from is not None and close_time >= late_from:
                logging.info("[SKIP] %s %s %s signal at %s ignored: closes at/after "
                             "%s (late-session block; truncated upside to the "
                             "%s square-off).",
                             index, signal, opt_type,
                             close_time.strftime("%H:%M"),
                             late_from.strftime("%H:%M"),
                             self.cfg.square_off.strftime("%H:%M"))
                self._append_signal_row("SKIPPED", skip_reason="late_entry",
                                        **sig_base)
                return

            pos = self.positions[index]
            if pos is not None:
                self._dbg("%s skip %s: already in a trade (%s)", index, close_time,
                          pos.get("symbol"))
                self._append_signal_row("SKIPPED", skip_reason="position_open",
                                        **sig_base)
                return

            if self.stopping:
                self._dbg("%s skip %s: bot is shutting down", index, close_time)
                self._append_signal_row("SKIPPED", skip_reason="stopping", **sig_base)
                return

            # Staleness guard: the candle only closed when the next bucket's
            # first tick arrived. If the feed gapped, `now` can be many minutes
            # past close_time, and _enter would pay the CURRENT premium for a
            # signal that is no longer actionable (stop/target sized off the
            # wrong, later price). Skip it.
            lag = (now_ist() - (candle_start + timedelta(minutes=15))).total_seconds()
            if self.cfg.max_candle_lag_seconds > 0 and lag > self.cfg.max_candle_lag_seconds:
                logging.info("[SKIP] %s %s %s signal at %s ignored: candle closed "
                             "%.0fs ago (max %.0f) - stale entry.",
                             index, signal, opt_type, close_time, lag,
                             self.cfg.max_candle_lag_seconds)
                self._append_signal_row("SKIPPED", skip_reason="lag_guard", **sig_base)
                return

            # Entry filter: a weak breakout candle (body < N x avg8) tends to
            # fail. NaN (missing average) is treated as a failure, like the
            # measured backtest, so the bot never trades an unmeasured signal.
            # body_mult is either the static config value or the adaptive
            # regime threshold computed above for the experimental arm.
            if body_mult > 0 and not (body_ratio >= body_mult):
                adj_txt = ""
                if getattr(self.cfg, "body_min_adaptive", False):
                    adj_txt = (f" [adaptive base "
                               f"{float(self.cfg.min_breakout_body_mult):.2f}, "
                               f"{ev.get('body_min_adjust', 'none')}]")
                logging.info("[SKIP] %s %s %s signal at %s ignored: breakout body "
                             "%s < %.2fx avg8 (weak breakout candle).%s",
                             index, signal, opt_type, close_time,
                             f"{body_ratio:.2f}x" if np.isfinite(body_ratio) else "n/a",
                             body_mult, adj_txt)
                self._append_signal_row("SKIPPED", skip_reason="body_filter",
                                        **sig_base)
                return

            # Volume confirmation: breakout candle volume must be >= mult x the
            # prior lookback-bar average volume. Spot index volume is 0 on Kite,
            # so this uses the front-month futures volume.
            vol_mult = self.cfg.volume_confirm_mult
            if vol_mult > 0:
                bar_vol = self._futures_volume(index, candle_start)
                prior = [v for t, v in sorted(self._fut_vol_cache[index].items())
                         if t < candle_start]
                prior = prior[-self.cfg.volume_lookback:]
                avg_vol = (sum(prior) / len(prior)) if prior else None
                if (bar_vol is None or avg_vol is None or avg_vol <= 0
                        or bar_vol < vol_mult * avg_vol):
                    logging.info("[SKIP] %s %s %s signal at %s ignored: volume "
                                 "confirmation failed (bar vol %s < %.2fx avg %s).",
                                 index, signal, opt_type, close_time,
                                 "n/a" if bar_vol is None else f"{bar_vol:.0f}",
                                 vol_mult,
                                 "n/a" if avg_vol is None else f"{avg_vol:.0f}")
                    self._append_signal_row("SKIPPED", skip_reason="volume_filter",
                                            **sig_base)
                    return

            if self.execution_mode[index] == "PAPER" and self.cfg.skip_signals_in_paper \
                    and not self.force_paper:
                logging.info("[SKIP] %s %s %s signal at %s ignored (ADX > %.0f, PAPER mode).",
                             index, signal, opt_type, close_time, self.cfg.adx_heavy)
                self._append_signal_row("SKIPPED", skip_reason="paper_mode",
                                        **sig_base)
                return

            block = self._block_reason()
            if block:
                logging.info("[SKIP] %s %s %s signal at %s ignored: %s.",
                             index, signal, opt_type, close_time, block)
                self._append_signal_row(
                    "SKIPPED",
                    skip_reason="daily_loss" if self.trading_halted_today else "vix",
                    **sig_base)
                return

            # Decide under the lock, but run the (blocking) entry OUTSIDE it:
            # _enter does a REST LTP fetch (up to quote_retries with sleeps) and
            # maybe a broker margin call. Holding self.lock across that stalled
            # _on_option_tick - the stop/target check - for the other index too.
            decision = {
                "signal": signal, "opt_type": opt_type,
                "spot_price": float(curr["close"]),
                "signal_time": candle_start, "index": index,
                "body_ratio": body_ratio,
                "evidence": ev,
            }

        if decision is not None:
            # Submit, do not run inline: _enter's REST calls would stall every
            # option tick (the stop check for BOTH indices) on the ticker
            # thread. The pool is created lazily so embedding test harnesses
            # that never call start() still work; one worker keeps margin
            # checks serial, and _enter's commit re-check covers the race.
            if self._entry_pool is None:
                self._entry_pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="entry")
            try:
                self._entry_pool.submit(self._enter_safe, **decision)
            except RuntimeError:                     # pool shut down (stop())
                logging.info("[ENTRY] %s %s signal at %s dropped: bot is "
                             "shutting down.", decision["index"],
                             decision["signal"], decision["signal_time"])

    def _enter_safe(self, **decision) -> None:
        """_enter with the failure path that the ticker thread used to provide.

        On the entry-pool worker an exception would land in a Future nobody
        reads: no log, no alert, no trade. Log it and push instead.
        """
        try:
            self._enter(**decision)
        except Exception:
            logging.exception("[ENTRY] %s %s crashed",
                              decision.get("index"), decision.get("signal"))
            self._notify(f"[ENTRY-ERR] {decision.get('index')} entry failed - "
                         f"see log")
            try:
                self._append_signal_row(
                    "ABORTED",
                    skip_reason="crash",
                    **self._signal_row_base(
                        decision.get("index"), decision.get("signal"),
                        decision.get("opt_type"), decision.get("signal_time"),
                        decision.get("body_ratio"), decision.get("evidence") or {}))
            except Exception:
                logging.exception("[ENTRY] could not log the crash row.")

    def _block_reason(self) -> Optional[str]:
        """Handbook rules 1 and 9: gates that block NEW entries (not exits)."""
        if self.cfg.daily_loss_limit and self.trading_halted_today:
            limit = self.day_start_capital * self.cfg.max_daily_loss_pct
            return (f"daily loss limit hit (day P&L Rs.{self.day_realized_pnl:,.0f}, "
                    f"limit Rs.{-limit:,.0f})")

        if self.cfg.vix_filter:
            # A stale feed is as good as no feed: _warmup_vix seeds the last
            # historical close, and _check_vix_staleness only logs. Without an
            # age check, --require-vix ("fail CLOSED") would keep trading on a
            # dead feed forever once any value had been received.
            vix_stale = (
                self.last_vix_time is not None
                and (now_ist() - self.last_vix_time).total_seconds() > 600)
            if self.india_vix is None or vix_stale:
                if self.cfg.vix_required:
                    return ("India VIX unavailable/stale and vix_required=True"
                            if self.india_vix is None else
                            "India VIX feed stale (>10 min) and vix_required=True")
            elif self.india_vix < self.cfg.vix_min:
                return f"India VIX {self.india_vix:.2f} < minimum {self.cfg.vix_min:.2f}"

        return None

    def _record_daily_pnl(self, net_pnl: float) -> None:
        """Track realized P&L for the day and trip the handbook rule-1 kill switch."""
        self.day_realized_pnl += net_pnl
        if not self.cfg.daily_loss_limit or self.trading_halted_today:
            return

        limit = self.day_start_capital * self.cfg.max_daily_loss_pct
        if self.day_realized_pnl <= -limit:
            self.trading_halted_today = True
            # Realised breach: flatten whatever is still open, not just block
            # new entries. The heartbeat drains the flag outside self.lock.
            if self.cfg.flatten_on_halt:
                self._pending_halt_flatten = True
                # The leg with the stop we just booked is _exited and skipped
                # by the stamp, so only genuinely open legs are marked.
                self._stamp_halt_legs()
            self.halt_reason = (
                f"rule 1 daily loss limit {self.cfg.max_daily_loss_pct * 100:.1f}% "
                f"(Rs.{limit:,.2f}) reached"
            )
            logging.warning("[RULE 1] Daily loss limit hit: day P&L Rs.%.2f vs limit "
                            "Rs.%.2f. No new entries until tomorrow.",
                            self.day_realized_pnl, -limit)

    # --------------------------------------------------- rule 1, portfolio MTM
    def _portfolio_equity(self) -> float:
        """Mark-to-market equity across every open position.

        The drawdown used to be priced inside _on_option_tick from the position
        whose tick had just arrived, so with two positions open the other one
        was counted as flat. On 3 Dec 2026 that reported a 5.04% max drawdown
        when the real book fell 9.17% (Rs.45,867): the two legs peaked together
        at 12:51 and the report only ever saw one of them.
        """
        equity = self.capital
        for index in self.indices:
            tr = self.positions.get(index)
            if tr is None:
                continue
            # A stale (prior-session) leg belongs to yesterday: its MTM must
            # not spend today's Rule-1 budget, mirroring the realized path
            # (affects_day=False in _exit_trade). Its eventual booking shifts
            # day_start_capital by the same amount (see _exit_trade), so
            # today's headroom is unchanged either way.
            if tr.get("stale_from"):
                continue
            token = self._option_token_for(index)
            ltp = self.last_option_ltp.get(token) if token is not None else None
            if ltp is None:
                continue
            p0 = tr["entry_premium"]
            equity += (ltp - p0) * tr["q1_lots"] * tr["lot_size"]
            if tr.get("scaled"):
                base = tr.get("scale_price") or tr.get("scale_trigger", p0)
                equity += (ltp - base) * tr["q2_lots"] * tr["lot_size"]
        return equity

    def _update_equity_curve(self) -> None:
        """Refresh the intraday equity peak/drawdown and enforce rule 1.

        Called from _on_option_tick under self.lock, so it must not call
        _square_off (which takes the same non-reentrant lock). A breach sets
        _pending_halt_flatten and the heartbeat flattens on its next pass.
        """
        equity = self._portfolio_equity()
        if equity > self._day_equity_peak:
            self._day_equity_peak = equity
        dd = self._day_equity_peak - equity
        if dd > self._day_max_dd:
            self._day_max_dd = dd
            if self._day_equity_peak > 0:
                self._day_max_dd_pct = dd / self._day_equity_peak

        # The MTM breach halts entries regardless of flatten_on_halt (that flag
        # only controls whether open positions are flattened, matching the
        # realized path in _record_daily_pnl and the CLI help text).
        if self.cfg.daily_loss_limit and not self.trading_halted_today:
            limit = self.day_start_capital * self.cfg.max_daily_loss_pct
            if equity <= self.day_start_capital - limit:
                self._trip_daily_halt(equity, limit)

    def _trip_daily_halt(self, equity: float, limit: float) -> None:
        """Rule 1 breach on open equity: halt entries and mark the book flat."""
        self.trading_halted_today = True
        # flatten_on_halt=False means "block new entries only": do not queue
        # the flatten (the realized path in _record_daily_pnl gates the same way).
        self._pending_halt_flatten = bool(self.cfg.flatten_on_halt)
        self.halt_reason = (
            f"rule 1 portfolio loss {self.cfg.max_daily_loss_pct * 100:.1f}% "
            f"(equity Rs.{equity:,.2f} vs line Rs.{self.day_start_capital - limit:,.2f})"
        )
        logging.warning(
            "[RULE 1] Portfolio equity Rs.%.2f fell through the %.1f%% daily "
            "loss line (Rs.%.2f). %s; no new entries until tomorrow.",
            equity, self.cfg.max_daily_loss_pct * 100,
            self.day_start_capital - limit,
            "Flattening the book" if self.cfg.flatten_on_halt
            else "Blocking new entries only (flatten_on_halt off)")
        self._notify(f"[HALT] Day loss limit hit | equity Rs.{equity:,.0f} | "
                     f"{'flattening open positions' if self.cfg.flatten_on_halt else 'entries blocked'}")
        self._stamp_halt_legs()

    def _stamp_halt_legs(self) -> None:
        """Freeze each open leg's mark-to-market at the moment rule 1 trips.

        Logging only: the flatten itself happens later, on the heartbeat. Until
        this existed the ledger carried just the flatten fill, so a leg that
        was green at the trip and a leg already in the red produced identical
        looking HALT_EXIT rows - a halt day could not be told apart from one
        where the book happened to be flattened at the low.

        Stamped from the same marks _portfolio_equity() prices, so the stamps
        reconcile with the equity in halt_reason. Written once: a retried
        flatten must keep the trip-time value, not re-mark it.
        """
        for index in self.indices:
            tr = self.positions.get(index)
            if tr is None or tr.get("_exited"):
                # _exited: a leg that is being booked this instant is no
                # longer open, and its last tick is the fill, not a live mark.
                continue
            if "leg_pnl_at_halt" in tr:
                continue
            token = self._option_token_for(index)
            ltp = self.last_option_ltp.get(token) if token is not None else None
            if ltp is None:
                # Unpriced at the trip. None, not 0.0, so "no mark" stays
                # distinguishable from "exactly flat".
                tr["leg_pnl_at_halt"] = None
                tr["leg_premium_at_halt"] = None
                continue
            p0 = tr["entry_premium"]
            pnl = (ltp - p0) * tr["q1_lots"] * tr["lot_size"]
            if tr.get("scaled"):
                base = tr.get("scale_price") or tr.get("scale_trigger", p0)
                pnl += (ltp - base) * tr["q2_lots"] * tr["lot_size"]
            tr["leg_pnl_at_halt"] = float(pnl)
            tr["leg_premium_at_halt"] = float(ltp)
            logging.info("[RULE 1] %s marked at the halt: Rs.%.2f vs entry "
                         "Rs.%.2f (leg P&L %s)", index, ltp, p0,
                         f"{pnl:+,.2f}")

    # -------------------------------------------------------------- entry
    def _enter(self, signal: str, opt_type: str, spot_price: float,
               signal_time: datetime, index: str,
               body_ratio: Optional[float] = None,
               evidence: Optional[dict] = None) -> None:
        ev = evidence or {}
        sig_base = self._signal_row_base(index, signal, opt_type, signal_time,
                                         body_ratio, ev)
        sid = sig_base["signal_id"]
        resolved, resolve_reason = self._resolve_atm_option(
            spot_price, opt_type, index, with_reason=True)
        if resolved is None:
            logging.warning("[ENTRY] No tradable %s option found for %s spot %.2f",
                            opt_type, index, spot_price)
            self._append_signal_row("ABORTED",
                                    skip_reason=resolve_reason or "no_contract",
                                    **sig_base)
            return
        symbol, token, lot_size, expiry, strike = resolved

        premium = self._fetch_ltp(symbol, exchange=option_exchange(index))
        if premium is None or premium <= 0:
            logging.warning("[ENTRY] No LTP for %s, skipping.", symbol)
            self._append_signal_row("ABORTED", skip_reason="no_ltp", **sig_base)
            return

        # A market buy fills at the ask, not the last traded price. Sizing, the
        # stop and the target are all derived from the real fill premium.
        # MODE_FULL depth gives the live ask; fall back to LTP + slippage when
        # depth is unavailable (e.g. before the first depth tick arrives).
        quote = premium
        slip = self.cfg.slippage_points
        entry_bid, entry_ask = self.last_option_depth.get(token, (None, None))
        entry_bid = _valid_option_price(entry_bid)
        entry_ask = _valid_option_price(entry_ask)
        if entry_ask is not None:
            premium = float(entry_ask)
            self._dbg("%s MODE_FULL fill | ask Rs.%.2f -> fill Rs.%.2f",
                      index, entry_ask, premium)
        else:
            premium = quote + slip
            if slip:
                self._dbg("%s slippage | quote Rs.%.2f + %.2f pts -> fill Rs.%.2f",
                          index, quote, slip, premium)

        # Whipsaw gate: a `sl_pct` premium stop is only ~0.4 x premium wide in spot
        # points, so a cheap option parks the stop inside the bar's own range.
        # Require the premium to be worth at least `min_premium_atr_mult` ATRs.
        atr = self.index_atr.get(index)
        # Enrich the signal row with the premium the entry path actually saw,
        # so the premium/ATR gate and the skipped-signal cost are analysable.
        sig_base["premium"] = quote
        if atr is not None and np.isfinite(float(atr)) and float(atr) > 0:
            sig_base["premium_atr"] = quote / float(atr)
        mult = self.cfg.min_premium_atr_mult
        if mult > 0 and not (atr is not None and np.isfinite(float(atr))
                             and float(atr) > 0):
            # Fail CLOSED, like the body filter: without ATR the premium gate
            # cannot be evaluated, and trading an unmeasured cheap-premium
            # signal is exactly the failure this gate exists to prevent.
            logging.info("[ENTRY] Skip %s %s: no ATR(14) available, premium gate "
                         "cannot be evaluated (fail-closed).", index, symbol)
            self._append_signal_row("ABORTED", skip_reason="premium_atr",
                                    **sig_base)
            return
        if mult > 0:
            floor = mult * atr
            implied = (self.cfg.sl_pct * premium / 0.5) / atr   # ATR width at delta 0.5
            self._dbg("%s premium gate | Rs.%.2f vs %.1f x ATR(14) %.1f = Rs.%.2f "
                      "(stop %.2f ATR at delta 0.5) -> %s",
                      index, premium, mult, atr, floor, implied,
                      "pass" if premium >= floor else "BLOCK")
            if premium < floor:
                logging.info("[ENTRY] Skip %s %s: premium Rs.%.2f < %.1f x ATR(14) "
                             "Rs.%.1f = Rs.%.2f (stop only %.2f ATR wide, inside the "
                             "bar's noise).",
                             index, symbol, premium, mult, atr, floor, implied)
                self._append_signal_row("ABORTED", skip_reason="premium_atr",
                                        **sig_base)
                return

        r_points = premium * self.cfg.sl_pct
        risk_cap = risk_for_index(index, self.cfg)
        q1_lots = int(risk_cap // (r_points * lot_size))
        self._dbg("%s sizing | %s premium Rs.%.2f lot_size %d | SL %.0f%% = Rs.%.0f/lot | "
                  "risk cap Rs.%.0f -> %d lot(s)", index, symbol, premium, lot_size,
                  self.cfg.sl_pct * 100, r_points * lot_size,
                  risk_cap, q1_lots)
        if q1_lots < 1:
            logging.info("[ENTRY] Skip %s %s: premium Rs.%.2f -> risk/lot Rs.%.0f exceeds cap.",
                         index, symbol, premium, r_points * lot_size)
            self._append_signal_row("ABORTED", skip_reason="size_cap", **sig_base)
            return

        required = premium * q1_lots * lot_size
        planned_risk = r_points * q1_lots * lot_size
        if not self._has_margin(required):
            logging.warning("[ENTRY] Skip %s %s: need Rs.%.2f premium, margin unavailable.",
                            index, symbol, required)
            self._append_signal_row("ABORTED", skip_reason="margin", **sig_base)
            return

        is_paper = self.force_paper or self.execution_mode[index] == "PAPER"

        # Commit under the lock, and re-check: the blocking fetch above ran with
        # no lock, so the heartbeat could have squared off (stopping) or another
        # path could have opened a position for this index meanwhile. Re-run the
        # Rule 1 / Rule 9 blockers too: a halt that tripped during the fetch has
        # already been flattened (and _pending_halt_flatten drained), so without
        # this recheck the queued entry would commit a zombie position on a
        # halted day that nothing flattens.
        with self.lock:
            block = self._block_reason()
            if block:
                self._dbg("%s entry aborted at commit: %s", index, block)
                self._append_signal_row(
                    "ABORTED",
                    skip_reason=("commit_halted" if self.trading_halted_today
                                 else "commit_blocked"),
                    **sig_base)
                return
            if self.stopping or self.positions[index] is not None:
                self._dbg("%s entry aborted at commit: %s", index,
                          "shutting down" if self.stopping else "position already open")
                self._append_signal_row(
                    "ABORTED",
                    skip_reason="commit_stopping" if self.stopping
                    else "commit_position_open",
                    **sig_base)
                return
            entry_ts = now_ist()
            entry_latency = (entry_ts - (signal_time + timedelta(minutes=15))) \
                .total_seconds()
            cur_bar = self.candles[index].current
            spot_entry = cur_bar.get("close") if cur_bar else None
            entry_bid, entry_ask = self.last_option_depth.get(token, (None, None))
            entry_bid = _valid_option_price(entry_bid)
            entry_ask = _valid_option_price(entry_ask)
            atr_val = atr
            premium_atr = (premium / float(atr_val)
                           if atr_val is not None and np.isfinite(float(atr_val))
                           and float(atr_val) > 0 else None)
            break_atr = None
            mc_h, mc_l, cc = ev.get("mc_high"), ev.get("mc_low"), ev.get("candle_close")
            if atr_val is not None and np.isfinite(float(atr_val)) and float(atr_val) > 0:
                if signal == "LONG" and mc_h is not None:
                    break_atr = (float(cc) - float(mc_h)) / float(atr_val)
                elif signal == "SHORT" and mc_l is not None:
                    break_atr = (float(mc_l) - float(cc)) / float(atr_val)
            self.positions[index] = {
                "entry_time": signal_time + timedelta(minutes=15),
                "signal_time": signal_time,
                "index": index,
                "symbol": symbol,
                # The real contract strike, which can be up to
                # max_strike_distance_steps away from ATM on a gapped chain -
                # not the ATM computed from spot.
                "strike": strike,
                "option_type": opt_type,
                "signal": signal,
                "expiry": expiry,
                "lot_size": lot_size,
                "entry_premium": premium,
                "q1_lots": q1_lots,
                "q2_lots": 0,
                "scaled": False,
                # Persisted (unlike scale_blocked, which is runtime-only) so
                # the ratchet keeps moving after a restart.
                "trail_armed": False,
                "armed_without_add": False,
                # Consecutive samples spot has been back inside the mother
                # candle (failed-breakout invalidation). Reset to 0 on entry.
                "mc_consec": 0,
                "scale_price": None,
                "can_scale": premium >= self.cfg.min_premium_for_scale,
                "scale_trigger": premium * (1.0 + self.cfg.scale_trigger_pct),
                "target": premium * (1.0 + self.cfg.target_pct),
                "current_sl": premium * (1.0 - self.cfg.sl_pct),
                "is_paper": is_paper,
                "mode": self.execution_mode[index],
                "vix": self.india_vix,
                "body_ratio": body_ratio,
                # Per-trade report inputs (see _write_trade_report). `signal` and
                # `signal_time` already exist above; only the missing evidence is
                # added here.
                "spot_price": spot_price,
                "quote_premium": quote,
                "slippage_entry": slip,
                "evidence": evidence or {},
                "stop_loss": premium * (1.0 - self.cfg.sl_pct),
                "target_price": premium * (1.0 + self.cfg.target_pct),
                "scale_trigger_price": premium * (1.0 + self.cfg.scale_trigger_pct),
                "target_hit": False,
                "target_hit_time": None,
                "scale_hit": False,
                "scale_hit_time": None,
                "exit_reason": "",
                "max_favorable": premium,
                "max_adverse": premium,
                # Ledger identity / reproducibility / execution quality.
                # Prefixed with a letter: a bare 12-char hex id is all digits
                # roughly 1 run in 300, and pandas then reads that column as
                # int64, so a join between the trade and path CSVs misses.
                "trade_id": "t" + uuid.uuid4().hex[:11],
                "signal_id": sid,
                "entry_ts": entry_ts,
                "entry_latency_s": entry_latency,
                "dte": (expiry - signal_time.date()).days,
                "spot_entry": spot_entry,
                "entry_bid": entry_bid,
                "entry_ask": entry_ask,
                "capital_at_entry": self.capital,
                "cash_used": required,
                "planned_risk": planned_risk,
                "premium_atr": premium_atr,
                "break_atr": break_atr,
                "max_fav_time": None,
                "max_adv_time": None,
                "stop_hit_time": None,
                "scale_quote": None,
                "scale_slip": None,
                "event_day": self.cfg.event_day,
                "event_label": self.cfg.event_label,
                "gap_at_open": (self._day_open_gap.get(index) or (None, None))[0],
                "gap_at_open_pct": (self._day_open_gap.get(index)
                                    or (None, None))[1],
            }
            self.active_token_to_index[token] = index
            self.last_option_ltp[token] = quote
            # Seed the feed clock so the heartbeat fallback does not immediately
            # re-price before the first real option tick arrives.
            self.last_option_tick[index] = now_ist()
            self._last_option_rest[index] = None

            try:
                if self.kws is not None:
                    self.kws.subscribe([token])
                    self.kws.set_mode(self.kws.MODE_FULL, [token])
            except Exception as exc:
                logging.error("[ENTRY] WebSocket subscribe failed for %s: %s", symbol, exc)
                self._reset_position(index)
                self._append_signal_row("ABORTED", skip_reason="subscribe_failed",
                                        **sig_base)
                return

            self._save_positions()

            # Shadow early-exit tracking (expD only when enabled): register
            # this trade so its ticks can be replayed through hypothetical
            # exits. Live exits are never modified.
            if self.shadow is not None:
                # Daily trade count for shadow filters (log-only).
                day_key = entry_ts.date().isoformat()
                self._shadow_daily_trade_count[day_key] = (
                    self._shadow_daily_trade_count.get(day_key, 0) + 1)
                daily_num = self._shadow_daily_trade_count[day_key]

                atr = self.index_atr.get(index)
                premium_atr = (premium / float(atr)
                               if atr is not None and np.isfinite(float(atr))
                               and float(atr) > 0 else None)
                # Fetch the opposite leg's premium for straddle tracking
                # (Quantsapp Indicator 2). Log-only: one REST call at entry.
                opp_opt_type = "PE" if opt_type == "CE" else "CE"
                opp_symbol = None
                try:
                    chain = self._option_chain(index, opp_opt_type)
                    if chain is not None:
                        expiries = sorted(chain["expiry"].dt.date.unique())
                        try:
                            expiry_date = pd.Timestamp(expiry).date()
                        except Exception:
                            expiry_date = None
                        chosen = (expiry_date
                                  if expiry_date in expiries else None)
                        if chosen is None and expiry_date is not None:
                            target_dte = (expiry_date - now_ist().date()).days
                            chosen = next(
                                (e for e in expiries
                                 if (e - now_ist().date()).days == target_dte),
                                None)
                        if chosen is not None:
                            row = chain[
                                (chain["expiry"].dt.date == chosen)
                                & (chain["strike"] == strike)]
                            if len(row):
                                opp_symbol = row.iloc[0]["tradingsymbol"]
                except Exception:
                    opp_symbol = None
                opp_premium = None
                if opp_symbol:
                    opp_premium = self._fetch_ltp(
                        opp_symbol, exchange=option_exchange(index))

                self.shadow.register(
                    trade_id=self.positions[index]["trade_id"],
                    entry_dt=entry_ts,
                    entry_premium=premium,
                    option_type=opt_type,
                    mc_high=ev.get("mc_high"),
                    mc_low=ev.get("mc_low"),
                    q1_lots=q1_lots,
                    lot_size=lot_size,
                    entry_spot=spot_price,
                    spot_atr=atr,
                    strike=strike,
                    expiry=expiry,
                    premium_atr_cap=(premium_atr is not None
                                     and premium_atr
                                     > self.cfg.shadow_premium_atr_cap),
                    body_ratio_hi=(body_ratio is not None
                                   and np.isfinite(body_ratio)
                                   and body_ratio >= self.cfg.shadow_body_ratio_hi),
                    break_atr_hi=(break_atr is not None
                                  and np.isfinite(break_atr)
                                  and break_atr >= self.cfg.shadow_break_atr_hi),
                )
                self.shadow.set_daily_trade_num(
                    self.positions[index]["trade_id"], daily_num)
                # Set straddle entry (CE + PE premiums) for Indicator 2.
                if opp_premium is not None:
                    self.shadow.set_straddle_entry(
                        self.positions[index]["trade_id"],
                        premium if opt_type == "CE" else opp_premium,
                        opp_premium if opt_type == "CE" else premium,
                        entry_ts)
                self.shadow.set_daily_trade_num(
                    self.positions[index]["trade_id"], daily_num)

            body_txt = (f"{body_ratio:.2f}x avg8"
                        if body_ratio is not None and np.isfinite(body_ratio) else "n/a")
            logging.info("[ENTRY] %s | %s | %s (%s) | %d lots @ Rs.%.2f | SL Rs.%.2f | "
                         "Target Rs.%.2f | Body %s | Slip %.2f | Scale %s | Mode %s | VIX %s%s",
                         index, signal, symbol, expiry, q1_lots, premium,
                         self.positions[index]["current_sl"], self.positions[index]["target"],
                         body_txt, slip,
                         "armed" if self.positions[index]["can_scale"] else "off",
                         self.execution_mode[index],
                         f"{self.india_vix:.2f}" if self.india_vix is not None else "n/a",
                         " [PAPER]" if is_paper else "")

        # The signal's final row in signals.csv (join on signal_id with the
        # trade ledger and the other A/B arm).
        self._append_signal_row("TRADED", **sig_base)

    def _option_chain(self, index: str, option_type: str):
        """The tradable option chain for an index (in-memory, no network)."""
        # Exchange + strike grid per index. SENSEX options live on BSE's BFO
        # segment, not NFO; everything else is NSE.
        if index == "SENSEX":
            df, segment = self.instruments_bfo, "BFO-OPT"
        else:
            df, segment = self.instruments_nfo, "NFO-OPT"
        if df.empty:
            return None
        chain = df[(df["name"] == index) &
                   (df["segment"] == segment) &
                   (df["instrument_type"] == option_type)].copy()
        if chain.empty:
            return None
        chain["expiry"] = pd.to_datetime(chain["expiry"])
        today = now_ist().date()
        chain = chain[chain["expiry"].dt.date >= today]
        return chain if not chain.empty else None

    def _pick_expiry(self, chain, index: str, option_type: str,
                     quiet: bool = False):
        """Nearest expiry that clears the DTE floor, or None if none does.

        Expiry floor: skip expiries that are too close, where a cheap premium
        parks the `sl_pct` stop inside the bar's own noise. Pick the nearest
        expiry that clears the floor. If none does, return None and let the
        caller skip the entry: falling back to the nearest (0-2 DTE) expiry
        would trade exactly the contracts the measured floor excludes.
        """
        expiries = sorted(chain["expiry"].dt.date.unique())
        today = now_ist().date()
        floor = int(self.cfg.min_days_to_expiry)
        chosen = next((e for e in expiries if (e - today).days >= floor), None)
        if chosen is None:
            if floor > 0:
                if not quiet:
                    logging.warning("[EXPIRY] %s %s: no expiry with >= %d days "
                                    "left (latest %s = %dd); skipping entry "
                                    "(no fallback below the floor).",
                                    index, option_type, floor, expiries[-1],
                                    (expiries[-1] - today).days)
                return None
            chosen = expiries[0]
        elif chosen != expiries[0] and not quiet:
            logging.info("[EXPIRY] %s %s: nearest %s (%dd) is below the %d-day "
                         "floor -> using %s (%dd).", index, option_type,
                         expiries[0], (expiries[0] - today).days, floor,
                         chosen, (chosen - today).days)
        return chosen

    def _contract_meta(self, spot_price: float, option_type: str,
                       index: str) -> dict:
        """Cheap, network-free contract metadata for the signal row.

        Gives every signal (including skipped ones) the ATM strike, the expiry
        the DTE floor would pick and the DTE, so the filter analysis has the
        same context the entry path saw. Never raises and never calls REST.
        """
        step = strike_step_for(index)
        try:
            atm = float(round(float(spot_price) / step) * step)
        except Exception:
            return {"atm_strike": None, "expiry": None, "dte": None}
        try:
            chain = self._option_chain(index, option_type)
            if chain is None:
                return {"atm_strike": atm, "expiry": None, "dte": None}
            chosen = self._pick_expiry(chain, index, option_type, quiet=True)
            if chosen is None:
                return {"atm_strike": atm, "expiry": None, "dte": None}
            return {"atm_strike": atm, "expiry": chosen,
                    "dte": int((chosen - now_ist().date()).days)}
        except Exception:
            return {"atm_strike": atm, "expiry": None, "dte": None}

    def _resolve_atm_option(self, spot_price: float, option_type: str,
                            index: str, with_reason: bool = False):
        def _ret(value, reason):
            return (value, reason) if with_reason else value

        strike_step = strike_step_for(index)
        atm = round(spot_price / strike_step) * strike_step
        chain = self._option_chain(index, option_type)
        if chain is None:
            logging.warning("No %s %s contracts in the instrument master.",
                            index, option_type)
            return _ret(None, "no_contract")

        chosen = self._pick_expiry(chain, index, option_type)
        if chosen is None:
            return _ret(None, "no_expiry")

        # Nearest strike within that expiry, but only among contracts that can
        # actually be traded. A thin chain can leave a far-OTM strike as the
        # nearest listed one (500+ points away, no bid); taking it with only a
        # warning books an untradeable position.
        #
        # The limit is a MULTIPLE of the strike step (default 4 = 200 NIFTY
        # points) on purpose. A limit of exactly one step rejects a perfectly
        # normal chain whenever the listing has a gap around ATM (weekly gaps,
        # or BANKNIFTY's 100-point grid) - that silently turns real signals into
        # no-ops and would show up as missing trades, not as an error.
        expiry = pd.Timestamp(chosen)
        expiry_chain = chain[chain["expiry"].dt.date == chosen].copy()
        expiry_chain["dist"] = (expiry_chain["strike"].astype(float) - atm).abs()
        expiry_chain = expiry_chain.sort_values("dist")
        max_dist = strike_step * self.cfg.max_strike_distance_steps
        tradable = expiry_chain[expiry_chain["dist"] <= max_dist]
        if tradable.empty:
            logging.warning(
                "[ENTRY] %s %s: no strike within %d x %d = %.0f points of ATM "
                "%.0f for %s (nearest listed is %.0f away). Skipping.",
                index, option_type, self.cfg.max_strike_distance_steps,
                strike_step, max_dist, atm, chosen,
                float(expiry_chain.iloc[0]["dist"]))
            return _ret(None, "strike_distance")
        row = tradable.iloc[0]
        if float(row["dist"]) > strike_step:
            logging.warning("Nearest usable strike %.0f is %.0f away from ATM %.0f "
                            "(%s).", float(row["strike"]), float(row["dist"]), atm,
                            index)

        lot_size = row.get("lot_size", np.nan)
        if not (pd.notna(lot_size) and int(lot_size) > 0):
            # Without a lot size the position cannot be sized or reported, so the
            # per-index fallback is the only safe answer.
            lot_size = fallback_lot_size_for(index, self.cfg.fallback_lot_size)
            logging.warning("[ENTRY] %s %s has no lot_size in the master; using "
                            "the %s fallback %d.", index, row["tradingsymbol"],
                            index, lot_size)
        else:
            lot_size = int(lot_size)

        return _ret((row["tradingsymbol"], int(row["instrument_token"]),
                     lot_size, expiry.date(), float(row["strike"])), "")

    def _available_paper_cash(self) -> float:
        """Simulated cash: running capital minus premium locked in open positions."""
        locked = 0.0
        for tr in self.positions.values():
            if not tr:
                continue
            # The scaled leg was bought at scale_price, not at entry: pricing
            # q2 at entry understates locked cash and overstates what is
            # available for the next margin check.
            leg2_px = tr.get("scale_price") or tr.get("scale_trigger") \
                or tr["entry_premium"]
            locked += (tr["entry_premium"] * tr["q1_lots"]
                       + leg2_px * tr["q2_lots"]) * tr["lot_size"]
        return self.capital - locked

    def _has_margin(self, required: float) -> bool:
        """Buying options needs the full premium up front.

        This bot is a paper trader, so the default check is against the simulated
        cash (--capital minus premium already committed). Set margin_from_broker=True
        to check the real Kite cash balance instead.
        """
        if not self.cfg.margin_check:
            return True

        if not self.cfg.margin_from_broker:
            cash = self._available_paper_cash()
            if cash < required:
                logging.warning("[MARGIN] Need Rs.%.2f, paper cash Rs.%.2f "
                                "(capital Rs.%.2f, locked in open trades Rs.%.2f).",
                                required, cash, self.capital, self.capital - cash)
                return False
            return True

        try:
            margins = self.kite.margins(segment="equity")
            available = margins.get("available", {}) or {}
            cash = max(
                float(available.get("live_balance") or 0.0),
                float(available.get("cash") or 0.0),
                float(available.get("opening_balance") or 0.0),
            )
            if cash < required:
                logging.warning("[MARGIN] Need Rs.%.2f, broker cash Rs.%.2f.", required, cash)
                return False
            return True
        except Exception as exc:
            logging.warning("[MARGIN] API unavailable (%s). %s", exc,
                            "Blocking entries." if self.cfg.strict_margin else "Allowing entry.")
            return not self.cfg.strict_margin

    def _fetch_ltp(self, symbol: str, exchange: str = "NFO",
                   attempts: Optional[int] = None) -> Optional[float]:
        # SENSEX options are on BFO, everything else on NFO. Passing the wrong
        # exchange makes Kite reject the key, which used to fail every SENSEX
        # entry, restore and square-off.
        key = f"{exchange}:{symbol}"
        tries = max(1, int(attempts if attempts is not None
                           else self.cfg.quote_retries))
        for attempt in range(1, tries + 1):
            try:
                data = self.kite.ltp([key])
                return float(data[key]["last_price"])
            except Exception as exc:
                logging.warning("LTP fetch for %s failed (attempt %d/%d): %s",
                                symbol, attempt, tries, exc)
                if attempt < tries:
                    time_mod.sleep(self.cfg.quote_retry_sleep)
        return None

    # --------------------------------------------------------------- exit
    def _on_option_tick(self, index: str, ltp: float, ts: datetime,
                        source: str = "tick") -> None:
        # A 0.0/negative print (illiquid contract, no trade yet) is not a price:
        # accepting it would stop the position out at Rs.0. The entry path
        # already rejects premium <= 0; the exit path must too.
        if ltp is None or not np.isfinite(ltp) or ltp <= 0:
            return
        with self.lock:
            tr = self.positions[index]
            if tr is None:
                return
            token = self._option_token_for(index)
            self.last_option_ltp[token] = ltp
            self.last_option_tick[index] = ts
            p0 = tr["entry_premium"]

            # Track the extremes and whether the target / scale level was ever
            # touched, for the per-trade report. With tick-driven exits a target
            # touch normally books the win on the same tick, but a restored
            # position can be re-priced above its target without having exited,
            # so record the touch explicitly rather than inferring it.
            if ltp > tr.get("max_favorable", p0):
                tr["max_favorable"] = ltp
                tr["max_fav_time"] = ts
            if ltp < tr.get("max_adverse", p0):
                tr["max_adverse"] = ltp
                tr["max_adv_time"] = ts
            if not tr.get("target_hit") and ltp >= tr.get("target_price", tr["target"]):
                tr["target_hit"] = True
                tr["target_hit_time"] = ts
            if not tr.get("scale_hit") and tr.get("can_scale") \
                    and ltp >= tr.get("scale_trigger_price",
                                      tr.get("scale_trigger", float("inf"))):
                tr["scale_hit"] = True
                tr["scale_hit_time"] = ts

            # Intraday equity curve (mark-to-market) for daily.csv's max
            # drawdown. Priced across the whole book, not just this position.
            self._update_equity_curve()

            self._maybe_sample_path(index, tr, ltp, ts)

            # Shadow early-exit + Quantsapp indicator tracking (expD only):
            # replay this tick through hypothetical exits and update straddle
            # VWAP without touching the live stop/target.
            if self.shadow is not None:
                spot = self.last_spot_price.get(index)
                if spot is not None:
                    self.shadow.on_tick(tr["trade_id"], ts, spot, ltp)
                    # Update straddle VWAP: traded leg = current tick premium,
                    # opposite leg = last known from entry (MODE_LTP has no
                    # opposite-leg subscription).
                    self.shadow.update_straddle_tick(
                        tr["trade_id"], ltp, ts)

            if tr["can_scale"] and not tr["scaled"] \
                    and not tr.get("scale_blocked") \
                    and not self.trading_halted_today \
                    and tr["scale_trigger"] <= ltp < tr["target"]:
                # Upper bound at the target: a tick that jumps from below the
                # trigger straight to (or past) the target would otherwise add
                # lots and exit them on the same tick at the same price -
                # zero P&L on the add, extra fees/slippage, a pointless margin
                # check, and a report claiming a scale-in that never ran. Such
                # a tick falls through to the target exit below as a plain WIN.
                # Floor, never exceed the configured fraction: round(0.5) is 0 in
                # Python (banker's rounding) and the old max(1,...) turned that
                # into a FULL lot, doubling a 1-lot Bank Nifty position (+100%,
                # not +50%) and mis-sizing odd lots. int() floors, so q2 <= ratio.
                # A 1-lot trade adds 0 -> Rule 8 does not trigger (half a lot is
                # not tradable); the original position keeps running.
                q2 = int(tr["q1_lots"] * self.cfg.scale_qty_ratio)
                # The trigger is a mark price; the add fills at the ask.
                entry_bid, entry_ask = self.last_option_depth.get(token, (None, None))
                entry_bid = _valid_option_price(entry_bid)
                entry_ask = _valid_option_price(entry_ask)
                if entry_ask is not None:
                    fill = float(entry_ask)
                else:
                    fill = ltp + self.cfg.slippage_points
                # The entry checks margin; the add must too, or a position could
                # commit premium the account does not have. Skip the add, keep
                # the original position running.
                need = fill * q2 * tr["lot_size"]
                if q2 < 1 or not self._has_margin(need):
                    # Decide ONCE. Without this, every later tick above the
                    # trigger re-enters this block: the "floors to 0" line
                    # repeats on every tick, and with broker margin enabled
                    # _has_margin becomes a REST call per tick on the ticker
                    # thread. A blocked add never becomes affordable intraday
                    # (cash only frees up when a position closes, and then this
                    # one is usually gone too), so re-checking buys nothing.
                    tr["scale_blocked"] = True
                    if q2 >= 1:
                        logging.warning(
                            "[SCALE] %s: need Rs.%.2f to add %d lot(s) at Rs.%.2f, "
                            "margin unavailable; keeping the original %d lot(s).",
                            index, need, q2, fill, tr["q1_lots"])
                    else:
                        logging.info(
                            "[SCALE] %s: %d lot(s) x %.2f floors to 0 add lots; "
                            "not scaling (keeping %d lot(s)).",
                            index, tr["q1_lots"], self.cfg.scale_qty_ratio,
                            tr["q1_lots"])
                    # The trigger was reached, so arm the lock + ratchet even
                    # though no lots were added: otherwise a 1-lot trade (all
                    # of expB's Bank Nifty book) keeps the fixed entry stop
                    # while every scaled trade trails. The ratchet block
                    # below lifts this lock to the trail level on this tick.
                    if self.cfg.arm_trail_without_add:
                        gain = fill - p0
                        lock = self.cfg.scale_lock_pct
                        if lock > 0:
                            candidate = p0 + lock * gain
                            basis = f"locks {lock * 100:.0f}% of the {gain:.2f} pt gain"
                        else:
                            candidate = p0
                            basis = "breakeven (no add lots to average with)"
                        if candidate > tr["current_sl"]:
                            tr["current_sl"] = candidate
                        tr["trail_armed"] = True
                        tr["armed_without_add"] = True
                        logging.info(
                            "[TRAIL] %s: trigger reached, ratchet armed "
                            "without an add; SL -> Rs.%.2f (%s).",
                            index, tr["current_sl"], basis)
                        # Persist now, like the scaled path below: without
                        # this a restart before the next tick would restore
                        # the fixed stop, and if the price has since fallen
                        # under the trigger it would never re-arm.
                        self._save_positions()
                else:
                    tr["scaled"] = True
                    tr["trail_armed"] = True
                    tr["q2_lots"] = q2
                    tr["scale_price"] = fill
                    tr["scale_quote"] = ltp
                    tr["scale_slip"] = fill - ltp
                    total_lots = tr["q1_lots"] + tr["q2_lots"]
                    gain = fill - p0
                    lock = self.cfg.scale_lock_pct
                    if lock > 0:
                        # Rule 8, profit-locking variant: keep `lock` of the scale
                        # gain, so a reversal books a small win instead of a round
                        # trip to breakeven. Never LOWER the stop here: after a
                        # restart a position armed without an add (higher lock)
                        # can re-evaluate the add at a lower tick, and an
                        # unconditional overwrite would surrender the armed lock.
                        tr["current_sl"] = max(tr["current_sl"], p0 + lock * gain)
                        basis = f"locks {lock * 100:.0f}% of the {gain:.2f} pt gain"
                    else:
                        # Rule 8: the stop moves to the COMBINED breakeven, i.e. the
                        # lot-weighted average of the two fill prices.
                        tr["current_sl"] = max(
                            tr["current_sl"],
                            (tr["q1_lots"] * p0
                             + tr["q2_lots"] * fill) / total_lots)
                        basis = "combined breakeven"
                    logging.info("[SCALED] %s +%d lots on %s @ Rs.%.2f; SL -> Rs.%.2f "
                                 "(%s on %d lots)",
                                 index, tr["q2_lots"], tr["symbol"], fill,
                                 tr["current_sl"], basis, total_lots)
                    self._save_positions()

            # Post-scale ratchet: trail the stop behind the peak gain. Arms
            # after the add fills, or (arm_trail_without_add) at the trigger
            # when no add happened, so the initial -sl_pct stop is untouched
            # until +scale_trigger_pct. A trade that runs straight to +target
            # still exits at the target; this only changes trades that give
            # ground first. `trail_armed` is persisted, so a restart resumes
            # trailing; `scaled` covers positions saved by older versions.
            if self.cfg.trail_giveback_pct > 0 \
                    and (tr["scaled"] or tr.get("trail_armed")):
                peak_gain = tr["max_favorable"] - p0
                if peak_gain > 0:
                    trail = tr["max_favorable"] - \
                        self.cfg.trail_giveback_pct * peak_gain
                    if trail > tr["current_sl"]:
                        tr["current_sl"] = trail
                        tr["trail_stop"] = trail

            # --- Failed-breakout / stagnation exits (evaluated before the stop) ---
            exit_now = None
            exit_reason = ""
            spot = self.last_spot_price.get(index)

            # 1) Mother-candle re-entry: structural invalidation of the breakout.
            if self.cfg.mc_reentry_exit and spot is not None:
                ev = tr.get("evidence") or {}
                mc_h = ev.get("mc_high"); mc_l = ev.get("mc_low")
                in_mc = False
                if tr["option_type"] == "CE" and mc_h is not None:
                    in_mc = spot <= mc_h
                elif tr["option_type"] == "PE" and mc_l is not None:
                    in_mc = spot >= mc_l
                consec = int(tr.get("mc_consec", 0)) + 1 if in_mc else 0
                tr["mc_consec"] = consec
                if consec >= self.cfg.mc_confirm_samples:
                    side_txt = "below" if tr["option_type"] == "CE" else "above"
                    exit_now = ltp
                    exit_reason = (f"mother-candle re-entry (spot back {side_txt} "
                                   f"the MC for {consec} consecutive samples)")

            # 2) Stagnation time stop: unscaled and below +1R after the time limit.
            if exit_now is None and self.cfg.stagnation_stop and not tr.get("scaled"):
                entry_ts = tr.get("entry_ts") or tr.get("entry_time")
                if entry_ts is not None and (ts - entry_ts).total_seconds() / 60.0 \
                        >= self.cfg.stagnation_minutes:
                    p0 = tr["entry_premium"]
                    sl = float(tr.get("stop_loss", p0 * (1.0 - self.cfg.sl_pct)))
                    r_pct = (p0 - sl) / p0 if p0 else 0.0
                    threshold = p0 * (1.0 + self.cfg.stagnation_mult_r * r_pct)
                    if tr.get("max_favorable", p0) < threshold:
                        exit_now = ltp
                        exit_reason = (f"stagnation stop (unscaled, below +{self.cfg.stagnation_mult_r:g}R "
                                       f"after {self.cfg.stagnation_minutes} min)")

            if exit_now is not None:
                tr["exit_reason"] = exit_reason
                tr["stop_hit_time"] = ts
                self._exit_trade(exit_now, ts, "MC_REENTRY" if "mother-candle" in exit_reason
                                 else "STAGNATION", index, exit_source=source)
                return

            if ltp <= tr["current_sl"]:
                # Name the level: after scaling the stop is no longer the
                # entry-time -sl_pct stop, and the report must not imply it is.
                tr["stop_hit_time"] = ts
                trail = tr.get("trail_stop")
                is_trail = trail is not None and \
                    abs(tr["current_sl"] - trail) < 1e-9
                if is_trail:
                    tr["exit_reason"] = (
                        f"trailing stop at Rs.{trail:.2f} (gave back "
                        f"{self.cfg.trail_giveback_pct * 100:.0f}% of the "
                        f"Rs.{tr['max_favorable'] - p0:.2f} peak gain)")
                else:
                    tr["exit_reason"] = (f"stop-loss hit at Rs.{tr['current_sl']:.2f}"
                                         + (" after scaling" if tr["scaled"]
                                            else " (locked, no add)"
                                            if tr.get("armed_without_add") else ""))
                self._exit_trade(ltp, ts,
                                 "TRAIL" if is_trail
                                 else ("SCALED_SL" if tr["scaled"] else "LOSS"),
                                 index, exit_source=source)
            elif ltp >= tr["target"]:
                tr["exit_reason"] = (f"target met at Rs.{tr['target']:.2f}"
                                     + (" after scaling" if tr["scaled"] else ""))
                self._exit_trade(ltp, ts,
                                 "SCALED_WIN" if tr["scaled"] else "WIN", index,
                                 exit_source=source)

    def _maybe_sample_path(self, index: str, tr: dict, ltp: float,
                           ts: datetime) -> None:
        """Write one premium-path row every path_sample_seconds while open.

        This is the Tier-3 series that lets a different stop / target /
        trailing rule be replayed on the same entries without new trades.
        """
        interval = self.cfg.path_sample_seconds
        if interval <= 0:
            return
        last = self._path_last_sample.get(index)
        if last is not None and (ts - last).total_seconds() < interval:
            return
        self._path_last_sample[index] = ts
        self._append_fixed_csv(self._path_csv_path, {
            "trade_id": tr.get("trade_id"),
            "signal_id": tr.get("signal_id"),
            "tag": self.tag,
            "index": index,
            "ts": ts,
            "premium": ltp,
            "spot": self.last_spot_price.get(index),
            "lots": tr["q1_lots"] + tr["q2_lots"],
            "scaled": tr["scaled"],
        }, PATH_CSV_COLUMNS)

    def _option_token_for(self, index: str) -> Optional[int]:
        tr = self.positions[index]
        if tr is None:
            return None
        # Find the token mapped to this index.
        for token, idx in self.active_token_to_index.items():
            if idx == index:
                return token
        return None

    def _exit_trade(self, exit_premium: float, exit_time: datetime,
                    outcome: str, index: str, note: str = "",
                    affects_day: bool = True,
                    exit_source: Optional[str] = None) -> None:
        tr = self.positions[index]
        if tr is None:
            return
        # Idempotence guard. heartbeat() now squares off at session_end and
        # stop() squares off again in `finally`; without this, a position that
        # was booked but not cleared (e.g. _append_log_row raised) would be
        # booked twice, double-counting the P&L.
        if tr.get("_exited"):
            logging.warning("[EXIT] %s %s already booked; ignoring a second exit.",
                            index, tr.get("symbol"))
            return

        # A position opened in an earlier session that could not be priced at
        # restore is left open (and subscribed) so a late tick can close it.
        # That close is still yesterday's trade: it must not spend today's
        # rule-1 budget or count as one of today's trades.
        stale_from = tr.get("stale_from")
        if stale_from:
            affects_day = False
            # The phrase must ALWAYS be present: _read_log re-attributes the
            # row to its entry day by matching it, and _square_off passes a
            # non-empty note ("square-off 15:25") that previously suppressed
            # it - booking yesterday's P&L into today's CSV day.
            note = (f"restored stale position from {stale_from} ({note})"
                    if note else
                    f"restored stale position from {stale_from}")

        token = self._option_token_for(index)
        total_lots = tr["q1_lots"] + tr["q2_lots"]
        lot_size = tr["lot_size"]
        p0 = tr["entry_premium"]

        # Market sell fills at the bid, below the mark that triggered the exit.
        # MODE_FULL depth gives the live bid; fall back to LTP - slippage when
        # depth is unavailable.
        slip = self.cfg.slippage_points
        exit_quote = exit_premium
        exit_bid, exit_ask = self.last_option_depth.get(token, (None, None))
        exit_bid = _valid_option_price(exit_bid)
        exit_ask = _valid_option_price(exit_ask)
        if exit_bid is not None:
            exit_premium = max(0.01, exit_bid)
        else:
            # The floor is unconditional: a fill can never be negative, and with
            # slippage off a bogus 0.0 quote must not book a Rs.0 exit.
            exit_premium = max(0.01, exit_quote - slip)
        slippage_cost = slip * 2 * total_lots * lot_size

        if not tr["scaled"]:
            gross_pnl = (exit_premium - p0) * (total_lots * lot_size)
        else:
            pnl_leg1 = (exit_premium - p0) * (tr["q1_lots"] * lot_size)
            pnl_leg2 = (exit_premium - (tr.get("scale_price") or tr["scale_trigger"])) \
                * (tr["q2_lots"] * lot_size)
            gross_pnl = pnl_leg1 + pnl_leg2

        if tr["scaled"]:
            # The two legs have different entry prices and quantities, so the
            # buy-side turnover (and stamp duty) is per leg. Charging both lots
            # at p0 overstates the fees on every scaled trade. A scaled trade
            # is THREE executed orders (entry, add, exit), so brokerage is
            # charged once for the whole trade, not once per leg.
            scale_px = tr.get("scale_price") or tr["scale_trigger"]
            comp = zerodha_friction_components(tr["q1_lots"], lot_size, p0,
                                               exit_premium, orders=1)
            add = zerodha_friction_components(tr["q2_lots"], lot_size,
                                              scale_px, exit_premium, orders=2)
            comp = {k: comp[k] + add[k] for k in comp}
        else:
            comp = zerodha_friction_components(total_lots, lot_size, p0,
                                               exit_premium)
        fees = float(sum(comp.values()))
        net_pnl = gross_pnl - fees
        # A win is a PROFIT, not an exit label. TRAIL names the level that
        # fired, and a tick can gap from above the trail stop to below entry:
        # that books a net loss and must not count as the Rule-7 paper win
        # that unlocks LIVE (EOD/HALT already required net_pnl > 0).
        is_win = outcome in ("WIN", "SCALED_WIN") or \
            (outcome in ("TRAIL", "EOD_EXIT", "HALT_EXIT") and net_pnl > 0)
        mfe = tr.get("max_favorable")
        giveback_pct = ((mfe - exit_quote) / (mfe - p0)
                        if mfe is not None and mfe > p0 else None)

        # From here on the trade is being BOOKED. Set the idempotence flag only
        # now: everything above is pure computation, and flagging at the top
        # meant a failure in the fee/P&L arithmetic left the position open but
        # permanently unbookable, because every later exit returned at the guard.
        tr["_exited"] = True

        if tr["is_paper"]:
            if is_win:
                self.paper_win_count[index] += 1
                if self.paper_win_count[index] >= 1 and not self.force_paper:
                    self.execution_mode[index] = "LIVE"
                    logging.info("[RULE 7] %s paper win recorded -> LIVE mode unlocked.", index)

        # Both modes share one simulated ledger, so paper P&L compounds into
        # capital and counts towards the rule-1 daily loss budget.
        self.realized_pnl += net_pnl
        self.capital += net_pnl
        if stale_from:
            # Yesterday's P&L lands in today's running capital (wealth is
            # wealth), but today's Rule-1 line must not move with it: shift
            # day-start capital and the equity peak by the same amount the
            # stale leg was excluded from _portfolio_equity while open.
            self.day_start_capital += net_pnl
            self._day_equity_peak += net_pnl
        # Realised capital is part of the intraday equity curve too.
        if self.capital > self._day_equity_peak:
            self._day_equity_peak = self.capital
        dd = self._day_equity_peak - self.capital
        if dd > self._day_max_dd:
            self._day_max_dd = dd
            if self._day_equity_peak > 0:
                self._day_max_dd_pct = dd / self._day_equity_peak
        if affects_day:
            # A stale position inherited from an earlier session is booked to
            # the ledger but must not consume today's rule-1 risk budget.
            self.trades_today += 1
            self._record_daily_pnl(net_pnl)

        if tr["is_paper"]:
            logging.info("[PAPER EXIT] %s | %s | %s | %d lots | Rs.%.2f -> Rs.%.2f | "
                         "Net Rs.%.2f | Fees Rs.%.2f | Slip Rs.%.2f | Balance Rs.%.2f | "
                         "Day P&L Rs.%.2f",
                         index, outcome, tr["symbol"], total_lots, p0, exit_premium,
                         net_pnl, fees, slippage_cost, self.capital,
                         self.day_realized_pnl)
        else:
            logging.info("[EXIT] %s | %s | %s | %d lots | Rs.%.2f -> Rs.%.2f | "
                         "Gross Rs.%.2f | Fees Rs.%.2f | Slip Rs.%.2f | Net Rs.%.2f | "
                         "Balance Rs.%.2f | Day P&L Rs.%.2f",
                         index, outcome, tr["symbol"], total_lots, p0, exit_premium,
                         gross_pnl, fees, slippage_cost, net_pnl, self.capital,
                         self.day_realized_pnl)

        # R is computed once, on the PLANNED risk at entry (q1 lots), so the
        # multiple is consistent across scaled/unscaled and analysable offline.
        planned_risk = float(tr.get("planned_risk") or 0.0)
        gross_r = gross_pnl / planned_risk if planned_risk > 0 else None
        net_r = net_pnl / planned_risk if planned_risk > 0 else None
        src = exit_source or tr.get("exit_source") or "unknown"
        exit_bid, exit_ask = self.last_option_depth.get(token, (None, None))
        exit_bid = _valid_option_price(exit_bid)
        exit_ask = _valid_option_price(exit_ask)
        ev = tr.get("evidence") or {}

        entry_ref = tr.get("entry_ts") or tr.get("entry_time")

        # Shadow early-exit summary (expD only): hypothetical exits replayed
        # from the path ticks, appended to the ledger as sh_* columns. Live
        # exits are never modified; these columns are empty on expB/expC.
        shadow_fields = {}
        if self.shadow is not None:
            shadow_fields = self.shadow.pop_summary(tr["trade_id"])
            # ATR trigger vs +20% trigger timing (minutes earlier = negative).
            atr_min = shadow_fields.get("sh_atr_trigger_min")
            scale_hit_time = tr.get("scale_hit_time")
            entry_ref = tr.get("entry_ts") or tr.get("entry_time")
            if (atr_min is not None and shadow_fields.get("sh_atr_trigger_hit")
                    and scale_hit_time is not None and entry_ref is not None):
                scale_min = (pd.Timestamp(scale_hit_time)
                             - pd.Timestamp(entry_ref)).total_seconds() / 60.0
                shadow_fields["sh_atr_trigger_vs_20pct"] = round(
                    float(atr_min) - scale_min, 2)
        hold_s = ((exit_time - entry_ref).total_seconds()
                  if entry_ref is not None else None)
        mc_h, mc_l = ev.get("mc_high"), ev.get("mc_low")
        mc_range = (float(mc_h) - float(mc_l)
                    if mc_h is not None and mc_l is not None else None)
        sig_time = tr.get("signal_time")
        sig_dow = sig_time.weekday() if sig_time is not None else None
        sig_bucket = (f"{sig_time.hour:02d}:"
                      f"{'30' if sig_time.minute >= 30 else '00'}"
                      if sig_time is not None else None)
        expiry_day = (tr.get("dte") == 0) if tr.get("dte") is not None else None
        _entry_bid = _valid_option_price(tr.get("entry_bid"))
        _entry_ask = _valid_option_price(tr.get("entry_ask"))
        spread_entry = (_entry_ask - _entry_bid
                        if _entry_ask is not None
                        and _entry_bid is not None else None)
        spread_exit = (exit_ask - exit_bid
                       if exit_ask is not None and exit_bid is not None else None)

        self._append_log_row(
            trade_id=tr.get("trade_id"),
            signal_id=tr.get("signal_id"),
            tag=self.tag,
            code_version=self.code_version,
            config_hash=self.config_hash,
            entry_time=tr["entry_time"],
            exit_time=exit_time,
            signal_time=tr.get("signal_time"),
            entry_ts=tr.get("entry_ts"),
            entry_latency_s=tr.get("entry_latency_s"),
            mode=tr["mode"],
            is_paper=tr["is_paper"],
            index=index,
            symbol=tr["symbol"],
            strike=tr["strike"],
            option_type=tr["option_type"],
            expiry=tr.get("expiry"),
            dte=tr.get("dte"),
            outcome=outcome,
            lots=total_lots,
            lot_size=lot_size,
            q1_lots=tr["q1_lots"],
            q2_lots=tr["q2_lots"],
            scale_price=tr.get("scale_price"),
            entry_premium=p0,
            entry_quote=tr.get("quote_premium"),
            entry_slip=tr.get("slippage_entry"),
            exit_quote=exit_quote,
            exit_slip=slip,
            entry_bid=tr.get("entry_bid"),
            entry_ask=tr.get("entry_ask"),
            exit_bid=exit_bid,
            exit_ask=exit_ask,
            exit_premium=exit_premium,
            gross_pnl=gross_pnl,
            fees=fees,
            net_pnl=net_pnl,
            balance=self.capital,
            scaled=tr["scaled"],
            scale_hit=tr.get("scale_hit"),
            scale_hit_time=tr.get("scale_hit_time"),
            target_hit=tr.get("target_hit"),
            target_hit_time=tr.get("target_hit_time"),
            stop_initial=tr.get("stop_loss"),
            target_price=tr.get("target_price"),
            scale_trigger_price=tr.get("scale_trigger_price"),
            planned_risk=planned_risk,
            gross_r=gross_r,
            net_r=net_r,
            max_favorable=tr.get("max_favorable"),
            max_fav_time=tr.get("max_fav_time"),
            max_adverse=tr.get("max_adverse"),
            max_adv_time=tr.get("max_adv_time"),
            trail_stop=tr.get("trail_stop"),
            trail_armed=bool(tr.get("trail_armed") or tr.get("scaled")),
            armed_without_add=bool(tr.get("armed_without_add")),
            mfe_at_exit=mfe,
            giveback_pct=giveback_pct,
            leg_pnl_at_halt=tr.get("leg_pnl_at_halt"),
            leg_premium_at_halt=tr.get("leg_premium_at_halt"),
            exit_reason=tr.get("exit_reason"),
            exit_source=src,
            capital_at_entry=tr.get("capital_at_entry"),
            cash_used=tr.get("cash_used"),
            spot_signal=tr.get("spot_price"),
            spot_entry=tr.get("spot_entry"),
            premium_atr=tr.get("premium_atr"),
            break_atr=tr.get("break_atr"),
            trend=ev.get("trend"),
            adx=ev.get("adx"),
            atr=ev.get("atr"),
            ema_50=ev.get("ema_50"),
            mc_high=ev.get("mc_high"),
            mc_low=ev.get("mc_low"),
            candle_open=ev.get("candle_open"),
            candle_high=ev.get("candle_high"),
            candle_low=ev.get("candle_low"),
            candle_close=ev.get("candle_close"),
            vix=tr.get("vix"),
            slippage=slippage_cost,
            body_ratio=tr.get("body_ratio"),
            fee_brokerage=comp["brokerage"],
            fee_stt=comp["stt"],
            fee_exchange=comp["exchange_txn"],
            fee_stamp=comp["stamp_duty"],
            fee_sebi=comp["sebi_charges"],
            fee_gst=comp["gst"],
            hold_duration_s=hold_s,
            stop_hit_time=tr.get("stop_hit_time"),
            mc_range=mc_range,
            expiry_day=expiry_day,
            dow=sig_dow,
            time_bucket=sig_bucket,
            scale_quote=tr.get("scale_quote"),
            scale_slip=tr.get("scale_slip"),
            spread_entry=spread_entry,
            spread_exit=spread_exit,
            gap_at_open=tr.get("gap_at_open"),
            gap_at_open_pct=tr.get("gap_at_open_pct"),
            event_day=tr.get("event_day"),
            event_label=tr.get("event_label"),
            note=note,
            **shadow_fields,
        )

        # Human-readable per-trade report, written before the position is
        # cleared so it can use the full trade dict.
        if self.cfg.trade_report:
            try:
                self._write_trade_report(tr, index, outcome, exit_time,
                                         exit_premium, gross_pnl, fees,
                                         net_pnl, slippage_cost, note)
            except Exception:
                logging.exception("Could not write the trade report for %s.",
                                  tr.get("symbol"))

        self._unsubscribe_active_option(index)
        # Clear the position even if the ledger write failed, otherwise a second
        # exit path would book the same trade twice. The failure is logged by
        # _append_log_row; the idempotence guard above is the backstop.
        try:
            self._reset_position(index)
        except Exception:
            logging.exception("[EXIT] Could not clear the %s position after "
                              "booking; forcing it flat.", index)
            self.positions[index] = None
            self.active_token_to_index.clear()
            self.last_option_ltp.clear()

        self._notify(
            f"[{outcome}] {index} {tr['symbol']} | Net Rs.{net_pnl:,.0f} | "
            f"Balance Rs.{self.capital:,.0f} | Day P&L Rs.{self.day_realized_pnl:,.0f}"
        )

    def _reset_position(self, index: str) -> None:
        # Capture the token BEFORE clearing the position: _option_token_for()
        # reads self.positions, so the old ordering popped the wrong key and
        # leaked the last LTP forever.
        token = self._option_token_for(index)
        self.positions[index] = None
        self._path_last_sample[index] = None
        if token is not None:
            self.last_option_ltp.pop(token, None)
            self.last_option_depth.pop(token, None)
            self.active_token_to_index.pop(token, None)
        self._save_positions()

    def _unsubscribe_active_option(self, index: str) -> None:
        token = self._option_token_for(index)
        if token is None or self.kws is None:
            return
        try:
            self.kws.unsubscribe([token])
        except Exception as exc:
            logging.debug("Unsubscribe %s failed: %s", token, exc)

    # ---------------------------------------------------------- persistence
    # Keys that are runtime-only and must never reach the state file. `_exited`
    # is the idempotence flag for _exit_trade: persisting it would make a
    # restored position permanently unbookable, because every later exit returns
    # immediately at the guard. `scale_blocked` is the "decided once" flag for
    # the scale-in: restoring it would freeze the decision from before a
    # restart (e.g. cash was short at 10:20, the service restarted at 11:00
    # with cash free), so a restored position re-evaluates it.
    # Per-process lifecycle flags, never restored: they describe what this
    # process did, and a restart must re-derive them. leg_pnl_at_halt is a mark
    # from the halt that already happened; a restored position must be stamped
    # by the current session's flatten, not inherit a stale mark.
    _RUNTIME_ONLY_KEYS = ("_exited", "scale_blocked",
                          "leg_pnl_at_halt", "leg_premium_at_halt")

    @staticmethod
    def _json_safe(val):
        """Recursively convert a value to something json.dump accepts.

        The report's `evidence` is a nested dict of indicator values. A numpy
        scalar hidden inside it makes json.dump raise, and _save_positions then
        silently stops persisting EVERY open position for the rest of the
        session - which is how a restart lost two live trades on 27 Nov.
        """
        if isinstance(val, datetime):
            return {"__dt__": val.isoformat()}
        if isinstance(val, date):
            return {"__date__": val.isoformat()}
        if isinstance(val, np.bool_):
            return bool(val)
        if isinstance(val, np.integer):
            return int(val)
        if isinstance(val, np.floating):
            return float(val)
        if isinstance(val, dict):
            return {str(k): LivePaperTrader._json_safe(v)
                    for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [LivePaperTrader._json_safe(v) for v in val]
        return val

    def _position_to_json(self, tr: dict) -> dict:
        """JSON-safe copy of one position (datetime/date/numpy aware).

        Runtime-only keys (see _RUNTIME_ONLY_KEYS) are dropped: they describe
        the in-memory lifecycle, not the trade, and restoring them corrupts the
        next session. Everything else, including the report's `evidence`, is
        kept so a mid-trade restart still produces a complete report.
        """
        out = {}
        for key, val in tr.items():
            if key in self._RUNTIME_ONLY_KEYS:
                continue
            if key.startswith("_"):
                continue
            out[key] = self._json_safe(val)
        return out

    @staticmethod
    def _position_from_json(raw: dict) -> dict:
        out = {}
        for key, val in raw.items():
            # Never resurrect runtime flags from an older state file.
            if key in LivePaperTrader._RUNTIME_ONLY_KEYS or key.startswith("_"):
                continue
            if isinstance(val, dict) and "__dt__" in val:
                out[key] = datetime.fromisoformat(val["__dt__"])
            elif isinstance(val, dict) and "__date__" in val:
                out[key] = date.fromisoformat(val["__date__"])
            else:
                out[key] = val
        out.setdefault("_exited", False)
        return out

    def _save_positions(self) -> None:
        """Mirror open positions to disk so a restart can resume them.

        Without this, a SIGTERM/restart silently forgets every open trade: on
        27 Nov 2026 systemd killed the process at 15:08 and the new process
        believed it was flat, leaving two positions unmanaged and unbooked.
        """
        try:
            # Hold the lock while snapshotting AND serialising. The ticker thread
            # mutates these position dicts in _on_option_tick / _exit_trade; a
            # concurrent add/remove during iteration raises "dict changed size",
            # which the except below would swallow - silently skipping persistence
            # for EVERY open position (the 27 Nov failure mode). RLock is
            # reentrant, so the entry/exit/scale callers that already hold it are
            # fine.
            with self.lock:
                open_positions = {}
                for index, tr in self.positions.items():
                    if tr is None:
                        continue
                    data = self._position_to_json(tr)
                    token = self._option_token_for(index)
                    if token is not None and token in self.last_option_ltp:
                        data["last_ltp"] = float(self.last_option_ltp[token])
                    open_positions[index] = data

                if not open_positions:
                    if os.path.exists(self.state_file):
                        os.remove(self.state_file)
                    return

                payload = {"saved_at": now_ist().isoformat(),
                           "positions": open_positions}
                tmp = self.state_file + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2, sort_keys=True)
                os.replace(tmp, self.state_file)
                self._last_position_save = now_ist()
        except Exception as exc:
            logging.error("Could not persist open positions to %s: %s",
                          self.state_file, exc)

    def _restore_open_positions(self) -> None:
        """Resume (or book) positions left open by a killed/restarted process.

        A same-day position is re-adopted with its stop, target and scale state
        intact; start() re-subscribes its option token. A position from an
        earlier session cannot be held, so it is booked at the best price
        available rather than silently disappearing from the ledger.
        """
        if not os.path.exists(self.state_file):
            return
        try:
            with open(self.state_file, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception as exc:
            logging.error("[RESTORE] Could not read %s: %s", self.state_file, exc)
            return

        today = now_ist().date()
        raw_positions = payload.get("positions") or {}
        # Pre-load EVERY saved position before booking/adopting any of them.
        # Booking a stale position mid-loop calls _exit_trade ->
        # _reset_position -> _save_positions, which snapshots self.positions;
        # with per-iteration assignment it wrote only the positions assigned
        # so far (or deleted the state file when none were), silently dropping
        # the rest if the process died before the next heartbeat save.
        parsed = {}
        for index, raw in raw_positions.items():
            if index not in self.positions:
                logging.warning("[RESTORE] Ignoring unknown index %s in %s.",
                                index, self.state_file)
                continue
            tr = self._position_from_json(raw)
            tr.setdefault("q2_lots", 0)
            tr.setdefault("scaled", False)
            parsed[index] = tr
            self.positions[index] = tr

        adopted = 0
        for index, tr in parsed.items():
            raw = raw_positions[index]
            symbol = tr.get("symbol", "?")

            token = None
            # SENSEX options live in the BFO master; NIFTY/BANKNIFTY in NFO.
            master = (self.instruments_bfo if index == "SENSEX"
                      else self.instruments_nfo)
            if not master.empty and "tradingsymbol" in master:
                row = master[master["tradingsymbol"] == symbol]
                if len(row):
                    token = int(row.iloc[0]["instrument_token"])
            if token is not None:
                self.active_token_to_index[token] = index

            ltp = self._fetch_ltp(symbol, exchange=option_exchange(index))
            stored_mark = raw.get("last_ltp")
            live_quote = ltp
            if ltp is None:
                ltp = stored_mark
            if token is not None and ltp is not None:
                self.last_option_ltp[token] = float(ltp)

            entry_day = (tr["entry_time"].date()
                         if isinstance(tr.get("entry_time"), datetime) else today)

            if entry_day != today or token is None:
                # Price it with the best information we have, in order:
                #   1. a live quote (ltp),
                #   2. the last mark the dead process ever saw (stored_mark),
                #   3. nothing -> keep the position on disk and alert a human.
                # The entry premium is deliberately NOT used: booking at entry
                # would report P&L 0 and hide the loss, which is exactly what
                # this branch exists to prevent.
                #
                # `token is None` also reaches here for a position opened TODAY
                # whose contract vanished from the master. That is not a stale
                # trade: it must still count against today's rule-1 budget.
                stale = entry_day != today
                price = ltp if ltp is not None else stored_mark
                if price is None:
                    if stale:
                        # Remember the session it belongs to: if a late tick
                        # closes it, _exit_trade must keep it off today's budget.
                        tr["stale_from"] = entry_day.isoformat()
                    logging.error(
                        "[RESTORE] %s %s %s; leaving it in %s for MANUAL handling. "
                        "The premium is still at risk and is NOT in the ledger.",
                        index, symbol,
                        (f"from {entry_day} has no market price and no stored mark"
                         if stale else
                         "has no instrument token in the master and no stored mark"),
                        self.state_file)
                    self._notify(f"[RESTORE] {index} {symbol} has no price and was "
                                 f"left open - handle MANUALLY")
                    continue
                basis = ("live quote" if live_quote is not None
                         else "last stored mark (no live quote)")
                if stale:
                    why = f"from {entry_day} is stale and has no live price"
                    note = (f"restored stale position from {entry_day} "
                            f"({basis}, no live price)")
                else:
                    why = "has no instrument token in the master"
                    note = f"restored position with no instrument token ({basis})"
                logging.error(
                    "[RESTORE] %s %s %s; booking it at Rs.%.2f (%s). Verify "
                    "MANUALLY if the real fill differed.",
                    index, symbol, why, float(price), basis)
                self._exit_trade(float(price), now_ist(), "EOD_EXIT", index,
                                 note=note, affects_day=not stale,
                                 exit_source="restore")
                self._notify(f"[RESTORE] {index} {symbol} booked at "
                             f"Rs.{float(price):.2f} ({basis})")
                continue

            try:
                if self.kws is not None:
                    self.kws.subscribe([token])
                    self.kws.set_mode(self.kws.MODE_FULL, [token])
            except Exception as exc:
                logging.error("[RESTORE] Could not re-subscribe %s: %s", symbol, exc)

            total_lots = tr.get("q1_lots", 0) + tr.get("q2_lots", 0)
            logging.warning(
                "[RESTORE] %s %s %d lots @ Rs.%.2f (SL Rs.%.2f, target Rs.%.2f, "
                "scaled=%s) resumed after restart | LTP %s",
                index, symbol, total_lots, tr.get("entry_premium", 0.0),
                tr.get("current_sl", 0.0), tr.get("target", 0.0),
                tr.get("scaled"), f"Rs.{ltp:.2f}" if ltp is not None else "n/a")
            adopted += 1

        if adopted:
            self._notify(f"[RESTORE] {adopted} open position(s) resumed after restart")
        # Persist the post-restore set (adopted minus booked) now, not at the
        # next heartbeat: a death in between must not resurrect booked legs or
        # lose adopted ones.
        self._save_positions()

    # --------------------------------------------------------------- logs
    def _read_log(self) -> Optional[pd.DataFrame]:
        """Closed trades from the CSV with a `_day` column, or None if unusable."""
        try:
            if not os.path.exists(self.log_csv) or os.path.getsize(self.log_csv) == 0:
                return None
            df = pd.read_csv(self.log_csv)
        except Exception as exc:
            logging.warning("Could not read trade log %s: %s", self.log_csv, exc)
            return None
        if df.empty or "net_pnl" not in df.columns:
            return None
        df["net_pnl"] = pd.to_numeric(df["net_pnl"], errors="coerce").fillna(0.0)
        # A trade belongs to the day it CLOSED (that is when P&L is booked).
        stamp = None
        for col in ("exit_time", "entry_time"):
            if col in df.columns:
                parsed = pd.to_datetime(df[col], errors="coerce")
                stamp = parsed if stamp is None else stamp.fillna(parsed)
        df["_day"] = stamp.dt.date if stamp is not None else pd.NaT
        # A stale position discovered after a restart is booked today but really
        # belongs to the session it was opened in. Keep it off today's rule-1
        # budget, otherwise a restart can halt trading for the whole day.
        if "note" in df.columns and "entry_time" in df.columns:
            stale = df["note"].astype(str).str.contains(
                "restored stale position", na=False)
            if bool(stale.any()):
                entry_days = pd.to_datetime(df["entry_time"],
                                            errors="coerce").dt.date
                df.loc[stale, "_day"] = entry_days[stale]
        return df

    def _day_stats(self, day) -> Optional[tuple[int, float]]:
        """(trades, net P&L) for one session from the CSV, or None if unreadable."""
        df = self._read_log()
        if df is None:
            return None
        rows = df[df["_day"] == day]
        return int(len(rows)), float(rows["net_pnl"].sum())

    def _restore_state_from_log(self) -> None:
        """Rebuild capital, today's P&L, trade count and the rule-1 halt.

        The 25 Nov 15:08 restart reset the ledger to Rs.5,00,000, reported day
        P&L Rs.0 and would have allowed a second full daily-loss budget after a
        +Rs.38,280 day. The CSV already holds every closed trade, so it is the
        source of truth on startup.
        """
        df = self._read_log()
        if df is None:
            logging.info("Trade log: no closed trades yet | capital Rs.%.2f.",
                         self.capital)
            return

        total = float(df["net_pnl"].sum())
        self.capital = self.cfg.initial_capital + total
        self.realized_pnl = total

        today = self.current_day
        today_rows = df[df["_day"] == today]
        prior = df[df["_day"] < today]

        self.trades_today = int(len(today_rows))
        self.day_realized_pnl = float(today_rows["net_pnl"].sum())
        self.day_start_capital = self.capital - self.day_realized_pnl
        # A same-day restart must not inherit the pre-restore peak: start the
        # MTM curve at the day's opening capital. The first tick re-marks the
        # book and the peak follows from there.
        self._day_equity_peak = self.day_start_capital

        limit = self.day_start_capital * self.cfg.max_daily_loss_pct
        if self.cfg.daily_loss_limit and self.day_realized_pnl <= -limit:
            self.trading_halted_today = True
            if self.cfg.flatten_on_halt:
                self._pending_halt_flatten = True
            self.halt_reason = (
                f"rule 1 daily loss limit restored (day P&L "
                f"Rs.{self.day_realized_pnl:,.0f} vs -Rs.{limit:,.0f})"
            )

        logging.info(
            "Trade log: %d closed trades | balance Rs.%.2f (initial Rs.%.2f + "
            "Rs.%.2f realized) | today %d trades, day P&L Rs.%.2f | day cap Rs.%.2f%s",
            len(df), self.capital, self.cfg.initial_capital, total,
            self.trades_today, self.day_realized_pnl, -limit,
            " | RULE 1 HALT RESTORED" if self.trading_halted_today else "")

        if not prior.empty:
            last_day = prior["_day"].max()
            last_rows = prior[prior["_day"] == last_day]
            logging.info(
                "[DAY] %s closed with %d trades, day P&L Rs.%.2f, balance Rs.%.2f "
                "(from trade log)",
                last_day, len(last_rows), float(last_rows["net_pnl"].sum()),
                self.cfg.initial_capital + float(prior["net_pnl"].sum()))

    # ------------------------------------------------------- trade report
    def _trade_report_path(self) -> str:
        """Report file for this process (one per log CSV, so A/B runs do not mix)."""
        base = os.path.splitext(self.log_csv)[0]
        return base + "_trades.txt"

    def _write_trade_report(self, tr: dict, index: str, outcome: str,
                            exit_time: datetime, exit_premium: float,
                            gross_pnl: float, fees: float, net_pnl: float,
                            slippage_cost: float, note: str) -> None:
        """Append one plain-text block explaining a closed trade.

        Answers, per trade: why this option was bought (the breakout, the
        strike/expiry choice, the filters it passed), where the stop and target
        were, what actually happened (high/low water, whether the target or
        scale level was touched), why it was sold, and the P&L breakdown.
        """
        ev = tr.get("evidence") or {}
        p0 = float(tr["entry_premium"])
        lots = int(tr.get("q1_lots", 0)) + int(tr.get("q2_lots", 0))
        lot = int(tr["lot_size"])
        sl = float(tr.get("stop_loss", tr.get("current_sl", 0.0)))
        # The stop in force at exit. After a scale-in the stop moves, so the
        # entry-time stop is NOT the level that closed the trade.
        sl_now = float(tr.get("current_sl", sl))
        tgt = float(tr.get("target_price", tr.get("target", 0.0)))
        trig = float(tr.get("scale_trigger_price",
                            tr.get("scale_trigger", 0.0) or 0.0))
        hi = float(tr.get("max_favorable", p0))
        lo = float(tr.get("max_adverse", p0))
        hit_t = tr.get("target_hit_time")
        hit_s = tr.get("scale_hit_time")
        reason = tr.get("exit_reason") or note or outcome
        target_met = bool(tr.get("target_hit"))
        signal_time = tr.get("signal_time")
        # signal_time is the candle's OPEN. The entry happens on its close, 15m
        # later, so label both rather than calling the open time the close.
        signal_close = (signal_time + timedelta(minutes=15)
                        if isinstance(signal_time, datetime) else None)

        def pct(a: float, b: float) -> str:
            return f"{(a / b - 1.0) * 100:+.1f}%" if b else "n/a"

        def ts(x) -> str:
            return x.strftime("%Y-%m-%d %H:%M:%S") if isinstance(x, datetime) else str(x)

        lines = []
        lines.append("=" * 78)
        lines.append(f"TRADE {ts(tr.get('entry_time'))} -> {ts(exit_time)}  "
                     f"[{outcome}]  {index}")
        lines.append("=" * 78)
        lines.append(f"Option bought   : {tr.get('symbol')}  "
                     f"({tr.get('option_type')}, strike {tr.get('strike'):.0f}, "
                     f"expiry {tr.get('expiry')})")
        lines.append(f"Signal          : {tr.get('signal')} on the "
                     f"{ts(signal_time)} candle "
                     f"(15m; closes "
                     f"{signal_close.strftime('%H:%M') if signal_close else 'n/a'} "
                     f"IST)")
        spot = tr.get("spot_price")
        lines.append(f"Spot at signal  : "
                     + (f"Rs.{float(spot):,.2f}" if spot is not None else "n/a"))
        quote_px = tr.get("quote_premium")
        slip_entry = tr.get("slippage_entry")
        if quote_px is not None and slip_entry is not None:
            lines.append(f"Premium         : quote Rs.{float(quote_px):,.2f} "
                         f"+ slippage Rs.{float(slip_entry):.2f} "
                         f"= fill Rs.{p0:,.2f}")
        else:
            lines.append(f"Premium         : fill Rs.{p0:,.2f} "
                         f"(quote not recorded)")
        lines.append(f"Size            : {lots} lot(s) x {lot} = {lots * lot} qty "
                     f"(risk budget Rs.{risk_for_index(index, self.cfg):,.0f})")
        lines.append("")
        lines.append("WHY THIS OPTION")
        if tr.get("signal") == "LONG":
            lines.append("  - Close broke above the active mother-candle high "
                         f"Rs.{ev.get('mc_high', float('nan')):.2f}"
                         if ev.get("mc_high") is not None else
                         "  - Close broke above the active mother-candle high")
            lines.append("  - Prior close was below that high (first break), "
                         "EMA50 trend UP")
        elif tr.get("signal") == "SHORT":
            lines.append("  - Close broke below the active mother-candle low "
                         f"Rs.{ev.get('mc_low', float('nan')):.2f}"
                         if ev.get("mc_low") is not None else
                         "  - Close broke below the active mother-candle low")
            lines.append("  - Prior close was above that low (first break), "
                         "EMA50 trend DOWN")
        else:
            lines.append(f"  - Signal {tr.get('signal')}")
        if spot is not None:
            step = strike_step_for(index)
            atm = round(float(spot) / step) * step
            real = float(tr.get("strike") or 0)
            if abs(real - atm) < 1e-9:
                where = "nearest ATM"
            else:
                steps = int(round(abs(real - atm) / step))
                where = (f"{steps} step(s) from ATM (nearest tradable "
                         f"within {self.cfg.max_strike_distance_steps})")
            lines.append(f"  - Strike {real:.0f} = {where} to spot "
                         f"Rs.{float(spot):,.2f} (step {step})")
        expiry = tr.get("expiry")
        if isinstance(expiry, date) and isinstance(signal_time, datetime):
            dte = (expiry - signal_time.date()).days
            lines.append(f"  - Expiry {expiry} ({dte} day(s) out; "
                         f"min {self.cfg.min_days_to_expiry})")
        if ev.get("body_ratio") is not None:
            lines.append(f"  - Breakout body {float(ev['body_ratio']):.2f}x the "
                         f"prior 8-bar average (min {self.cfg.min_breakout_body_mult:.2f}) "
                         f"-> PASS")
        atr = ev.get("atr")
        if atr is not None and np.isfinite(float(atr)) and float(atr) > 0:
            atr = float(atr)
            lines.append(f"  - ATR(14) {atr:,.2f} index points; premium "
                         f"Rs.{p0:,.2f} = {p0 / atr:.2f}x ATR "
                         f"(min {self.cfg.min_premium_atr_mult:.1f})")
        if ev.get("adx") is not None:
            lines.append(f"  - ADX(14) {float(ev['adx']):.1f} (heavy-trend gate: "
                         f"above {self.cfg.adx_heavy:.0f} -> PAPER, "
                         f"below -> LIVE)")
        lines.append(f"  - India VIX {tr.get('vix') if tr.get('vix') is not None else 'n/a'}"
                     f" (min {self.cfg.vix_min:.1f})")
        lines.append(f"  - Mode {tr.get('mode')}"
                     f"{' (paper)' if tr.get('is_paper') else ''}")
        lines.append("")
        lines.append("LEVELS")
        lines.append(f"  Stop-loss       : Rs.{sl:,.2f}  "
                     f"({pct(sl, p0)} from entry)")
        if abs(sl_now - sl) > 1e-9:
            how_moved = ("[moved after scaling]" if tr.get("scaled")
                         else "[moved: ratchet armed at the trigger, "
                              "no add]")
            lines.append(f"  Stop at exit    : Rs.{sl_now:,.2f}  "
                         f"({pct(sl_now, p0)} from entry)  {how_moved}")
        lines.append(f"  Target          : Rs.{tgt:,.2f}  "
                     f"({pct(tgt, p0)} from entry)")
        if trig:
            lines.append(f"  Scale trigger   : Rs.{trig:,.2f}  "
                         f"({pct(trig, p0)} from entry)"
                         f"{'  [ARMED]' if tr.get('can_scale') else '  [off]'}")
        lines.append("")
        lines.append("WHAT HAPPENED")
        lines.append(f"  High water      : Rs.{hi:,.2f}  ({pct(hi, p0)})")
        lines.append(f"  Low water       : Rs.{lo:,.2f}  ({pct(lo, p0)})")
        lines.append(f"  Target met      : {'YES' if target_met else 'NO'}"
                     + (f" at {ts(hit_t)}" if hit_t else ""))
        if trig:
            lines.append(f"  Scale level hit : {'YES' if tr.get('scale_hit') else 'NO'}"
                         + (f" at {ts(hit_s)}" if hit_s else ""))
        if tr.get("scaled"):
            lines.append(f"  Scaled in       : +{tr.get('q2_lots', 0)} lot(s) at "
                         f"Rs.{float(tr.get('scale_price') or 0.0):,.2f}; "
                         f"stop moved to Rs.{sl_now:,.2f}")
        elif tr.get("armed_without_add"):
            lines.append("  Trail armed     : +20% trigger hit but no lots "
                         "added (add floors to 0 or margin); lock + ratchet "
                         f"in force, stop at Rs.{sl_now:,.2f}")
        lines.append("")
        lines.append("WHY IT WAS SOLD")
        lines.append(f"  {reason}")
        leg_pnl_halt = tr.get("leg_pnl_at_halt")
        if leg_pnl_halt is not None:
            leg_px_halt = tr.get("leg_premium_at_halt")
            state = "green" if leg_pnl_halt > 0 else (
                "red" if leg_pnl_halt < 0 else "flat")
            at_trip = (f" (mark Rs.{float(leg_px_halt):,.2f}, high water "
                       f"Rs.{hi:,.2f})" if leg_px_halt is not None else "")
            lines.append(
                f"  Halt leg state  : {state} Rs.{leg_pnl_halt:,.2f} at the "
                f"trip{at_trip}; flattened at Rs.{exit_premium:,.2f}")
        if tr.get("trail_stop") is not None and reason.startswith("trailing stop"):
            given = ((hi - exit_premium) / (hi - p0) * 100) if hi > p0 else 0.0
            lines.append(f"  Ratchet         : peak Rs.{hi:,.2f} -> exit "
                         f"Rs.{exit_premium:,.2f}; gave back {given:.1f}% of the "
                         f"peak gain (cap {self.cfg.trail_giveback_pct * 100:.0f}%)")
        if reason.startswith("stop-loss hit") and exit_premium < sl_now - 1e-9:
            # A tick can gap straight through the stop, which is why the exit
            # fill can be far below the trigger. Say so instead of leaving the
            # reader to wonder why a 112.50 stop filled at 70.
            lines.append(f"  Gap through the stop: the first tick at or below "
                         f"Rs.{sl_now:,.2f} was Rs.{exit_premium:,.2f}.")
        lines.append(f"  Exit fill       : Rs.{exit_premium:,.2f}  "
                     f"({pct(exit_premium, p0)} vs entry)")
        if note and note != reason:
            lines.append(f"  Note            : {note}")
        lines.append("")
        lines.append("P&L")
        lines.append(f"  Gross           : Rs.{gross_pnl:,.2f}")
        lines.append(f"  Fees            : Rs.{fees:,.2f}")
        lines.append(f"  Slippage        : Rs.{slippage_cost:,.2f}  "
                     f"(entry+exit, already inside gross)")
        lines.append(f"  Net             : Rs.{net_pnl:,.2f}")
        lines.append(f"  Balance         : Rs.{self.capital:,.2f}")
        lines.append("")

        path = self._trade_report_path()
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def _append_csv_row(self, path: str, row: dict) -> None:
        """Append one row to a CSV, migrating the file if new columns appear.

        Appending a wider row to an older file would silently misalign the
        columns, so a schema change rewrites the file once with the new
        column backfilled as NaN.
        """
        try:
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                pd.DataFrame([row]).to_csv(path, index=False, encoding="utf-8")
                return

            existing = None
            try:
                existing = pd.read_csv(path)
            except Exception as exc:
                logging.warning("Could not re-read %s for schema check: %s", path, exc)

            new_cols = [c for c in row if existing is not None and c not in existing.columns]
            if new_cols:
                for col in new_cols:
                    existing[col] = np.nan
                merged = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
                merged.to_csv(path, index=False, encoding="utf-8")
                logging.info("%s migrated: added column(s) %s",
                             os.path.basename(path), ", ".join(new_cols))
            else:
                # Reindex the new row to the file's actual header order. Without
                # this, appending a dict whose key order differs from the header
                # silently shifts values into the wrong columns.
                columns = (list(existing.columns) if existing is not None
                           else list(pd.read_csv(path, nrows=0).columns))
                out = pd.DataFrame([row]).reindex(columns=columns)
                out.to_csv(path, mode="a", header=False, index=False,
                           encoding="utf-8")
        except Exception as exc:
            logging.error("Could not write %s: %s", path, exc)

    def _append_fixed_csv(self, path: str, row: dict, columns: list) -> None:
        """Append to a fixed-schema CSV without re-reading the whole file.

        The premium-path and exchange-OHLC logs are written from the ticker
        thread and can hold thousands of rows, so the pandas schema-migration
        path (a full read per append) would be needlessly expensive. These
        schemas never change; unknown keys are ignored and missing keys are
        written blank.
        """
        try:
            with self._csv_lock:
                new = not os.path.exists(path) or os.path.getsize(path) == 0
                with open(path, "a", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=columns,
                                            extrasaction="ignore",
                                            restval="")
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
        except Exception as exc:
            logging.error("Could not write %s: %s", path, exc)

    def _append_log_row(self, **row) -> None:
        with self._csv_lock:
            self._append_csv_row(self.log_csv, row)

    # -------------------------------------------------- signal-level logging
    def _signal_evidence(self, curr: pd.Series, index: str,
                         body_ratio=None) -> dict:
        """Indicator snapshot of the signal candle (report + signals.csv)."""
        return {
            "mc_high": float(curr["active_mc_high"])
            if not pd.isna(curr.get("active_mc_high")) else None,
            "mc_low": float(curr["active_mc_low"])
            if not pd.isna(curr.get("active_mc_low")) else None,
            "ema_50": float(curr["ema_50"])
            if not pd.isna(curr.get("ema_50")) else None,
            "trend": curr.get("trend"),
            "adx": float(curr["ADX_14"])
            if not pd.isna(curr.get("ADX_14")) else None,
            "atr": self.index_atr.get(index),
            "body_ratio": (float(body_ratio)
                           if body_ratio is not None and np.isfinite(body_ratio)
                           else None),
            "candle_open": float(curr["open"]),
            "candle_high": float(curr["high"]),
            "candle_low": float(curr["low"]),
            "candle_close": float(curr["close"]),
        }

    def _signal_row_base(self, index: str, signal: str, opt_type: str,
                         signal_time: datetime, body_ratio, ev: dict,
                         premium: Optional[float] = None) -> dict:
        """The per-signal columns shared by signals.csv and the trade ledger.

        signal_id = index + signal-candle open time: identical on both A/B
        arms, so the two bots' ledgers join trade by trade.
        """
        mc_high = ev.get("mc_high")
        mc_low = ev.get("mc_low")
        close_dt = signal_time + timedelta(minutes=15)
        mc_range = (float(mc_high) - float(mc_low)
                    if mc_high is not None and mc_low is not None else None)
        br = body_ratio
        if br is not None and not np.isfinite(br):
            br = None
        hour, minute = signal_time.hour, signal_time.minute
        spot = ev.get("candle_close")
        atr = ev.get("atr")
        # Contract metadata is resolved in-memory (no REST) so even a skipped
        # signal records the ATM strike, expiry and DTE the entry path would
        # have used. Premium is filled in later by _enter once LTP is known.
        meta = (self._contract_meta(spot, opt_type, index)
                if spot is not None else {})
        break_atr = None
        if (atr is not None and np.isfinite(float(atr)) and float(atr) > 0
                and spot is not None):
            if signal == "LONG" and mc_high is not None:
                break_atr = (float(spot) - float(mc_high)) / float(atr)
            elif signal == "SHORT" and mc_low is not None:
                break_atr = (float(mc_low) - float(spot)) / float(atr)
        premium_atr = None
        if (premium is not None and atr is not None
                and np.isfinite(float(atr)) and float(atr) > 0):
            premium_atr = float(premium) / float(atr)
        row = {
            "signal_time": signal_time,
            "signal_close": close_dt,
            "signal_id": f"{index}:{close_dt:%Y%m%d:%H%M}",
            "tag": self.tag,
            "index": index,
            "side": signal,
            "opt_type": opt_type,
            "candle_open": ev.get("candle_open"),
            "candle_high": ev.get("candle_high"),
            "candle_low": ev.get("candle_low"),
            "candle_close": ev.get("candle_close"),
            "body_ratio": br,
            "mc_high": mc_high,
            "mc_low": mc_low,
            "mc_range": mc_range,
            "ema_50": ev.get("ema_50"),
            "trend": ev.get("trend"),
            "adx": ev.get("adx"),
            "atr": atr,
            "atm_strike": meta.get("atm_strike"),
            "expiry": meta.get("expiry"),
            "dte": meta.get("dte"),
            "break_atr": break_atr,
            "premium": premium,
            "premium_atr": premium_atr,
            "vix": self.india_vix,
            "day": close_dt.date().isoformat(),
            "dow": close_dt.weekday(),
            "time_bucket": f"{hour:02d}:{'30' if minute >= 30 else '00'}",
            "event_day": self.cfg.event_day,
            "event_label": self.cfg.event_label,
        }
        if ev.get("body_min_eff") is not None:
            row["body_min_base"] = ev.get("body_min_base")
            row["body_min_eff"] = ev.get("body_min_eff")
            row["body_min_delta"] = ev.get("body_min_delta")
            row["body_min_adjust"] = ev.get("body_min_adjust")
        try:
            # Signal quality: POSITIVE / NEGATIVE / NEUTRAL probability-of-profit
            # label derived from soft regime signals (log-only, never gates).
            sq_label, sq_score, sq_reasons = self._signal_quality(index, signal, ev)
            row["signal_quality"] = sq_label
            row["signal_quality_score"] = sq_score
            row["signal_quality_reasons"] = ";".join(sq_reasons) if sq_reasons else "none"
            soft_fields = self._soft_signal_fields(
                index, side=signal, ev=ev, candle_start=signal_time)
            row.update(soft_fields)
            latest = getattr(self, "soft_signal_latest", None)
            if isinstance(latest, dict):
                latest[index] = {
                    k: soft_fields.get(k) for k in (
                        "wick_rejection_ratio", "volume_ratio",
                        "would_pass_second_close", "would_pass_retest")
                }
        except Exception as exc:
            logging.debug("Soft signal fields failed: %s", exc)
        return row

    def _append_signal_row(self, decision: str, skip_reason: str = "",
                           **fields) -> None:
        """One row per detected signal, traded or not.

        Exactly one row per signal: SKIPPED here at detection (candle-close
        stage), or TRADED / ABORTED from the entry path once its outcome is
        known. Join on signal_id.
        """
        row = dict(fields)
        row["decision"] = decision
        row["skip_reason"] = skip_reason
        row["logged_at"] = now_ist()
        with self._csv_lock:
            self._append_csv_row(self._signals_csv_path, row)

    def _write_daily_row(self, day) -> None:
        """Upsert the one-row-per-day session summary (daily.csv).

        Keyed by day so a mid-day restart refreshes the same row instead of
        duplicating it. The infra counters (reconnects, drift, ...) are
        in-memory and reset on restart; signal/trade counts and day P&L are
        recomputed from the CSVs so they survive restarts.
        """
        try:
            day_key = day.isoformat() if hasattr(day, "isoformat") else str(day)
            signals = traded = 0
            try:
                if (os.path.exists(self._signals_csv_path)
                        and os.path.getsize(self._signals_csv_path) > 0):
                    sdf = pd.read_csv(self._signals_csv_path)
                    if not sdf.empty and "day" in sdf.columns:
                        rows = sdf[sdf["day"] == day_key]
                        signals = int(len(rows))
                        if "decision" in sdf.columns:
                            traded = int((rows["decision"] == "TRADED").sum())
            except Exception as exc:
                logging.debug("Could not count signals for %s: %s", day_key, exc)
            stats = self._day_stats(day)
            if stats is None:
                stats = (self.trades_today, self.day_realized_pnl)
            trades, day_pnl = stats
            row = {
                "day": day_key,
                "tag": self.tag,
                "session_start": self._day_session_start.isoformat(sep=" "),
                "session_end": (self._day_session_end.isoformat(sep=" ")
                                if self._day_session_end is not None else ""),
                "reconnects": self._day_reconnects,
                "forced_reconnects": self._force_reconnects_today,
                "rest_fallbacks": self._day_rest_fallbacks,
                "reprimes": self._day_reprimes,
                "warmup_misses": self._day_warmup_misses,
                "warmup_ok": bool(all(self._warmup_ok.get(i, False)
                                      for i in self.indices)),
                "missed_candles": self._day_missed_candles,
                "drift_bars": self._day_drift_bars,
                "drift_dhigh": round(self._day_drift_dhigh, 4),
                "drift_dlow": round(self._day_drift_dlow, 4),
                "reconcile_bars": self._day_reconcile_bars,
                "reconcile_misses": self._day_reconcile_misses,
                "max_drawdown": round(float(self._day_max_dd), 2),
                "max_drawdown_pct": round(float(self._day_max_dd_pct), 6),
                "signals": signals,
                "traded": traded,
                "trades": int(trades),
                "day_pnl": round(float(day_pnl), 2),
                "end_capital": round(float(self.capital), 2),
                "halted": bool(self.trading_halted_today),
                "halt_reason": self.halt_reason,
                "event_day": bool(self.cfg.event_day),
                "event_label": self.cfg.event_label,
                "last_write": now_ist().isoformat(sep=" "),
            }
            # Gap at the open, one pair of columns per configured index.
            for i in self.indices:
                gap = self._day_open_gap.get(i) or (None, None)
                row[f"gap_{i.lower()}_pts"] = (round(float(gap[0]), 2)
                                               if gap[0] is not None else None)
                row[f"gap_{i.lower()}_pct"] = (round(float(gap[1]), 4)
                                               if gap[1] is not None else None)
            # Global-index trend snapshot for Nifty movement probability.
            row.update(self._global_index_daily_row())
            # Soft observability columns for daily.csv.
            if getattr(self.cfg, "soft_observability", False):
                try:
                    row.update(self._soft_daily_row())
                except Exception as exc:
                    logging.debug("Soft daily row failed: %s", exc)
            with self._csv_lock:
                path = self._daily_csv_path
                existing = None
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    try:
                        existing = pd.read_csv(path)
                    except Exception:
                        existing = None
                if existing is not None and "day" in existing.columns \
                        and bool((existing["day"] == day_key).any()):
                    idx = existing.index[existing["day"] == day_key][0]
                    for key, val in row.items():
                        if key not in existing.columns:
                            existing[key] = np.nan
                        # A column first written as empty (or newly added in
                        # this write) is float64; assigning a string or bool
                        # (e.g. session_end, soft basis_alert) would raise
                        # "Invalid value ... for dtype 'float64'". Widen to
                        # object first. Also widen bool columns before None.
                        needs_object = (
                            (isinstance(val, (str, bool))
                             and existing[key].dtype != object)
                            or (val is None
                                and str(existing[key].dtype) == "bool"))
                        if needs_object:
                            existing[key] = existing[key].astype(object)
                        existing.at[idx, key] = val
                    existing.to_csv(path, index=False, encoding="utf-8")
                elif existing is not None:
                    pd.concat([existing, pd.DataFrame([row])],
                              ignore_index=True).to_csv(
                        path, index=False, encoding="utf-8")
                else:
                    pd.DataFrame([row]).to_csv(path, index=False,
                                               encoding="utf-8")
        except Exception as exc:
            logging.error("Could not write daily row for %s: %s", day, exc)

    # -------------------------------------------------- soft observability
    def _update_hedge_analysis(
        self,
        index: str,
        *,
        spot: Optional[float] = None,
        index_day_chg_pct: Optional[float] = None,
        gap: Optional[dict] = None,
        log: bool = False,
    ) -> dict:
        """Refresh log-only arbitrage / basket-hedge / whiplash analysis.

        Fail-open and observational: updates in-memory snapshots for CSV/log
        columns and never gates or changes any entry/exit decision.
        """
        if not getattr(self.cfg, "soft_observability", False):
            return {}
        try:
            snap = self.constituent_impact_snapshots.get(index)
            pos = self.option_positioning.get(index)
            if spot is None:
                spot = self.last_spot_price.get(index)
            if gap is None:
                gap = compute_gap_from_prev_close(
                    index,
                    daily=self._daily_closes_cache.get(index),
                    today_open=self._today_open.get(index),
                    prev_close=self._prev_close.get(index),
                )
            arb = compute_basis_arbitrage(
                index, snap, pos=pos,
                index_spot=spot,
                prev_close=self._prev_close.get(index),
                index_day_chg_pct=index_day_chg_pct,
                vix_pct=self.india_vix,
            )
            hedge = evaluate_basket_hedge(
                index, snap, pos=pos, arb=arb,
                spot=spot, vix_pct=self.india_vix,
            )
            corr = None
            try:
                other = "BANKNIFTY" if index.upper() == "NIFTY" else "NIFTY"
                corr = compute_index_correlation(index, other)
            except Exception:
                corr = None
            cal = self._calendar_context(index)
            whip = compute_whiplash_risk(
                index, snap=snap, pos=pos, arb=arb, gap=gap,
                global_bias=self.global_index_bias,
                vix_pct=self.india_vix, expiry=cal, idx_corr=corr,
                hedge=hedge,
            )
            self.arbitrage_latest[index] = arb or {}
            self.basket_hedge_latest[index] = hedge or {}
            self.whiplash_latest[index] = whip or {}
            if log:
                if arb:
                    logging.info(format_basis_arbitrage(index, arb))
                if hedge:
                    logging.info(format_basket_hedge(index, hedge))
                if whip and (whip.get("whiplash_level") != "LOW"
                             or float(whip.get("whiplash_score") or 0.0) >= 15.0):
                    logging.info(format_whiplash(index, whip))
                elif whip:
                    logging.debug(format_whiplash(index, whip))
            # Paper-only cost/benefit/P&L tracker for the candidate hedge.
            try:
                self._update_shadow_hedge(
                    index, hedge, spot=spot, vix_pct=self.india_vix,
                    log=log, now=now_ist())
            except Exception as exc:
                logging.debug("Shadow hedge update failed for %s: %s", index, exc)
            return {
                "arb": arb, "hedge": hedge, "whiplash": whip,
                "gap": gap, "corr": corr,
            }
        except Exception as exc:
            logging.debug("Hedge/whiplash analysis failed for %s: %s",
                          index, exc)
            return {}

    def _shadow_hedge_notional(self) -> float:
        """Per-index proxy notional: equal share of day-start capital."""
        try:
            cap = float(self.day_start_capital or self.capital or 0.0)
            n = max(1, len(self.indices))
            return max(0.0, cap / n)
        except Exception:
            return 0.0

    def _shadow_hedge_context(self) -> dict:
        """Aggregate paper shadow hedge cost/benefit and P&L impact."""
        try:
            active_map = getattr(self, "shadow_hedge_active", {}) or {}
            active = [p for p in active_map.values()
                      if isinstance(p, dict) and p]
            closed = getattr(self, "shadow_hedge_closed_history", []) or []
            return compute_hedge_overlay_impact(
                active, closed,
                actual_day_pnl=getattr(self, "day_realized_pnl", 0.0),
                actual_total_pnl=getattr(self, "realized_pnl", 0.0),
                day_start_capital=getattr(self, "day_start_capital", None))
        except Exception as exc:
            logging.debug("Shadow hedge context failed: %s", exc)
            return {}

    def _update_shadow_hedge(self, index: str, hedge: Optional[dict], *,
                             spot: Optional[float],
                             vix_pct: Optional[float],
                             log: bool = False,
                             now: Optional[datetime] = None) -> dict:
        """Mark/open the paper-only shadow hedge. Never gates or trades."""
        if not getattr(self.cfg, "soft_observability", False):
            return {}
        try:
            ts = now or now_ist()
            spot_f = float(spot) if spot is not None else None
            if spot_f is None or not np.isfinite(spot_f) or spot_f <= 0:
                return {}
            vix_f = (float(vix_pct) if vix_pct is not None
                     and np.isfinite(float(vix_pct)) else None)
            latest: dict = {}
            active_map = getattr(self, "shadow_hedge_active", None)
            if active_map is None:
                active_map = {i: None for i in self.indices}
                self.shadow_hedge_active = active_map
            latest_map = getattr(self, "shadow_hedge_latest", None)
            if latest_map is None:
                latest_map = {i: {} for i in self.indices}
                self.shadow_hedge_latest = latest_map
            closed_hist = getattr(self, "shadow_hedge_closed_history", None)
            if closed_hist is None:
                closed_hist = []
                self.shadow_hedge_closed_history = closed_hist
            active = active_map.get(index)
            if active:
                marked = mark_shadow_hedge(active, spot=spot_f, vix_pct=vix_f,
                                           now=ts)
                if marked is not None:
                    if marked.get("expired"):
                        closed = close_shadow_hedge(
                            active, spot=spot_f, vix_pct=vix_f, now=ts,
                            reason="expiry")
                        if closed is not None:
                            closed_hist.append(closed)
                            active_map[index] = None
                            latest = closed
                            if log:
                                logging.info(format_shadow_hedge(
                                    index, closed, self._shadow_hedge_context()))
                    else:
                        active_map[index] = marked
                        latest = marked
                        if log:
                            logging.info(format_shadow_hedge(
                                index, marked, self._shadow_hedge_context()))
            if active_map.get(index) is None:
                hedge_d = hedge if isinstance(hedge, dict) else {}
                if hedge_d.get("hedged_basket_makes_sense"):
                    opened = open_shadow_hedge(
                        index, hedge_d, spot=spot_f, vix_pct=vix_f,
                        notional_rupees=self._shadow_hedge_notional(), now=ts)
                    if opened is not None:
                        marked = mark_shadow_hedge(
                            opened, spot=spot_f, vix_pct=vix_f, now=ts) or opened
                        active_map[index] = marked
                        latest = marked
                        if log:
                            logging.info(format_shadow_hedge(
                                index, marked, self._shadow_hedge_context()))
            if latest:
                latest_map[index] = latest
            return latest
        except Exception as exc:
            logging.debug("Shadow hedge update failed for %s: %s", index, exc)
            return {}

    def _close_shadow_hedges(self, reason: str = "session_end",
                             now: Optional[datetime] = None) -> None:
        """Liquidate paper shadow hedges at session end/shutdown (fail-open)."""
        try:
            ts = now or now_ist()
            active_map = getattr(self, "shadow_hedge_active", None) or {}
            spot_map = getattr(self, "last_spot_price", None) or {}
            for index in list(active_map):
                active = active_map.get(index)
                if not active:
                    continue
                spot = (spot_map.get(index)
                        or active.get("mark_spot") or active.get("entry_spot"))
                closed = close_shadow_hedge(
                    active, spot=spot,
                    vix_pct=getattr(self, "india_vix", None)
                    or active.get("mark_vix")
                    or active.get("entry_vix"), now=ts, reason=reason)
                # Clear the active slot BEFORE aggregating/logging so the
                # closed position is not counted twice (active + closed).
                self.shadow_hedge_active[index] = None
                if closed is not None:
                    self.shadow_hedge_closed_history.append(closed)
                    self.shadow_hedge_latest[index] = closed
                    logging.info(format_shadow_hedge(
                        index, closed, self._shadow_hedge_context()))
        except Exception as exc:
            logging.debug("Close shadow hedges failed: %s", exc)

    def _record_soft_candle(self, index: str, curr: pd.Series, prev: pd.Series,
                            df: pd.DataFrame, candle_start: datetime) -> None:
        """Update log-only soft breadth history and divergence at candle close."""
        if not getattr(self.cfg, "soft_observability", False):
            return
        try:
            snap = self.constituent_impact_snapshots.get(index)
            hist = self.constituent_breadth_history.setdefault(
                index, deque(maxlen=max(SOFT_BREADTH_WINDOWS)))
            if self._last_breadth_history_key.get(index) != candle_start:
                self._last_breadth_history_key[index] = candle_start
                if snap is not None and snap.get("breadth_pct") is not None:
                    hist.append(float(snap["breadth_pct"]))
                else:
                    hist.append(float("nan"))
            # Index day change vs the prior session's last close (fallback bar open).
            prior_close = None
            try:
                dates = df.index.date
                idx = np.where(dates < candle_start.date())[0]
                if len(idx) > 0:
                    prior_close = float(df.iloc[int(idx[-1])]["close"])
            except Exception:
                prior_close = None
            ref = prior_close if prior_close else float(curr.get("open", 0.0))
            index_chg = ((float(curr["close"]) - ref) / ref * 100.0
                         if ref else 0.0)
            breadth = (float(snap["breadth_pct"])
                       if snap is not None and snap.get("breadth_pct") is not None
                       else None)
            divergence = ""
            if breadth is not None:
                if index_chg > 0 and breadth < 50.0:
                    divergence = "index_up_breadth_weak"
                elif index_chg < 0 and breadth > 50.0:
                    divergence = "index_down_breadth_strong"
                elif index_chg > 0 and breadth > 50.0:
                    divergence = "aligned_up"
                elif index_chg < 0 and breadth < 50.0:
                    divergence = "aligned_down"
                else:
                    divergence = "flat"
            valid_hist = [v for v in hist if np.isfinite(v)]
            ma_vals = {}
            for window in SOFT_BREADTH_WINDOWS:
                ma_vals[window] = (float(np.mean(valid_hist[-window:]))
                                   if len(valid_hist) >= min(window, len(hist))
                                   else None)
            latest = {
                "index_day_chg_pct": index_chg,
                "breadth_divergence": divergence,
                "breadth_ma3": ma_vals.get(3),
                "breadth_ma5": ma_vals.get(5),
                "breadth_history_n": len(valid_hist),
                "alerts": [],
            }
            if divergence in ("index_up_breadth_weak",
                              "index_down_breadth_strong"):
                latest["alerts"].append(divergence)
            if snap is not None and snap.get("breadth_weight_divergence"):
                latest["alerts"].append("ew_ff_breadth_divergence")
            self.soft_latest[index] = latest
            # Log-only relative-value / basket-hedge / whiplash monitor.
            self._update_hedge_analysis(
                index, spot=float(curr["close"]),
                index_day_chg_pct=index_chg, log=True)
            if latest["alerts"]:
                logging.info(
                    "[SOFT] %s %s close %s | breadth %s | EW/FF gap %s | "
                    "ex-top5 %s | MA3 %s MA5 %s | alerts=%s",
                    index, candle_start.strftime("%H:%M"),
                    f"{float(curr['close']):.1f}",
                    "n/a" if breadth is None else f"{breadth:.1f}%",
                    ("n/a" if snap is None or snap.get("breadth_gap_pct") is None
                     else f"{float(snap['breadth_gap_pct']):+.1f}pp"),
                    ("n/a" if snap is None or snap.get("breadth_ex_top5_pct") is None
                     else f"{float(snap['breadth_ex_top5_pct']):.1f}%"),
                    "n/a" if latest["breadth_ma3"] is None
                    else f"{latest['breadth_ma3']:.1f}%",
                    "n/a" if latest["breadth_ma5"] is None
                    else f"{latest['breadth_ma5']:.1f}%",
                    ",".join(latest["alerts"]))
        except Exception as exc:
            logging.debug("Soft candle observability failed for %s: %s", index, exc)

    def _calendar_context(self, index: str) -> dict:
        """Soft expiry / rebalance calendar context (in-memory, no network)."""
        today = now_ist().date()
        out = {
            "nearest_expiry": "", "days_to_expiry": None,
            "is_expiry_day": False, "is_monthly_expiry": False,
            "days_to_monthly_expiry": None,
        }
        try:
            df = self.instruments_nfo
            if df is not None and not df.empty and index in ("NIFTY", "BANKNIFTY"):
                chain = df[(df["name"] == index) &
                           (df["segment"] == "NFO-OPT")]
                expiries = pd.to_datetime(chain["expiry"], errors="coerce").dropna()
                out.update(expiry_calendar(expiries.tolist(), today=today))
        except Exception as exc:
            logging.debug("Expiry calendar failed for %s: %s", index, exc)
        try:
            out.update(rebalance_window(today))
        except Exception:
            out.update({"rebalance_window": False, "rebalance_phase": "",
                        "rebalance_days": None, "rebalance_date": ""})
        return out

    def _soft_signal_fields(self, index: str, *, side: Optional[str] = None,
                            ev: Optional[dict] = None,
                            candle_start: Optional[datetime] = None) -> dict:
        """Log-only soft columns attached to every signals.csv row."""
        out: dict = {}
        try:
            snap = self.constituent_impact_snapshots.get(index)
            latest = self.soft_latest.get(index, {})
            alerts = list(latest.get("alerts") or [])
            out.update({
                "breadth_divergence": latest.get("breadth_divergence") or "",
                "index_day_chg_pct": latest.get("index_day_chg_pct"),
                "breadth_ma3": latest.get("breadth_ma3"),
                "breadth_ma5": latest.get("breadth_ma5"),
            })
            if snap is not None:
                out.update({
                    "ff_breadth_pct": snap.get("ff_breadth_pct"),
                    "breadth_gap_pct": snap.get("breadth_gap_pct"),
                    "breadth_weight_divergence": snap.get(
                        "breadth_weight_divergence"),
                    "breadth_ex_top5_pct": snap.get("breadth_ex_top5_pct"),
                    "ff_move_ex_top5_pct": snap.get("ff_move_ex_top5_pct"),
                    "constituent_dispersion_pct": snap.get("dispersion_pct"),
                    "weight_coverage_pct": snap.get("weight_coverage"),
                    "top5_weight_pct": snap.get("top5_weight_pct"),
                    "top5_impact_pp": snap.get("top5_impact_pp"),
                    "rest_impact_pp": snap.get("rest_impact_pp"),
                })
                sectors = snap.get("sectors") or []
                if sectors:
                    pos = [s for s in sectors if s["impact_pp"] > 0][:2]
                    neg = [s for s in sectors if s["impact_pp"] < 0]
                    neg = sorted(neg, key=lambda s: s["impact_pp"])[:2]
                    out["sector_top_pos"] = ", ".join(
                        f"{s['sector']} {s['impact_pp']:+.2f}pp" for s in pos)
                    out["sector_top_neg"] = ", ".join(
                        f"{s['sector']} {s['impact_pp']:+.2f}pp" for s in neg)
                breakouts = self.constituent_breakouts.get(index, {}) or {}
                long_syms = [s for s, d in breakouts.items()
                             if d.get("direction") == "LONG"]
                short_syms = [s for s, d in breakouts.items()
                              if d.get("direction") == "SHORT"]
                out["const_breakout_long_count"] = len(long_syms)
                out["const_breakout_short_count"] = len(short_syms)
                out["const_breakout_symbols"] = ", ".join(
                    f"{s}:{d.get('direction')}"
                    for s, d in breakouts.items() if d.get("mc_breakout"))
                daily = snap.get("daily_regime") or {}
                if daily:
                    out.update({
                        "daily_ad_line": daily.get("ad_line"),
                        "daily_mcclellan": daily.get("mcclellan_osc"),
                        "daily_new_highs_52w": daily.get("new_highs_52w"),
                        "daily_new_lows_52w": daily.get("new_lows_52w"),
                        "daily_pct_above_200dma": daily.get("pct_above_200dma"),
                        "daily_regime_asof": daily.get("asof"),
                    })
            out.update({
                "global_asia_move_pct": getattr(self, "global_index_asia_pct", None),
                "global_asia_prob": getattr(self, "global_index_asia_prob", None),
                "global_asia_bias": getattr(self, "global_index_asia_bias", "NEUTRAL"),
            })
            pos = self.option_positioning.get(index) or {}
            if pos:
                out.update({
                    "pcr_oi": pos.get("pcr_oi"),
                    "gex_proxy_cr": pos.get("gex_proxy_cr"),
                    "option_call_oi": pos.get("call_oi"),
                    "option_put_oi": pos.get("put_oi"),
                    "option_expiry": pos.get("expiry"),
                    "oi_buildup": pos.get("oi_buildup"),
                    "oi_change_pct": pos.get("oi_change_pct"),
                    "spot_change_pct": pos.get("spot_change_pct"),
                    "option_straddle_pct": pos.get("atm_straddle_pct"),
                    "option_straddle_chg_pct": pos.get("option_straddle_chg_pct"),
                    "option_oi_chg_pct": pos.get("option_oi_chg_pct"),
                    "option_spot_chg_pct": pos.get("option_spot_chg_pct"),
                    "option_straddle_direction": pos.get(
                        "option_straddle_direction"),
                    "option_move_major": pos.get("option_move_major"),
                    "option_move_reasons": pos.get("option_move_reasons"),
                })
                if pos.get("oi_buildup"):
                    alerts.append(f"oi_buildup_{pos.get('oi_buildup')}")
                if pos.get("option_move_major"):
                    alerts.append("option_move_major")
            arb = self.arbitrage_latest.get(index) or {}
            if arb:
                out.update({
                    "arb_basis_pp": arb.get("basis_pp"),
                    "arb_basis_pts": arb.get("basis_pts"),
                    "arb_basis_direction": arb.get("basis_direction"),
                    "arb_basis_alert": arb.get("basis_alert"),
                    "arb_opportunity": arb.get("arb_opportunity"),
                    "arb_basket_ff_move_pct": arb.get("basket_ff_move_pct"),
                    "arb_weight_coverage_pct": arb.get("weight_coverage_pct"),
                    "option_flow_bias": arb.get("option_flow_bias"),
                    "option_vs_basket_divergence": arb.get(
                        "option_vs_basket_divergence"),
                    "option_straddle_pct": arb.get("option_straddle_pct"),
                    "option_implied_daily_pct": arb.get(
                        "option_implied_daily_pct"),
                    "realized_vs_implied_ratio": arb.get(
                        "realized_vs_implied_ratio"),
                })
                if arb.get("basis_alert"):
                    alerts.append(f"basis_{arb.get('basis_direction')}")
                div = arb.get("option_vs_basket_divergence")
                if div in ("option_bullish_basket_weak",
                           "option_bearish_basket_strong"):
                    alerts.append(div)
            # P2 volatility-timing soft signal for long-premium entries
            # (log-only; never gates or alters any order).
            vt = classify_vol_timing(
                realized_vs_implied=arb.get("realized_vs_implied_ratio"),
                option_straddle_pct=(
                    arb.get("option_straddle_pct")
                    if arb.get("option_straddle_pct") is not None
                    else (pos.get("atm_straddle_pct")
                          if isinstance(pos, dict) else None)),
            )
            out.update(vt)
            hedge = self.basket_hedge_latest.get(index) or {}
            if hedge:
                out.update({
                    "basket_signal": hedge.get("basket_signal"),
                    "hedge_instrument": hedge.get("hedge_instrument"),
                    "hedge_ratio_proxy": hedge.get("hedge_ratio_proxy"),
                    "hedge_cost_pct": hedge.get("hedge_cost_pct"),
                    "hedge_cost_vs_expected": hedge.get(
                        "hedge_cost_vs_expected"),
                    "put_hedge_cost_pct": hedge.get("put_hedge_cost_pct"),
                    "call_hedge_cost_pct": hedge.get("call_hedge_cost_pct"),
                    "hedge_verdict": hedge.get("hedge_verdict"),
                    "hedged_basket_makes_sense": hedge.get(
                        "hedged_basket_makes_sense"),
                    "hedge_basis_risk": hedge.get("basis_risk"),
                    "hedge_basis_risk_dispersion_pct": hedge.get(
                        "basis_risk_dispersion_pct"),
                    "hedge_plan": hedge.get("hedge_plan"),
                    "hedge_option_move_major": hedge.get("option_move_major"),
                    "hedge_option_move_reasons": hedge.get(
                        "option_move_reasons"),
                })
                if hedge.get("hedged_basket_makes_sense"):
                    alerts.append("hedged_basket_candidate")
                if hedge.get("option_move_major"):
                    alerts.append("basket_on_"
                                  f"{hedge.get('hedge_verdict') or 'option_move'}")
            shadow = (getattr(self, "shadow_hedge_latest", {}) or {}).get(index) or {}
            if shadow:
                shadow_closed = str(shadow.get("status", "")).upper() == "CLOSED"
                shadow_pnl = (shadow.get("realized_pnl_rupees") if shadow_closed
                              else shadow.get("hedge_pnl_rupees"))
                out.update({
                    "shadow_hedge_status": shadow.get("status"),
                    "shadow_hedge_instrument": shadow.get("hedge_instrument"),
                    "shadow_hedge_option_type": shadow.get("option_type"),
                    "shadow_hedge_side": shadow.get("side"),
                    "shadow_hedge_strike": shadow.get("strike"),
                    "shadow_hedge_notional_rupees": shadow.get(
                        "notional_rupees"),
                    "shadow_hedge_cost_rupees": shadow.get(
                        "entry_premium_rupees"),
                    "shadow_hedge_cost_pct": shadow.get("entry_cost_pct"),
                    "shadow_hedge_value_rupees": (
                        shadow.get("exit_value_rupees") if shadow_closed
                        else shadow.get("market_value_rupees")),
                    "shadow_hedge_benefit_rupees": (
                        shadow.get("realized_benefit_rupees") if shadow_closed
                        else shadow.get("hedge_benefit_rupees")),
                    "shadow_hedge_position_pnl_rupees": shadow_pnl,
                    "shadow_hedge_position_pnl_pct_notional": (
                        shadow.get("realized_pnl_pct_notional") if shadow_closed
                        else shadow.get("hedge_pnl_pct_notional")),
                    "shadow_hedge_underlying_move_pct": shadow.get(
                        "underlying_move_pct"),
                    "shadow_hedge_entry_verdict": shadow.get("entry_verdict"),
                    "shadow_hedge_close_reason": shadow.get("close_reason"),
                })
                if not shadow_closed:
                    alerts.append("shadow_hedge_active")
                if shadow_pnl is not None and float(shadow_pnl) > 0:
                    alerts.append("shadow_hedge_profitable")
            impact = self._shadow_hedge_context()
            if impact:
                out.update({
                    "shadow_hedge_cost_total_rupees": impact.get(
                        "shadow_hedge_cost_rupees"),
                    "shadow_hedge_cost_total_pct_capital": impact.get(
                        "shadow_hedge_cost_pct_capital"),
                    "shadow_hedge_benefit_total_rupees": impact.get(
                        "shadow_hedge_benefit_rupees"),
                    "shadow_hedge_benefit_total_pct_capital": impact.get(
                        "shadow_hedge_benefit_pct_capital"),
                    "shadow_hedge_net_benefit_rupees": impact.get(
                        "shadow_hedge_net_benefit_rupees"),
                    "shadow_hedge_benefit_cost_ratio": impact.get(
                        "shadow_hedge_benefit_cost_ratio"),
                    "shadow_hedge_net_pnl_rupees": impact.get(
                        "shadow_hedge_net_pnl_rupees"),
                    "shadow_hedge_net_pnl_pct_capital": impact.get(
                        "shadow_hedge_net_pnl_pct_capital"),
                    "shadow_hedge_day_pnl_unhedged_rupees": impact.get(
                        "shadow_hedge_day_pnl_unhedged_rupees"),
                    "shadow_hedge_day_pnl_with_hedge_rupees": impact.get(
                        "shadow_hedge_day_pnl_with_hedge_rupees"),
                    "shadow_hedge_total_pnl_unhedged_rupees": impact.get(
                        "shadow_hedge_total_pnl_unhedged_rupees"),
                    "shadow_hedge_total_pnl_with_hedge_rupees": impact.get(
                        "shadow_hedge_total_pnl_with_hedge_rupees"),
                })
            whip = self.whiplash_latest.get(index) or {}
            if whip:
                out.update({
                    "whiplash_score": whip.get("whiplash_score"),
                    "whiplash_level": whip.get("whiplash_level"),
                    "whiplash_factors": ",".join(
                        whip.get("whiplash_factors") or []),
                    "whiplash_actions": ",".join(
                        whip.get("whiplash_actions") or []),
                    "hedge_tier": whip.get("hedge_tier"),
                    "insurance_summary": whip.get("insurance_summary"),
                    "insurance_cost_pct": whip.get("insurance_cost_pct"),
                    "put_insurance_cost_pct": whip.get(
                        "put_insurance_cost_pct"),
                    "call_insurance_cost_pct": whip.get(
                        "call_insurance_cost_pct"),
                })
                if whip.get("whiplash_level") in ("ELEVATED", "HIGH"):
                    alerts.append(f"whiplash_{whip.get('whiplash_level')}")
            flow = self.flow_snapshot or {}
            if flow:
                out.update({
                    "fii_net_cr": flow.get("fii_net_cr"),
                    "dii_net_cr": flow.get("dii_net_cr"),
                    "fii_dii_net_cr": flow.get("fii_dii_net_cr"),
                    "flows_date": flow.get("date"),
                })
            cal = self._calendar_context(index)
            out.update(cal)
            # Gap from previous close (log-only, soft).
            gap = compute_gap_from_prev_close(
                index,
                daily=self._daily_closes_cache.get(index),
                today_open=self._today_open.get(index),
                prev_close=self._prev_close.get(index),
            )
            if gap:
                out["gap_pct"] = gap.get("gap_pct")
                out["gap_pts"] = gap.get("gap_pts")
                out["gap_dir"] = gap.get("gap_dir")
                abs_gap = abs(gap.get("gap_pct", 0.0) or 0.0)
                if abs_gap >= 1.0:
                    alerts.append(f"gap_{gap.get('gap_dir')}:{abs(gap.get('gap_pct', 0.0)):.1f}pct")
            # Index correlation (log-only, soft).
            other = "BANKNIFTY" if index.upper() == "NIFTY" else "NIFTY"
            corr = compute_index_correlation(index, other)
            if corr:
                out["idx_corr"] = corr.get("corr")
                out["idx_corr_regime"] = corr.get("regime")
                abs_corr = abs(corr.get("corr", 0.0) or 0.0)
                if abs_corr >= 0.7:
                    alerts.append(f"idx_corr_{corr.get('regime')}:{corr.get('corr'):.2f}")
            if cal.get("is_expiry_day"):
                alerts.append("expiry_day")
            if cal.get("is_monthly_expiry"):
                alerts.append("monthly_expiry")
            if cal.get("rebalance_window"):
                alerts.append(f"rebalance_{cal.get('rebalance_phase', 'window')}")
            breakouts = self.constituent_breakouts.get(index, {}) or {}
            for s, d in breakouts.items():
                if d.get("mc_breakout"):
                    alerts.append(f"const_breakout_{d.get('direction')}:{s}")
            # --- Reviewed log-only soft fields (screenshot framework) ---
            pos_now = self.option_positioning.get(index) or {}
            out["option_pcr_chg"] = pos_now.get("option_pcr_chg")
            out["option_gex_chg_cr"] = pos_now.get("option_gex_chg_cr")
            out["gex_regime"] = classify_gex_regime(
                pos_now.get("gex_proxy_cr"))
            vix_val = getattr(self, "india_vix", None)
            out["vix_change_pct"] = compute_vix_change_pct(
                vix_val, getattr(self, "vix_prev_close", None))
            out.update(compute_vix1d_proxy(
                vix_pct=vix_val,
                straddle_pct=pos_now.get("atm_straddle_pct"),
                dte_days=pos_now.get("dte_days")))
            intraday = None
            idf = getattr(self, "indicator_df", None)
            if isinstance(idf, dict):
                intraday = idf.get(index)
            spot = None
            if isinstance(ev, dict):
                spot = ev.get("candle_close")
            if spot is None:
                last_spots = getattr(self, "last_spot_price", None)
                if isinstance(last_spots, dict):
                    spot = last_spots.get(index)
            out.update(compute_vwap_proxy(intraday=intraday, spot=spot))
            wick = None
            if isinstance(ev, dict) and side:
                wick = compute_wick_rejection_ratio(
                    ev.get("candle_open"), ev.get("candle_high"),
                    ev.get("candle_low"), ev.get("candle_close"), side)
            out["wick_rejection_ratio"] = wick
            vol_ratio = None
            try:
                if candle_start is not None:
                    caches = getattr(self, "_fut_vol_cache", None)
                    cache = (caches.get(index) if isinstance(caches, dict)
                             else None)
                    if isinstance(cache, dict):
                        fetch = getattr(self, "_futures_volume", None)
                        bar_vol = (fetch(index, candle_start)
                                   if callable(fetch)
                                   else cache.get(candle_start))
                        prior = [v for t, v in sorted(cache.items())
                                 if t < candle_start]
                        lookback = int(getattr(
                            getattr(self, "cfg", None), "volume_lookback", 20))
                        prior = prior[-lookback:] if lookback > 0 else []
                        avg_vol = (sum(prior) / len(prior)) if prior else None
                        vol_ratio = compute_volume_ratio(bar_vol, avg_vol)
            except Exception:
                vol_ratio = None
            out["volume_ratio"] = vol_ratio
            close_count = None
            counts = getattr(self, "_breakout_close_count", None)
            if isinstance(counts, dict):
                close_count = counts.get(index)
            retest_seen = None
            retests = getattr(self, "_breakout_retest_seen", None)
            if isinstance(retests, dict) and retests.get(index) is not None:
                retest_seen = bool(retests.get(index))
            out.update(compute_confirmation_flags(close_count, retest_seen))
            out["soft_alerts"] = ",".join(dict.fromkeys(alerts))
        except Exception as exc:
            logging.debug("Soft signal fields failed for %s: %s", index, exc)
        return out

    # ------------------------------------------ failed-gap shadow arm (expD)
    def _fg_soft_fields(self, index: str) -> dict:
        """Log-only soft observability fields at failed-gap signal time.

        Fail-open: missing values are None, never block the signal.
        """
        out: dict = {}
        try:
            whip = self.whiplash_latest.get(index) or {}
            arb = self.arbitrage_latest.get(index) or {}
            pos = self.option_positioning.get(index) or {}
            snap = self.constituent_impact_snapshots.get(index) or {}
            out.update({
                "soft_whiplash_level": whip.get("whiplash_level"),
                "soft_whiplash_score": whip.get("whiplash_score"),
                "soft_realized_vs_implied": arb.get("realized_vs_implied_ratio"),
                "soft_option_straddle_pct": (
                    arb.get("option_straddle_pct")
                    if arb.get("option_straddle_pct") is not None
                    else pos.get("atm_straddle_pct")),
                "soft_pcr_oi": pos.get("pcr_oi"),
                "soft_gex_regime": classify_gex_regime(pos.get("gex_proxy_cr")),
                "soft_breadth_gap_pct": snap.get("breadth_gap_pct"),
            })
        except Exception:
            pass
        return out

    # ---- failed-gap shadow option simulation (paper-only, log-only) ----
    def _enqueue_failed_gap_shadow(self, candle: dict, index: str) -> None:
        """Hand a closed candle to the background shadow worker.

        The shadow arms are log-only, so their REST prefetch and state machine
        must never run on the WebSocket ticker thread (where a slow quote could
        delay expD's own stop checks). The candle is snapshotted because the
        caller's dict can still be mutated by the candle builder.
        """
        if not (getattr(self.cfg, "failed_gap_shadow", False)
                or getattr(self.cfg, "failed_gap_down_shadow", False)):
            return
        try:
            q = getattr(self, "_fg_shadow_queue", None)
            if not isinstance(q, queue.Queue):
                q = queue.Queue()
                self._fg_shadow_queue = q
            lock = getattr(self, "_fg_shadow_thread_lock", None)
            if lock is None:
                lock = threading.Lock()
                self._fg_shadow_thread_lock = lock
            with lock:
                worker = getattr(self, "_fg_shadow_thread", None)
                if worker is None or not worker.is_alive():
                    worker = threading.Thread(
                        target=self._failed_gap_shadow_worker,
                        name="fg-shadow", daemon=True)
                    self._fg_shadow_thread = worker
                    worker.start()
            q.put((dict(candle), index))
        except Exception as exc:
            logging.debug("[FG-SHADOW] %s could not queue candle: %s",
                          index, exc)

    def _failed_gap_shadow_worker(self) -> None:
        """Serial background consumer for failed-gap shadow candles."""
        q = getattr(self, "_fg_shadow_queue", None)
        if not isinstance(q, queue.Queue):
            return
        while True:
            item = q.get()
            try:
                if item is None:
                    return
                candle, index = item
                self._process_failed_gap_shadow_candle(candle, index)
            except Exception:
                logging.exception("[FG-SHADOW] background worker failed")
            finally:
                q.task_done()

    def _process_failed_gap_shadow_candle(self, candle: dict,
                                          index: str) -> None:
        """Prefetch quotes off the ticker thread, then apply both shadow arms."""
        try:
            self._fg_prefetch_shadow_quotes(candle, index)
        except Exception as exc:
            logging.debug("[FG-SHADOW] %s option prefetch failed: %s",
                          index, exc)
        try:
            bar_start = candle.get("start")
            with self.lock:
                # A candle queued just before midnight / day roll must not
                # mutate the new session's shadow state.
                current_day = getattr(self, "current_day", None)
                bar_date = (bar_start.date()
                            if isinstance(bar_start, datetime) else None)
                if current_day is not None and bar_date is not None                         and bar_date != current_day:
                    logging.debug(
                        "[FG-SHADOW] %s dropping stale queued bar %s (day %s)",
                        index, bar_start, current_day)
                    return
                self._on_failed_gap_shadow_candle(candle, index)
                self._on_failed_gap_down_shadow_candle(candle, index)
        except Exception:
            logging.exception("[FG-SHADOW] %s background candle failed", index)

    def _wait_failed_gap_shadow_idle(self,
                                     timeout: Optional[float] = None) -> None:
        """Wait (bounded) for queued shadow candles to finish processing."""
        thread = getattr(self, "_fg_shadow_thread", None)
        q = getattr(self, "_fg_shadow_queue", None)
        if thread is None or not thread.is_alive() or not isinstance(q, queue.Queue):
            return
        if timeout is None:
            try:
                wait = max(5.0, 8.0 * float(getattr(
                    self.cfg, "fg_quote_wait_seconds", 1.0) or 0.0))
            except Exception:
                wait = 8.0
        else:
            wait = max(0.0, float(timeout))
        deadline = time_mod.monotonic() + wait
        while getattr(q, "unfinished_tasks", 0) > 0 \
                and time_mod.monotonic() < deadline:
            time_mod.sleep(0.05)

    def _stop_failed_gap_shadow_worker(self,
                                       timeout: Optional[float] = None) -> None:
        """Drain the shadow queue and ask its background worker to exit."""
        self._wait_failed_gap_shadow_idle(timeout=timeout)
        thread = getattr(self, "_fg_shadow_thread", None)
        q = getattr(self, "_fg_shadow_queue", None)
        if thread is None or not thread.is_alive() or not isinstance(q, queue.Queue):
            return
        try:
            q.put(None)
        except Exception:
            return
        thread.join(timeout=2.0)

    def _fg_quote_pool_get(self) -> ThreadPoolExecutor:
        pool = getattr(self, "_fg_quote_pool", None)
        if isinstance(pool, ThreadPoolExecutor):
            return pool
        lock = getattr(self, "_fg_quote_pool_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._fg_quote_pool_lock = lock
        with lock:
            pool = getattr(self, "_fg_quote_pool", None)
            if not isinstance(pool, ThreadPoolExecutor):
                pool = ThreadPoolExecutor(max_workers=1,
                                          thread_name_prefix="fg-quote")
                self._fg_quote_pool = pool
            return pool

    def _fg_option_blank_fields(self, opt_type: Optional[str] = None) -> dict:
        """Full option column set so the CSV schema is stable from row one."""
        return {
            "option_status": None,
            "option_type": opt_type,
            "option_symbol": None,
            "option_token": None,
            "option_strike": None,
            "option_expiry": None,
            "lot_size": None,
            "lots": None,
            "entry_quote": None,
            "entry_slip": None,
            "entry_premium": None,
            "option_sl_pct": None,
            "option_stop_premium": None,
            "planned_risk": None,
            "risk_cap": None,
            "option_exit_status": None,
            "option_exit_reason": None,
            "exit_quote": None,
            "exit_slip": None,
            "exit_premium": None,
            "gross_pnl": None,
            "fees": None,
            "slippage_cost": None,
            "net_pnl": None,
            "option_gross_r": None,
            "option_net_r": None,
        }

    def _fg_option_ltp(self, symbol: str, index: str) -> Optional[float]:
        """One-shot REST LTP for a shadow option contract (never raises).

        Shadow quotes run on the dedicated shadow worker (never the WebSocket
        ticker thread). Each call uses one reusable single-worker executor and
        a strict deadline; if a request is still in flight, later calls fail
        open immediately instead of spawning threads or overlapping Kite REST
        requests. The bounded call remains as the fallback for direct handler
        calls, force-close hooks and tests.
        """
        fetch = getattr(self, "_fetch_ltp", None)
        if not callable(fetch):
            return None
        try:
            budget = max(0.0, float(getattr(
                self.cfg, "fg_quote_wait_seconds", 1.0) or 0.0))
        except Exception:
            budget = 1.0
        box: dict = {}

        def _work() -> None:
            try:
                try:
                    box["value"] = fetch(
                        symbol, exchange=option_exchange(index), attempts=1)
                except TypeError:
                    box["value"] = fetch(
                        symbol, exchange=option_exchange(index))
            except Exception as exc:
                box["error"] = exc

        future = None
        try:
            lock = getattr(self, "_fg_quote_pool_lock", None)
            if lock is None:
                lock = threading.Lock()
                self._fg_quote_pool_lock = lock
            pool = self._fg_quote_pool_get()
            with lock:
                inflight = getattr(self, "_fg_quote_inflight", None)
                if inflight is not None and not inflight.done():
                    logging.debug(
                        "[FG-SHADOW] %s option LTP %s skipped: previous quote "
                        "still in flight", index, symbol)
                    return None
                future = pool.submit(_work)
                self._fg_quote_inflight = future
            try:
                future.result(timeout=budget)
            except FutureTimeoutError:
                future.cancel()
                logging.debug(
                    "[FG-SHADOW] %s option LTP %s timed out after %.2fs",
                    index, symbol, budget)
                return None
            if "error" in box:
                logging.debug("[FG-SHADOW] %s option LTP %s failed: %s",
                              index, symbol, box["error"])
                return None
            return _valid_option_price(box.get("value"))
        except Exception as exc:
            logging.debug("[FG-SHADOW] %s option LTP %s failed: %s",
                          index, symbol, exc)
            return None
        finally:
            if future is not None and future.done():
                try:
                    lock = getattr(self, "_fg_quote_pool_lock", None)
                    if lock is not None:
                        with lock:
                            if getattr(self, "_fg_quote_inflight", None) is future:
                                self._fg_quote_inflight = None
                except Exception:
                    pass

    def _fg_option_plan_for_bar(self, arm: str, index: str, direction: str,
                                spot_price: float,
                                candle_start: datetime) -> Optional[dict]:
        """Return the prefetched option plan for this bar, else plan directly.

        When `_fg_prefetch_shadow_quotes` ran for the bar, never fall back to
        a synchronous REST call here: the caller may hold self.lock. Tests
        and direct handler calls that skip the candle callback have no
        prefetch marker and still get the direct path.
        """
        cache = getattr(self, "_fg_plan_cache", None)
        per_index = cache.get(index) if isinstance(cache, dict) else None
        entry = per_index.get(arm) if isinstance(per_index, dict) else None
        if entry is not None and entry[0] == candle_start:
            return entry[1]
        prefetch_bar = getattr(self, "_fg_prefetch_bar", None)
        if (isinstance(prefetch_bar, dict)
                and prefetch_bar.get(index) == candle_start):
            return None
        return self._fg_option_open_plan(index, direction, spot_price)

    def _fg_prefetch_shadow_quotes(self, candle: dict, index: str) -> None:
        """Prefetch shadow-option quotes before _on_candle_close takes self.lock.

        Network work on the ticker thread is kept outside the lock and bounded
        by fg_quote_wait_seconds (one attempt). Results are cached per bar so
        the shadow handlers consume them synchronously under the lock and
        fail open (no_ltp) rather than stalling expD entries/exits.
        """
        try:
            bar_start = candle["start"]
            close = float(candle["close"])
            open_ = float(candle["open"])
            cutoff = self.cfg.fg_last_signal_time
        except Exception:
            return
        try:
            quote_cache = getattr(self, "_fg_quote_cache", None)
            plan_cache = getattr(self, "_fg_plan_cache", None)
            prefetch_bar = getattr(self, "_fg_prefetch_bar", None)
            if not isinstance(quote_cache, dict):
                quote_cache = {}
                self._fg_quote_cache = quote_cache
            if not isinstance(plan_cache, dict):
                plan_cache = {}
                self._fg_plan_cache = plan_cache
            if not isinstance(prefetch_bar, dict):
                prefetch_bar = {}
                self._fg_prefetch_bar = prefetch_bar
            quote_cache[index] = {}
            plan_cache[index] = {}
            prefetch_bar[index] = bar_start
        except Exception:
            return

        arms = (
            ("fg", "failed_gap_shadow", "short", "_fg_state", "_fg_mc_low"),
            ("fgd", "failed_gap_down_shadow", "long", "_fgd_state", "_fgd_mc_high"),
        )
        for arm, flag_attr, direction, state_attr, mc_attr in arms:
            if not getattr(self.cfg, flag_attr, False):
                continue
            try:
                states = getattr(self, state_attr, None) or {}
                state = states.get(index)
                if state == "failed":
                    mc_map = getattr(self, mc_attr, None) or {}
                    mc = mc_map.get(index)
                    possible = False
                    if mc is not None and bar_start.time() < cutoff:
                        possible = ((close < mc) if direction == "short"
                                    else (close > mc))
                    if possible:
                        plan = self._fg_option_open_plan(
                            index, direction, close)
                        plan_cache[index][arm] = (bar_start, plan)
                elif state in ("signaled", "in_trade"):
                    opt = self._fg_option_slot_get(arm, index)
                    if state == "signaled" and (
                            opt is None
                            or opt.get("option_status") == "no_ltp"):
                        plan = self._fg_option_open_plan(
                            index, direction, open_)
                        plan_cache[index][arm] = (bar_start, plan)
                        if (isinstance(plan, dict)
                                and plan.get("option_symbol")
                                and plan.get("entry_quote") is not None):
                            quote_cache[index][str(plan["option_symbol"])] = (
                                bar_start,
                                _valid_option_price(plan["entry_quote"]))
                        opt = (plan if isinstance(plan, dict)
                               and plan.get("option_status") == "ok" else None)
                    if (isinstance(opt, dict)
                            and opt.get("option_status") == "ok"
                            and opt.get("option_symbol")):
                        symbol = str(opt["option_symbol"])
                        if symbol not in quote_cache[index]:
                            quote_cache[index][symbol] = (
                                bar_start,
                                self._fg_option_ltp(symbol, index))
            except Exception as exc:
                logging.debug("[FG-SHADOW] %s %s prefetch failed: %s",
                              arm, index, exc)

    def _fg_option_complete_plan(self, index: str, contract: dict,
                                 quote: Optional[float]) -> dict:
        """Build a filled plan from resolved contract metadata + a fresh quote.

        Used both when first resolving an ATM contract and when re-pricing an
        existing contract at the next bar's entry open. A missing quote fails
        open as `no_ltp` (never falls back to the signal-bar quote).
        """
        opt_type = contract.get("option_type")
        out = self._fg_option_blank_fields(opt_type)
        for key in ("option_symbol", "option_token", "option_strike",
                    "option_expiry", "lot_size"):
            out[key] = contract.get(key)
        quote = _valid_option_price(quote)
        if quote is None:
            out["option_status"] = "no_ltp"
            return out

        cfg = self.cfg
        try:
            slip = max(0.0, float(getattr(cfg, "slippage_points", 0.0) or 0.0))
            sl_pct = float(getattr(cfg, "sl_pct", 0.20))
            if not (0.0 < sl_pct < 1.0):
                raise ValueError("sl_pct out of range")
            risk_cap = float(risk_for_index(index, cfg))
            lot_size = int(contract.get("lot_size") or 0)
            if lot_size <= 0:
                raise ValueError("lot_size <= 0")
        except Exception as exc:
            logging.debug("[FG-SHADOW] %s option sizing config bad: %s",
                          index, exc)
            out["option_status"] = "bad_config"
            return out

        entry_premium = max(0.01, quote + slip)
        r_per_lot = entry_premium * sl_pct * lot_size
        lots = int(risk_cap // r_per_lot) if r_per_lot > 0 else 0
        out.update({
            "entry_quote": quote,
            "entry_slip": slip,
            "entry_premium": entry_premium,
            "option_sl_pct": sl_pct,
            "option_stop_premium": entry_premium * (1.0 - sl_pct),
            "lots": lots if lots >= 1 else 0,
            "risk_cap": risk_cap,
        })
        if lots < 1:
            out["option_status"] = "size_cap"
            return out
        out["option_status"] = "ok"
        out["planned_risk"] = entry_premium * sl_pct * lots * lot_size
        return out

    def _fg_option_open_plan(self, index: str, direction: str,
                             spot_price: float) -> Optional[dict]:
        """Resolve the ATM option and simulate its entry fill/sizing.

        Mirrors the main experiments' option entry: ATM strike + DTE floor
        via `_resolve_atm_option`, REST LTP + `slippage_points` per side, and
        risk-sized lots using `sl_pct`. Shadow quotes have no subscribed depth
        stream, so the fill is LTP +/- slippage (the same fallback the main
        entry/exit uses when depth is unavailable).

        Returns None in minimal test harnesses without option helpers; in
        production it always returns a dict, with `option_status` explaining
        any fail-open reason (no_contract/no_ltp/size_cap/ok).
        """
        resolve = getattr(self, "_resolve_atm_option", None)
        if not callable(resolve):
            return None
        opt_type = "PE" if direction == "short" else "CE"
        out = self._fg_option_blank_fields(opt_type)
        try:
            resolved, reason = resolve(float(spot_price), opt_type, index,
                                       with_reason=True)
        except Exception as exc:
            logging.debug("[FG-SHADOW] %s option resolve failed: %s",
                          index, exc)
            out["option_status"] = "resolve_error"
            return out
        if resolved is None:
            out["option_status"] = reason or "no_contract"
            return out
        try:
            symbol, token, lot_size, expiry, strike = resolved
            lot_size = int(lot_size)
            if lot_size <= 0:
                raise ValueError("lot_size <= 0")
        except Exception as exc:
            logging.debug("[FG-SHADOW] %s option metadata bad (%s): %s",
                          index, resolved, exc)
            out["option_status"] = "bad_contract"
            return out

        out.update({
            "option_symbol": symbol,
            "option_token": token,
            "option_strike": float(strike),
            "option_expiry": str(expiry),
            "lot_size": lot_size,
        })
        quote = self._fg_option_ltp(symbol, index)
        return self._fg_option_complete_plan(index, out, quote)

    def _fg_option_quote(self, index: str, opt: Optional[dict],
                         bar_start: Optional[datetime] = None) -> Optional[float]:
        """Current REST LTP for an open shadow option position.

        Consumes the per-bar prefetch cache when `bar_start` is given; a
        prefetched-but-missing quote fails open instead of making a blocking
        REST call under self.lock.
        """
        if not isinstance(opt, dict) or opt.get("option_status") != "ok":
            return None
        symbol = opt.get("option_symbol")
        if not symbol:
            return None
        symbol = str(symbol)
        if bar_start is not None:
            quote_cache = getattr(self, "_fg_quote_cache", None)
            per_index = (quote_cache.get(index)
                         if isinstance(quote_cache, dict) else None)
            if isinstance(per_index, dict):
                cached = per_index.get(symbol)
                if cached is not None and cached[0] == bar_start:
                    return _valid_option_price(cached[1])
            prefetch_bar = getattr(self, "_fg_prefetch_bar", None)
            if (isinstance(prefetch_bar, dict)
                    and prefetch_bar.get(index) == bar_start):
                return None
        return self._fg_option_ltp(symbol, index)

    def _fg_option_exit_fields(self, index: str, opt: Optional[dict],
                               quote: Optional[float],
                               reason: str) -> Optional[dict]:
        """Compute option exit fill, fees and net P&L for a shadow trade."""
        if not isinstance(opt, dict):
            return None
        out = {
            "option_exit_status": None,
            "option_exit_reason": reason,
            "exit_quote": None,
            "exit_slip": None,
            "exit_premium": None,
            "gross_pnl": None,
            "fees": None,
            "slippage_cost": None,
            "net_pnl": None,
            "option_gross_r": None,
            "option_net_r": None,
        }
        if opt.get("option_status") != "ok":
            out["option_exit_status"] = "no_option_entry"
            return out
        if quote is None:
            out["option_exit_status"] = "no_ltp"
            return out
        try:
            slip = float(opt.get("entry_slip") or 0.0)
            entry_premium = float(opt["entry_premium"])
            lots = int(opt.get("lots") or 0)
            lot_size = int(opt.get("lot_size") or 0)
            planned_risk = float(opt.get("planned_risk") or 0.0)
            exit_premium = max(0.01, float(quote) - slip)
            gross_pnl = ((exit_premium - entry_premium)
                         * lots * lot_size)
            comp = zerodha_friction_components(lots, lot_size,
                                               entry_premium, exit_premium)
            fees = float(sum(comp.values()))
            net_pnl = gross_pnl - fees
            slippage_cost = slip * 2 * lots * lot_size
            out.update({
                "option_exit_status": "ok",
                "exit_quote": float(quote),
                "exit_slip": slip,
                "exit_premium": exit_premium,
                "gross_pnl": gross_pnl,
                "fees": fees,
                "slippage_cost": slippage_cost,
                "net_pnl": net_pnl,
                "option_gross_r": (gross_pnl / planned_risk
                                   if planned_risk > 0 else None),
                "option_net_r": (net_pnl / planned_risk
                                 if planned_risk > 0 else None),
            })
        except Exception as exc:
            logging.debug("[FG-SHADOW] %s option exit calculation failed: %s",
                          index, exc)
            out["option_exit_status"] = "calc_error"
        return out

    def _fg_option_premium_stop_hit(self, opt: Optional[dict],
                                    quote: Optional[float]) -> bool:
        if not isinstance(opt, dict) or opt.get("option_status") != "ok":
            return False
        if quote is None:
            return False
        stop = opt.get("option_stop_premium")
        try:
            return stop is not None and float(quote) <= float(stop)
        except Exception:
            return False

    def _fg_option_slot_get(self, arm: str, index: str) -> Optional[dict]:
        mapping = getattr(self, f"_{arm}_option", None)
        if not isinstance(mapping, dict):
            return None
        return mapping.get(index)

    def _fg_option_slot_set(self, arm: str, index: str,
                            value: Optional[dict]) -> None:
        attr = f"_{arm}_option"
        mapping = getattr(self, attr, None)
        if not isinstance(mapping, dict):
            mapping = {i: None for i in getattr(self, "indices", [index])}
            setattr(self, attr, mapping)
        mapping[index] = value

    def _fg_log_shadow_entry(self, arm: str, index: str,
                             entry_time: datetime, entry_price: float,
                             stop: float, option_fields: Optional[dict]) -> None:
        logger = (self._fg_log_trade if arm == "fg"
                  else self._fgd_log_trade)
        if option_fields is not None:
            logger(index, entry_time, entry_price, stop,
                   option_fields=option_fields)
        else:
            logger(index, entry_time, entry_price, stop)

    def _fg_log_shadow_exit(self, arm: str, index: str, exit_time: datetime,
                            exit_price: float, reason: str,
                            option_exit: Optional[dict]) -> None:
        logger = (self._fg_log_trade_exit if arm == "fg"
                  else self._fgd_log_trade_exit)
        if option_exit is not None:
            logger(index, exit_time, exit_price, reason,
                   option_exit=option_exit)
        else:
            logger(index, exit_time, exit_price, reason)

    def _on_failed_gap_shadow_candle(self, candle: dict, index: str) -> None:
        """Paper-only failed-gap -> mother-bar breakdown short shadow arm.

        Runs on every closed 15m candle from 09:15. State machine per index:
          idle   -> armed   (gap up >= fg_gap_min_pct at the 09:15 bar)
          armed  -> failed  (a 15m close below the day open)
          failed -> signaled (first 15m close below the 09:30 mother-bar low;
                              signal logged, entry pending at next bar open)
          signaled -> in_trade (enter at this bar's open; stop = morning high)
          in_trade -> done (stop hit: high >= stop; or EOD close at 15:15)
          done -> (no more signals today)

        Log-only: writes to separate virtual signal/trade CSVs, never touches
        expD positions, entries, exits, risk or P&L. No EMA50 gate, no
        soft-signal gate, no expiry-day block.
        """
        if not getattr(self.cfg, "failed_gap_shadow", False):
            return
        try:
            candle_start = candle["start"]
            if candle_start.time() < dtime(9, 15):
                return

            high = float(candle["high"])
            low = float(candle["low"])
            close = float(candle["close"])

            # Morning high so far (highest high from 09:15 through this bar).
            mh = self._fg_morning_high[index]
            if mh is None or high > mh:
                self._fg_morning_high[index] = high
            morning_high = self._fg_morning_high[index]

            # Day open and gap % from the main bot's gap tracking (set when the
            # first bar of the day closes); fall back to computing from prev
            # close if not yet available. On the 09:15 bar, day_open is the
            # bar's own open.
            day_open = self._fg_day_open[index]
            gap_pct = self._fg_gap_pct[index]
            if day_open is None:
                day_open = self._today_open.get(index)
                if day_open is None and candle_start.time() == dtime(9, 15):
                    day_open = float(candle["open"])
                g = self._day_open_gap.get(index)
                gap_pct = g[1] if g else None
                prev_close = self._prev_close.get(index)
                if gap_pct is None and prev_close not in (None, 0) \
                        and float(candle["open"]) > 0:
                    gap_pct = (float(candle["open"]) / prev_close - 1.0) * 100.0
                self._fg_day_open[index] = day_open
                self._fg_gap_pct[index] = gap_pct

            state = self._fg_state[index]
            cutoff = self.cfg.fg_last_signal_time

            # Capture the 09:30 mother-bar low whether still armed or already
            # failed on the 09:15 bar (the bar before the mother bar).
            if state in ("armed", "failed") and candle_start.time() == dtime(9, 30):
                self._fg_mc_low[index] = low

            if state in (None, "idle"):
                # Arm on gap-up at the 09:15 bar. If that same bar also closes
                # below the day open, failure is already established; the
                # 09:30 mother bar is still captured above on the next bar.
                if (candle_start.time() == dtime(9, 15)
                        and gap_pct is not None
                        and gap_pct >= self.cfg.fg_gap_min_pct):
                    if day_open is not None and close < day_open:
                        self._fg_state[index] = "failed"
                        self._fg_failure_time[index] = candle_start
                        logging.debug(
                            "[FG-SHADOW] %s failed on 09:15 bar: close %.2f "
                            "below day open %.2f", index, close, day_open)
                    else:
                        self._fg_state[index] = "armed"
                        logging.debug("[FG-SHADOW] %s armed: gap up %.2f%% at 09:15",
                                      index, gap_pct)

            elif state == "armed":
                # Failure: close below day open.
                if day_open is not None and close < day_open:
                    self._fg_state[index] = "failed"
                    self._fg_failure_time[index] = candle_start
                    logging.debug("[FG-SHADOW] %s failed: close %.2f below day "
                                  "open %.2f at %s", index, close, day_open,
                                  candle_start.strftime("%H:%M"))

            elif state == "failed":
                mc_low = self._fg_mc_low[index]
                if mc_low is not None and close < mc_low:
                    # First close below mother-bar low -> signal.
                    if candle_start.time() >= cutoff:
                        logging.debug(
                            "[FG-SHADOW] %s signal at %s blocked by cutoff %s",
                            index, candle_start.strftime("%H:%M"),
                            cutoff.strftime("%H:%M"))
                        self._fg_state[index] = "done"
                        return
                    self._fg_state[index] = "signaled"
                    self._fg_signal_time[index] = candle_start
                    self._fg_signal_close[index] = close
                    self._fg_stop[index] = morning_high
                    self._fg_option_slot_set(
                        "fg", index,
                        self._fg_option_plan_for_bar(
                            "fg", index, "short", close, candle_start))
                    self._fg_log_signal(index, candle_start, gap_pct, day_open,
                                        mc_low, morning_high, close)
                    logging.info("[FG-SHADOW] %s SIGNAL: close %.2f below mc_low "
                                 "%.2f, entry next bar open, stop %.2f "
                                 "(morning high)", index, close, mc_low,
                                 morning_high)

            elif state == "signaled":
                # Enter at this bar's open (the bar after the signal candle).
                # The stop is the signal-time morning high, not a high made on
                # this entry bar.
                entry_price = float(candle["open"])
                stop = self._fg_stop[index]
                if stop is None or entry_price >= stop:
                    # Next bar gapped through/above the stop: no valid risk in
                    # this direction. The backtest skips the trade entirely.
                    self._fg_state[index] = "done"
                    logging.debug(
                        "[FG-SHADOW] %s entry skipped: open %.2f >= stop %s",
                        index, entry_price, stop)
                    return
                self._fg_state[index] = "in_trade"
                self._fg_entry_price[index] = entry_price
                self._fg_entry_time[index] = candle_start
                opt = self._fg_option_slot_get("fg", index)
                if (isinstance(opt, dict)
                        and opt.get("option_status") == "ok"
                        and opt.get("option_symbol")):
                    # The signal bar only produced a provisional quote. Fill
                    # at the entry bar's fresh quote (prefetched off the
                    # ticker thread), never at yesterday's signal-bar quote.
                    entry_quote = self._fg_option_quote(
                        index, opt, candle_start)
                    opt = self._fg_option_complete_plan(
                        index, opt, entry_quote)
                    self._fg_option_slot_set("fg", index, opt)
                elif (opt is None
                        or opt.get("option_status") == "no_ltp"):
                    retry = self._fg_option_plan_for_bar(
                        "fg", index, "short", entry_price, candle_start)
                    if retry is not None:
                        opt = retry
                        self._fg_option_slot_set("fg", index, opt)
                self._fg_log_shadow_entry("fg", index, candle_start,
                                          entry_price, stop, opt)
                logging.info("[FG-SHADOW] %s ENTERED short at %.2f (next bar open "
                             "after signal), stop %.2f",
                             index, entry_price, stop)
                # The entry bar itself can trade through the stop; evaluate it
                # on this same bar instead of waiting for the next candle.
                if high >= stop:
                    self._fg_state[index] = "done"
                    quote = self._fg_option_quote(index, opt, candle_start)
                    option_exit = (self._fg_option_exit_fields(
                        index, opt, quote, "STOP") if opt is not None else None)
                    self._fg_log_shadow_exit("fg", index, candle_start, stop,
                                             "STOP", option_exit)
                    logging.info("[FG-SHADOW] %s STOPPED on entry bar at %.2f "
                                 "(morning high hit)", index, stop)
                else:
                    quote = self._fg_option_quote(index, opt, candle_start)
                    if self._fg_option_premium_stop_hit(opt, quote):
                        self._fg_state[index] = "done"
                        option_exit = self._fg_option_exit_fields(
                            index, opt, quote, "PREMIUM_STOP")
                        self._fg_log_shadow_exit("fg", index, candle_start,
                                                 close, "PREMIUM_STOP",
                                                 option_exit)
                        logging.info(
                            "[FG-SHADOW] %s PREMIUM STOP on entry bar: "
                            "LTP Rs.%.2f <= stop Rs.%.2f",
                            index, float(quote),
                            float(opt.get("option_stop_premium") or 0.0))

            elif state == "in_trade":
                # SHORT stop: high >= stop. EOD: exit at the close of the last
                # regular 15m bar (15:15 start; a 15:30-start bar never forms).
                stop = self._fg_stop[index]
                exit_reason = None
                exit_spot = None
                if stop is not None and high >= stop:
                    exit_reason, exit_spot = "STOP", stop
                opt = self._fg_option_slot_get("fg", index)
                quote = self._fg_option_quote(index, opt, candle_start)
                # Priority: spot STOP > option PREMIUM_STOP > EOD. An option
                # premium breach on the final 15:15 bar must stay a
                # PREMIUM_STOP, not be masked by the EOD close label.
                if (exit_reason is None
                        and self._fg_option_premium_stop_hit(opt, quote)):
                    exit_reason, exit_spot = "PREMIUM_STOP", close
                elif (exit_reason is None
                        and candle_start.time() >= dtime(15, 15)):
                    exit_reason, exit_spot = "EOD", close
                if exit_reason is not None:
                    self._fg_state[index] = "done"
                    option_exit = (self._fg_option_exit_fields(
                        index, opt, quote, exit_reason)
                        if opt is not None else None)
                    self._fg_log_shadow_exit("fg", index, candle_start,
                                             exit_spot, exit_reason,
                                             option_exit)
                    if exit_reason == "STOP":
                        logging.info("[FG-SHADOW] %s STOPPED at %.2f (morning "
                                     "high hit)", index, exit_spot)
                    elif exit_reason == "PREMIUM_STOP":
                        logging.info(
                            "[FG-SHADOW] %s PREMIUM STOP at %.2f: LTP "
                            "Rs.%.2f <= stop Rs.%.2f", index, exit_spot,
                            float(quote or 0.0),
                            float(opt.get("option_stop_premium") or 0.0))
                    else:
                        logging.info("[FG-SHADOW] %s EOD exit at %.2f",
                                     index, exit_spot)

            elif state == "done":
                pass  # no more signals today

        except Exception as exc:
            logging.debug("Failed-gap shadow step failed for %s: %s", index, exc)

    def _fg_force_close_all(self, reason: str = "EOD") -> None:
        """Force-close any still-open failed-gap shadow trade at session end.

        The shadow state machine normally closes at the 15:15 bar, but if the
        final bar never closes (no 15:30 tick) or the process stops early, the
        open row would otherwise be orphaned and reset at the next day roll.
        """
        if not getattr(self.cfg, "failed_gap_shadow", False):
            return
        try:
            ts = now_ist()
            spots = getattr(self, "last_spot_price", None) or {}
            for index in self.indices:
                if self._fg_state.get(index) != "in_trade":
                    continue
                price = spots.get(index)
                if price is None:
                    price = self._fg_entry_price.get(index)
                if price is None:
                    continue
                opt = self._fg_option_slot_get("fg", index)
                quote = self._fg_option_quote(index, opt)
                option_exit = (self._fg_option_exit_fields(
                    index, opt, quote, reason) if opt is not None else None)
                self._fg_log_shadow_exit("fg", index, ts, float(price),
                                         reason, option_exit)
                self._fg_state[index] = "done"
                logging.info("[FG-SHADOW] %s %s exit at %.2f",
                             index, reason, float(price))
        except Exception as exc:
            logging.debug("Failed-gap shadow force close failed: %s", exc)

    def _fg_log_signal(self, index: str, candle_start: datetime,
                       gap_pct: Optional[float], day_open: Optional[float],
                       mc_low: Optional[float], morning_high: Optional[float],
                       signal_close: float) -> None:
        """Append a failed-gap shadow signal row to the virtual signal log."""
        soft = self._fg_soft_fields(index)
        row = {
            "date": candle_start.date().isoformat(),
            "index": index,
            "strategy": "failed_gap_short",
            "signal_time": candle_start,
            "gap_pct": gap_pct,
            "day_open": day_open,
            "mc_high": None,
            "mc_low": mc_low,
            "failure_time": self._fg_failure_time.get(index),
            "morning_high": morning_high,
            "entry_spot": None,
            "stop_spot": morning_high,
            "risk_pts": (morning_high - signal_close)
                        if morning_high is not None else None,
            "exit_time": None,
            "exit_spot": None,
            "exit_reason": None,
            "move_pts": None,
            "r_multiple": None,
            "mfe_pts": None,
            "mae_pts": None,
        }
        row.update(soft)
        with self._csv_lock:
            self._append_csv_row(self._fg_signals_csv_path, row)

    def _fg_log_trade(self, index: str, entry_time: datetime,
                      entry_price: float, stop: float,
                      option_fields: Optional[dict] = None) -> None:
        """Append a failed-gap shadow trade entry row to the virtual trade log."""
        row = {
            "date": entry_time.date().isoformat(),
            "index": index,
            "strategy": "failed_gap_short",
            "entry_time": entry_time,
            "entry_spot": entry_price,
            "stop_spot": stop,
            "risk_pts": (stop - entry_price)
                        if stop is not None and entry_price is not None else None,
            "exit_time": None,
            "exit_spot": None,
            "exit_reason": None,
            "move_pts": None,
            "r_multiple": None,
            "mfe_pts": None,
            "mae_pts": None,
        }
        if option_fields is not None:
            row.update(option_fields)
        with self._csv_lock:
            self._append_csv_row(self._fg_trades_csv_path, row)

    def _fg_log_trade_exit(self, index: str, exit_time: datetime,
                           exit_price: float, exit_reason: str,
                           option_exit: Optional[dict] = None) -> None:
        """Close the open failed-gap shadow trade row (rewrite CSV once)."""
        with self._csv_lock:
            try:
                if not os.path.exists(self._fg_trades_csv_path) or \
                        os.path.getsize(self._fg_trades_csv_path) == 0:
                    return
                df = pd.read_csv(self._fg_trades_csv_path)
                if df.empty:
                    return
                mask = (df["index"] == index) & df["exit_reason"].isna()
                if not mask.any():
                    return
                idx = df.index[mask][-1]
                entry = df.loc[idx, "entry_spot"]
                stop = df.loc[idx, "stop_spot"]
                entry = float(entry) if pd.notna(entry) else None
                stop = float(stop) if pd.notna(stop) else None
                exit_price = float(exit_price)
                # SHORT: move = entry - exit
                move_pts = (entry - exit_price) if entry is not None else None
                risk_pts = (stop - entry) if (stop is not None
                                              and entry is not None) else None
                r_multiple = (move_pts / risk_pts) if (move_pts is not None
                                                       and risk_pts
                                                       and risk_pts > 0) else None
                # An all-open ledger has blank exit columns, which pandas
                # reads back as float64; assigning a datetime/string into a
                # float column raises ValueError/TypeError. Coerce target
                # columns to object so the first exit can be recorded.
                for col in ("exit_time", "exit_spot", "exit_reason",
                            "move_pts", "r_multiple"):
                    if col in df.columns:
                        df[col] = df[col].astype(object)
                df.at[idx, "exit_time"] = exit_time
                df.at[idx, "exit_spot"] = exit_price
                df.at[idx, "exit_reason"] = exit_reason
                df.at[idx, "move_pts"] = move_pts
                df.at[idx, "r_multiple"] = r_multiple
                if option_exit is not None:
                    for col, val in option_exit.items():
                        if col not in df.columns:
                            df[col] = None
                        df[col] = df[col].astype(object)
                        df.at[idx, col] = val
                df.to_csv(self._fg_trades_csv_path, index=False, encoding="utf-8")
            except Exception as exc:
                logging.debug("Failed-gap shadow trade exit log failed for %s: %s",
                              index, exc)

    # ------------------------------------------ failed-gap-down fade long arm
    def _on_failed_gap_down_shadow_candle(self, candle: dict, index: str) -> None:
        """Paper-only failed-gap-down -> mother-bar breakout LONG shadow arm.

        Runs on every closed 15m candle from 09:15. State machine per index:
          idle   -> armed   (gap down >= fg_gap_min_pct at the 09:15 bar)
          armed  -> failed  (a 15m close above the day open)
          failed -> signaled (first 15m close above the 09:30 mother-bar high;
                              signal logged, entry pending at next bar open)
          signaled -> in_trade (enter at this bar's open; stop = morning low)
          in_trade -> done (stop hit: low <= stop; or EOD close at 15:15)
          done -> (no more signals today)

        Log-only: writes to a separate virtual signal/trade ledger under
        `_fgd_*`, never touches expD positions, entries, exits, risk or P&L.
        No EMA50 gate, no soft-signal gate, no expiry-day block.
        """
        if not getattr(self.cfg, "failed_gap_down_shadow", False):
            return
        try:
            candle_start = candle["start"]
            if candle_start.time() < dtime(9, 15):
                return

            high = float(candle["high"])
            low = float(candle["low"])
            close = float(candle["close"])

            # Morning low so far (lowest low from 09:15 through this bar).
            ml = self._fgd_morning_low[index]
            if ml is None or low < ml:
                self._fgd_morning_low[index] = low
            morning_low = self._fgd_morning_low[index]

            # Day open and gap % from the main bot's gap tracking (set when the
            # first bar of the day closes); fall back to computing from prev
            # close if not yet available. On the 09:15 bar, day_open is the
            # bar's own open.
            day_open = self._fgd_day_open[index]
            gap_pct = self._fgd_gap_pct[index]
            if day_open is None:
                day_open = self._today_open.get(index)
                if day_open is None and candle_start.time() == dtime(9, 15):
                    day_open = float(candle["open"])
                g = self._day_open_gap.get(index)
                gap_pct = g[1] if g else None
                prev_close = self._prev_close.get(index)
                if gap_pct is None and prev_close not in (None, 0) \
                        and float(candle["open"]) > 0:
                    gap_pct = (float(candle["open"]) / prev_close - 1.0) * 100.0
                self._fgd_day_open[index] = day_open
                self._fgd_gap_pct[index] = gap_pct

            state = self._fgd_state[index]
            cutoff = self.cfg.fg_last_signal_time

            # Capture the 09:30 mother-bar high whether still armed or already
            # failed on the 09:15 bar (the bar before the mother bar).
            if state in ("armed", "failed") and candle_start.time() == dtime(9, 30):
                self._fgd_mc_high[index] = high

            if state in (None, "idle"):
                # Arm on gap-down at the 09:15 bar. If that same bar also
                # closes above the day open, failure is already established;
                # the 09:30 mother bar is still captured above on the next bar.
                if (candle_start.time() == dtime(9, 15)
                        and gap_pct is not None
                        and gap_pct <= -self.cfg.fg_gap_min_pct):
                    if day_open is not None and close > day_open:
                        self._fgd_state[index] = "failed"
                        self._fgd_failure_time[index] = candle_start
                        logging.debug(
                            "[FGD-SHADOW] %s failed on 09:15 bar: close %.2f "
                            "above day open %.2f", index, close, day_open)
                    else:
                        self._fgd_state[index] = "armed"
                        logging.debug(
                            "[FGD-SHADOW] %s armed: gap down %.2f%% at 09:15",
                            index, gap_pct)

            elif state == "armed":
                # Failure: close above day open.
                if day_open is not None and close > day_open:
                    self._fgd_state[index] = "failed"
                    self._fgd_failure_time[index] = candle_start
                    logging.debug("[FGD-SHADOW] %s failed: close %.2f above day "
                                  "open %.2f at %s", index, close, day_open,
                                  candle_start.strftime("%H:%M"))

            elif state == "failed":
                mc_high = self._fgd_mc_high[index]
                if mc_high is not None and close > mc_high:
                    # First close above mother-bar high -> signal.
                    if candle_start.time() >= cutoff:
                        logging.debug(
                            "[FGD-SHADOW] %s signal at %s blocked by cutoff %s",
                            index, candle_start.strftime("%H:%M"),
                            cutoff.strftime("%H:%M"))
                        self._fgd_state[index] = "done"
                        return
                    self._fgd_state[index] = "signaled"
                    self._fgd_signal_time[index] = candle_start
                    self._fgd_signal_close[index] = close
                    self._fgd_stop[index] = morning_low
                    self._fg_option_slot_set(
                        "fgd", index,
                        self._fg_option_plan_for_bar(
                            "fgd", index, "long", close, candle_start))
                    self._fgd_log_signal(index, candle_start, gap_pct, day_open,
                                         mc_high, morning_low, close)
                    logging.info("[FGD-SHADOW] %s SIGNAL: close %.2f above mc_high "
                                 "%.2f, entry next bar open, stop %.2f "
                                 "(morning low)", index, close, mc_high,
                                 morning_low)

            elif state == "signaled":
                # Enter at this bar's open (the bar after the signal candle).
                # The stop is the signal-time morning low, not a low made on
                # this entry bar.
                entry_price = float(candle["open"])
                stop = self._fgd_stop[index]
                if stop is None or entry_price <= stop:
                    # Next bar gapped through/below the stop: no valid risk in
                    # this direction. The backtest skips the trade entirely.
                    self._fgd_state[index] = "done"
                    logging.debug(
                        "[FGD-SHADOW] %s entry skipped: open %.2f <= stop %s",
                        index, entry_price, stop)
                    return
                self._fgd_state[index] = "in_trade"
                self._fgd_entry_price[index] = entry_price
                self._fgd_entry_time[index] = candle_start
                opt = self._fg_option_slot_get("fgd", index)
                if (isinstance(opt, dict)
                        and opt.get("option_status") == "ok"
                        and opt.get("option_symbol")):
                    entry_quote = self._fg_option_quote(
                        index, opt, candle_start)
                    opt = self._fg_option_complete_plan(
                        index, opt, entry_quote)
                    self._fg_option_slot_set("fgd", index, opt)
                elif (opt is None
                        or opt.get("option_status") == "no_ltp"):
                    retry = self._fg_option_plan_for_bar(
                        "fgd", index, "long", entry_price, candle_start)
                    if retry is not None:
                        opt = retry
                        self._fg_option_slot_set("fgd", index, opt)
                self._fg_log_shadow_entry("fgd", index, candle_start,
                                          entry_price, stop, opt)
                logging.info("[FGD-SHADOW] %s ENTERED long at %.2f (next bar open "
                             "after signal), stop %.2f",
                             index, entry_price, stop)
                # The entry bar itself can trade through the stop; evaluate it
                # on this same bar instead of waiting for the next candle.
                if low <= stop:
                    self._fgd_state[index] = "done"
                    quote = self._fg_option_quote(index, opt, candle_start)
                    option_exit = (self._fg_option_exit_fields(
                        index, opt, quote, "STOP") if opt is not None else None)
                    self._fg_log_shadow_exit("fgd", index, candle_start, stop,
                                             "STOP", option_exit)
                    logging.info("[FGD-SHADOW] %s STOPPED on entry bar at %.2f "
                                 "(morning low hit)", index, stop)
                else:
                    quote = self._fg_option_quote(index, opt, candle_start)
                    if self._fg_option_premium_stop_hit(opt, quote):
                        self._fgd_state[index] = "done"
                        option_exit = self._fg_option_exit_fields(
                            index, opt, quote, "PREMIUM_STOP")
                        self._fg_log_shadow_exit("fgd", index, candle_start,
                                                 close, "PREMIUM_STOP",
                                                 option_exit)
                        logging.info(
                            "[FGD-SHADOW] %s PREMIUM STOP on entry bar: "
                            "LTP Rs.%.2f <= stop Rs.%.2f",
                            index, float(quote),
                            float(opt.get("option_stop_premium") or 0.0))

            elif state == "in_trade":
                # LONG stop: low <= stop. EOD: exit at the close of the last
                # regular 15m bar (15:15 start; a 15:30-start bar never forms).
                stop = self._fgd_stop[index]
                exit_reason = None
                exit_spot = None
                if stop is not None and low <= stop:
                    exit_reason, exit_spot = "STOP", stop
                opt = self._fg_option_slot_get("fgd", index)
                quote = self._fg_option_quote(index, opt, candle_start)
                if (exit_reason is None
                        and self._fg_option_premium_stop_hit(opt, quote)):
                    exit_reason, exit_spot = "PREMIUM_STOP", close
                elif (exit_reason is None
                        and candle_start.time() >= dtime(15, 15)):
                    exit_reason, exit_spot = "EOD", close
                if exit_reason is not None:
                    self._fgd_state[index] = "done"
                    option_exit = (self._fg_option_exit_fields(
                        index, opt, quote, exit_reason)
                        if opt is not None else None)
                    self._fg_log_shadow_exit("fgd", index, candle_start,
                                             exit_spot, exit_reason,
                                             option_exit)
                    if exit_reason == "STOP":
                        logging.info("[FGD-SHADOW] %s STOPPED at %.2f (morning "
                                     "low hit)", index, exit_spot)
                    elif exit_reason == "PREMIUM_STOP":
                        logging.info(
                            "[FGD-SHADOW] %s PREMIUM STOP at %.2f: LTP "
                            "Rs.%.2f <= stop Rs.%.2f", index, exit_spot,
                            float(quote or 0.0),
                            float(opt.get("option_stop_premium") or 0.0))
                    else:
                        logging.info("[FGD-SHADOW] %s EOD exit at %.2f",
                                     index, exit_spot)

            elif state == "done":
                pass  # no more signals today

        except Exception as exc:
            logging.debug("Failed-gap-down shadow step failed for %s: %s",
                          index, exc)

    def _fgd_force_close_all(self, reason: str = "EOD") -> None:
        """Force-close any still-open failed-gap-down long shadow trade."""
        if not getattr(self.cfg, "failed_gap_down_shadow", False):
            return
        try:
            ts = now_ist()
            spots = getattr(self, "last_spot_price", None) or {}
            for index in self.indices:
                if self._fgd_state.get(index) != "in_trade":
                    continue
                price = spots.get(index)
                if price is None:
                    price = self._fgd_entry_price.get(index)
                if price is None:
                    continue
                opt = self._fg_option_slot_get("fgd", index)
                quote = self._fg_option_quote(index, opt)
                option_exit = (self._fg_option_exit_fields(
                    index, opt, quote, reason) if opt is not None else None)
                self._fg_log_shadow_exit("fgd", index, ts, float(price),
                                         reason, option_exit)
                self._fgd_state[index] = "done"
                logging.info("[FGD-SHADOW] %s %s exit at %.2f",
                             index, reason, float(price))
        except Exception as exc:
            logging.debug("Failed-gap-down shadow force close failed: %s", exc)

    def _fgd_log_signal(self, index: str, candle_start: datetime,
                        gap_pct: Optional[float], day_open: Optional[float],
                        mc_high: Optional[float], morning_low: Optional[float],
                        signal_close: float) -> None:
        """Append a failed-gap-down long shadow signal row."""
        soft = self._fg_soft_fields(index)
        row = {
            "date": candle_start.date().isoformat(),
            "index": index,
            "strategy": "failed_gap_long",
            "signal_time": candle_start,
            "gap_pct": gap_pct,
            "day_open": day_open,
            "mc_high": mc_high,
            "mc_low": None,
            "failure_time": self._fgd_failure_time.get(index),
            "morning_high": None,
            "morning_low": morning_low,
            "entry_spot": None,
            "stop_spot": morning_low,
            "risk_pts": (signal_close - morning_low)
                        if morning_low is not None else None,
            "exit_time": None,
            "exit_spot": None,
            "exit_reason": None,
            "move_pts": None,
            "r_multiple": None,
            "mfe_pts": None,
            "mae_pts": None,
        }
        row.update(soft)
        with self._csv_lock:
            self._append_csv_row(self._fgd_signals_csv_path, row)

    def _fgd_log_trade(self, index: str, entry_time: datetime,
                       entry_price: float, stop: float,
                       option_fields: Optional[dict] = None) -> None:
        """Append a failed-gap-down long shadow trade entry row."""
        row = {
            "date": entry_time.date().isoformat(),
            "index": index,
            "strategy": "failed_gap_long",
            "entry_time": entry_time,
            "entry_spot": entry_price,
            "stop_spot": stop,
            "risk_pts": (entry_price - stop)
                        if stop is not None and entry_price is not None else None,
            "exit_time": None,
            "exit_spot": None,
            "exit_reason": None,
            "move_pts": None,
            "r_multiple": None,
            "mfe_pts": None,
            "mae_pts": None,
        }
        if option_fields is not None:
            row.update(option_fields)
        with self._csv_lock:
            self._append_csv_row(self._fgd_trades_csv_path, row)

    def _fgd_log_trade_exit(self, index: str, exit_time: datetime,
                            exit_price: float, exit_reason: str,
                            option_exit: Optional[dict] = None) -> None:
        """Close the open failed-gap-down long shadow trade row."""
        with self._csv_lock:
            try:
                if not os.path.exists(self._fgd_trades_csv_path) or \
                        os.path.getsize(self._fgd_trades_csv_path) == 0:
                    return
                df = pd.read_csv(self._fgd_trades_csv_path)
                if df.empty:
                    return
                mask = (df["index"] == index) & df["exit_reason"].isna()
                if not mask.any():
                    return
                idx = df.index[mask][-1]
                entry = df.loc[idx, "entry_spot"]
                stop = df.loc[idx, "stop_spot"]
                entry = float(entry) if pd.notna(entry) else None
                stop = float(stop) if pd.notna(stop) else None
                exit_price = float(exit_price)
                # LONG: move = exit - entry; risk = entry - stop
                move_pts = (exit_price - entry) if entry is not None else None
                risk_pts = (entry - stop) if (stop is not None
                                              and entry is not None) else None
                r_multiple = (move_pts / risk_pts) if (move_pts is not None
                                                       and risk_pts
                                                       and risk_pts > 0) else None
                for col in ("exit_time", "exit_spot", "exit_reason",
                            "move_pts", "r_multiple"):
                    if col in df.columns:
                        df[col] = df[col].astype(object)
                df.at[idx, "exit_time"] = exit_time
                df.at[idx, "exit_spot"] = exit_price
                df.at[idx, "exit_reason"] = exit_reason
                df.at[idx, "move_pts"] = move_pts
                df.at[idx, "r_multiple"] = r_multiple
                if option_exit is not None:
                    for col, val in option_exit.items():
                        if col not in df.columns:
                            df[col] = None
                        df[col] = df[col].astype(object)
                        df.at[idx, col] = val
                df.to_csv(self._fgd_trades_csv_path, index=False, encoding="utf-8")
            except Exception as exc:
                logging.debug("Failed-gap-down shadow trade exit log failed for %s: %s",
                              index, exc)

    def _fg_option_from_ledger_row(self, row) -> Optional[dict]:
        """Reconstruct the option slot from a shadow ledger row."""
        try:
            if "option_status" not in row:
                return None
            status = row.get("option_status")
            try:
                if status is None or pd.isna(status):
                    return None
            except Exception:
                pass
            status_txt = str(status).strip()
            if status_txt in ("", "nan", "None"):
                return None
            opt_type = row.get("option_type")
            try:
                if opt_type is None or pd.isna(opt_type):
                    opt_type = None
            except Exception:
                pass
            if opt_type is not None:
                opt_type = str(opt_type)
            out = self._fg_option_blank_fields(opt_type)
            for key in list(out):
                if key not in row:
                    continue
                val = row.get(key)
                try:
                    if val is None or pd.isna(val):
                        continue
                except Exception:
                    pass
                if isinstance(val, str) and val.strip() in ("", "nan", "None"):
                    continue
                out[key] = val
            out["option_status"] = status_txt
            for key in ("option_token", "lot_size", "lots"):
                if out.get(key) is not None:
                    try:
                        out[key] = int(float(out[key]))
                    except Exception:
                        out[key] = None
            for key in ("option_strike", "entry_quote", "entry_slip",
                        "entry_premium", "option_sl_pct",
                        "option_stop_premium", "planned_risk", "risk_cap",
                        "exit_quote", "exit_slip", "exit_premium",
                        "gross_pnl", "fees", "slippage_cost", "net_pnl",
                        "option_gross_r", "option_net_r"):
                if out.get(key) is not None:
                    try:
                        out[key] = float(out[key])
                    except Exception:
                        out[key] = None
            return out
        except Exception:
            return None

    def _fg_history_eod_close(self, index: str,
                              entry_date: date) -> Optional[tuple[datetime, float]]:
        """Last available history bar close for `entry_date` (warm-up cache)."""
        try:
            builder = (getattr(self, "candles", None) or {}).get(index)
            if builder is None:
                return None
            bars = list(getattr(builder, "candles", None) or [])
            current = getattr(builder, "current", None)
            if isinstance(current, dict):
                bars.append(current)
            matches = []
            for bar in bars:
                try:
                    start = bar.get("start")
                    if isinstance(start, pd.Timestamp):
                        start = start.to_pydatetime()
                    if isinstance(start, datetime) and start.date() == entry_date:
                        close = float(bar["close"])
                        if np.isfinite(close) and close > 0:
                            matches.append((start, close))
                except Exception:
                    continue
            if not matches:
                return None
            matches.sort(key=lambda item: item[0])
            return matches[-1]
        except Exception:
            return None

    def _reconcile_failed_gap_ledgers(self,
                                      now: Optional[datetime] = None) -> int:
        """Adopt/close open shadow rows left by a previous process.

        Stale rows from an earlier session are closed at that session's last
        available history close (EOD). Same-day open rows are restored into
        the in-memory `in_trade` state so later bars can stop them out. If no
        historical close is available the row is still marked with
        RECONCILE_NO_PRICE so it can never remain an orphan forever; option
        exit P&L is left blank/fail-open when no historical quote exists.
        """
        now = now or now_ist()
        today = now.date()
        arms = (
            ("fg", "failed_gap_shadow", "short", "_fg_trades_csv_path",
             "_fg_state", "_fg_stop", "_fg_entry_price", "_fg_entry_time"),
            ("fgd", "failed_gap_down_shadow", "long",
             "_fgd_trades_csv_path", "_fgd_state", "_fgd_stop",
             "_fgd_entry_price", "_fgd_entry_time"),
        )

        def _num(value) -> Optional[float]:
            try:
                if value is None or pd.isna(value):
                    return None
                out = float(value)
                return out if np.isfinite(out) else None
            except Exception:
                return None

        total = 0
        for (arm, flag_attr, direction, path_attr, state_attr, stop_attr,
             entry_price_attr, entry_time_attr) in arms:
            if not getattr(self.cfg, flag_attr, False):
                continue
            path = getattr(self, path_attr, None)
            if not path or not os.path.exists(path) \
                    or os.path.getsize(path) == 0:
                continue
            try:
                df = pd.read_csv(path)
            except Exception as exc:
                logging.warning(
                    "[FG-SHADOW] Could not read %s for reconciliation: %s",
                    path, exc)
                continue
            if df.empty:
                continue
            if "exit_reason" in df.columns:
                er = df["exit_reason"]
                open_mask = er.isna() | er.astype(str).str.strip().isin(
                    ["", "nan", "None"])
            else:
                open_mask = pd.Series(True, index=df.index)
            open_ids = list(df.index[open_mask])
            if not open_ids:
                continue
            if "entry_time" in df.columns:
                parsed_entry = pd.to_datetime(df["entry_time"], errors="coerce")
            else:
                parsed_entry = pd.Series(pd.NaT, index=df.index)

            # Same-day rows still in session: adopt the latest open row per
            # index instead of closing a live shadow trade early.
            live_groups: dict[str, list] = {}
            for ridx in open_ids:
                ts = parsed_entry.get(ridx)
                if pd.isna(ts):
                    continue
                try:
                    edate = ts.date()
                except Exception:
                    continue
                idx_name = (str(df.at[ridx, "index"])
                            if "index" in df.columns else "")
                if edate == today and now.time() < dtime(15, 30):
                    live_groups.setdefault(idx_name, []).append((ts, ridx))
            adopt_ids = {}
            for idx_name, rows in live_groups.items():
                rows.sort(key=lambda item: item[0])
                adopt_ids[rows[-1][1]] = idx_name

            changed = False
            for ridx in open_ids:
                row = df.loc[ridx]
                index = (str(row.get("index", ""))
                         if "index" in df.columns else "")
                opt = self._fg_option_from_ledger_row(row)
                ts = parsed_entry.get(ridx)
                if ridx in adopt_ids:
                    state_map = getattr(self, state_attr, None)
                    if isinstance(state_map, dict):
                        state_map[index] = "in_trade"
                    for attr, value in (
                            (stop_attr, _num(row.get("stop_spot"))),
                            (entry_price_attr, _num(row.get("entry_spot"))),
                            (entry_time_attr,
                             ts.to_pydatetime() if not pd.isna(ts) else None)):
                        mapping = getattr(self, attr, None)
                        if isinstance(mapping, dict):
                            mapping[index] = value
                    self._fg_option_slot_set(arm, index, opt)
                    total += 1
                    logging.info(
                        "[FG-SHADOW] Restored open %s shadow trade for %s "
                        "from ledger entry %s", direction, index, ts)
                    continue

                entry_dt = (ts.to_pydatetime()
                            if not pd.isna(ts) else None)
                entry_date = entry_dt.date() if entry_dt is not None else None
                if entry_date is None:
                    exit_reason = "RECONCILE_NO_PRICE"
                    exit_dt, exit_price = None, None
                elif entry_date == today:
                    exit_reason = "RECONCILE_DUPLICATE"
                    exit_dt, exit_price = None, None
                else:
                    hist = self._fg_history_eod_close(index, entry_date)
                    if hist is not None:
                        exit_dt, exit_price = hist
                        exit_reason = "EOD"
                    else:
                        exit_reason = "RECONCILE_NO_PRICE"
                        exit_dt, exit_price = None, None

                for col in ("exit_time", "exit_spot", "exit_reason",
                            "move_pts", "r_multiple"):
                    if col not in df.columns:
                        df[col] = np.nan
                    df[col] = df[col].astype(object)
                entry_val = _num(row.get("entry_spot"))
                stop_val = _num(row.get("stop_spot"))
                move_pts = None
                r_multiple = None
                if exit_price is not None and entry_val is not None:
                    if direction == "short":
                        move_pts = entry_val - exit_price
                        risk = (stop_val - entry_val
                                if stop_val is not None else None)
                    else:
                        move_pts = exit_price - entry_val
                        risk = (entry_val - stop_val
                                if stop_val is not None else None)
                    if move_pts is not None and risk is not None and risk > 0:
                        r_multiple = move_pts / risk
                df.at[ridx, "exit_time"] = (
                    exit_dt if exit_dt is not None else None)
                df.at[ridx, "exit_spot"] = (
                    float(exit_price) if exit_price is not None else None)
                df.at[ridx, "exit_reason"] = exit_reason
                df.at[ridx, "move_pts"] = move_pts
                df.at[ridx, "r_multiple"] = r_multiple
                if opt is not None:
                    option_exit = self._fg_option_exit_fields(
                        index, opt, None, exit_reason)
                    if option_exit is not None:
                        for col, val in option_exit.items():
                            if col not in df.columns:
                                df[col] = np.nan
                            df[col] = df[col].astype(object)
                            df.at[ridx, col] = val
                changed = True
                total += 1
                logging.warning(
                    "[FG-SHADOW] Reconciled stale open %s shadow trade for "
                    "%s (%s) -> %s at %s",
                    direction, index, entry_dt, exit_reason, exit_price)
            if changed:
                with self._csv_lock:
                    df.to_csv(path, index=False, encoding="utf-8")
        return total

    def _soft_daily_row(self) -> dict:
        """Soft observability summary columns for daily.csv."""
        row: dict = {}
        try:
            for index, snap in self.constituent_impact_snapshots.items():
                key = index.lower()
                if snap is None:
                    continue
                row[f"soft_{key}_breadth_pct"] = snap.get("breadth_pct")
                row[f"soft_{key}_ff_move_pct"] = snap.get("ff_move_pct")
                row[f"soft_{key}_ff_breadth_pct"] = snap.get("ff_breadth_pct")
                row[f"soft_{key}_breadth_gap_pct"] = snap.get("breadth_gap_pct")
                row[f"soft_{key}_breadth_ex_top5_pct"] = snap.get(
                    "breadth_ex_top5_pct")
                row[f"soft_{key}_dispersion_pct"] = snap.get("dispersion_pct")
                row[f"soft_{key}_weight_coverage_pct"] = snap.get(
                    "weight_coverage")
                row[f"soft_{key}_top5_impact_pp"] = snap.get("top5_impact_pp")
                row[f"soft_{key}_rest_impact_pp"] = snap.get("rest_impact_pp")
                daily = snap.get("daily_regime") or {}
                if daily:
                    row[f"soft_{key}_ad_line"] = daily.get("ad_line")
                    row[f"soft_{key}_mcclellan"] = daily.get("mcclellan_osc")
                    row[f"soft_{key}_new_highs_52w"] = daily.get("new_highs_52w")
                    row[f"soft_{key}_new_lows_52w"] = daily.get("new_lows_52w")
                    row[f"soft_{key}_pct_above_200dma"] = daily.get(
                        "pct_above_200dma")
                pos = self.option_positioning.get(index) or {}
                row[f"soft_{key}_pcr_oi"] = pos.get("pcr_oi")
                row[f"soft_{key}_gex_proxy_cr"] = pos.get("gex_proxy_cr")
                row[f"soft_{key}_option_straddle_pct"] = pos.get(
                    "atm_straddle_pct")
                row[f"soft_{key}_option_straddle_chg_pct"] = pos.get(
                    "option_straddle_chg_pct")
                row[f"soft_{key}_option_oi_chg_pct"] = pos.get(
                    "option_oi_chg_pct")
                row[f"soft_{key}_option_spot_chg_pct"] = pos.get(
                    "option_spot_chg_pct")
                row[f"soft_{key}_option_move_major"] = pos.get(
                    "option_move_major")
                row[f"soft_{key}_option_move_reasons"] = pos.get(
                    "option_move_reasons")
                row[f"soft_{key}_option_pcr_chg"] = pos.get("option_pcr_chg")
                row[f"soft_{key}_option_gex_chg_cr"] = pos.get(
                    "option_gex_chg_cr")
                row[f"soft_{key}_gex_regime"] = classify_gex_regime(
                    pos.get("gex_proxy_cr"))
                arb = self.arbitrage_latest.get(index) or {}
                row[f"soft_{key}_basis_pp"] = arb.get("basis_pp")
                row[f"soft_{key}_basis_direction"] = arb.get("basis_direction")
                row[f"soft_{key}_basis_alert"] = arb.get("basis_alert")
                row[f"soft_{key}_arb_opportunity"] = arb.get(
                    "arb_opportunity")
                row[f"soft_{key}_option_flow_bias"] = arb.get(
                    "option_flow_bias")
                row[f"soft_{key}_option_vs_basket_divergence"] = arb.get(
                    "option_vs_basket_divergence")
                row[f"soft_{key}_realized_vs_implied_ratio"] = arb.get(
                    "realized_vs_implied_ratio")
                vt = classify_vol_timing(
                    realized_vs_implied=arb.get("realized_vs_implied_ratio"),
                    option_straddle_pct=(
                        pos.get("atm_straddle_pct")
                        if isinstance(pos, dict) and pos.get("atm_straddle_pct") is not None
                        else arb.get("option_straddle_pct")))
                row[f"soft_{key}_vol_timing_signal"] = vt.get(
                    "vol_timing_signal")
                row[f"soft_{key}_vol_timing_score"] = vt.get(
                    "vol_timing_score")
                row[f"soft_{key}_vol_timing_reasons"] = vt.get(
                    "vol_timing_reasons")
                hedge = self.basket_hedge_latest.get(index) or {}
                row[f"soft_{key}_basket_signal"] = hedge.get("basket_signal")
                row[f"soft_{key}_hedge_instrument"] = hedge.get(
                    "hedge_instrument")
                row[f"soft_{key}_hedge_cost_pct"] = hedge.get("hedge_cost_pct")
                row[f"soft_{key}_hedge_cost_vs_expected"] = hedge.get(
                    "hedge_cost_vs_expected")
                row[f"soft_{key}_hedge_verdict"] = hedge.get("hedge_verdict")
                row[f"soft_{key}_hedged_basket_makes_sense"] = hedge.get(
                    "hedged_basket_makes_sense")
                row[f"soft_{key}_hedge_basis_risk"] = hedge.get("basis_risk")
                shadow = (getattr(self, "shadow_hedge_latest", {}) or {}).get(index) or {}
                shadow_closed = str(shadow.get("status", "")).upper() == "CLOSED"
                row[f"soft_{key}_shadow_hedge_status"] = (
                    shadow.get("status") or "NONE")
                row[f"soft_{key}_shadow_hedge_instrument"] = shadow.get(
                    "hedge_instrument")
                row[f"soft_{key}_shadow_hedge_option_type"] = shadow.get(
                    "option_type")
                row[f"soft_{key}_shadow_hedge_strike"] = shadow.get("strike")
                row[f"soft_{key}_shadow_hedge_notional_rupees"] = shadow.get(
                    "notional_rupees")
                row[f"soft_{key}_shadow_hedge_cost_rupees"] = shadow.get(
                    "entry_premium_rupees")
                row[f"soft_{key}_shadow_hedge_cost_pct"] = shadow.get(
                    "entry_cost_pct")
                row[f"soft_{key}_shadow_hedge_value_rupees"] = (
                    shadow.get("exit_value_rupees") if shadow_closed
                    else shadow.get("market_value_rupees"))
                row[f"soft_{key}_shadow_hedge_benefit_rupees"] = (
                    shadow.get("realized_benefit_rupees") if shadow_closed
                    else shadow.get("hedge_benefit_rupees"))
                row[f"soft_{key}_shadow_hedge_pnl_rupees"] = (
                    shadow.get("realized_pnl_rupees") if shadow_closed
                    else shadow.get("hedge_pnl_rupees"))
                row[f"soft_{key}_shadow_hedge_pnl_pct_notional"] = (
                    shadow.get("realized_pnl_pct_notional") if shadow_closed
                    else shadow.get("hedge_pnl_pct_notional"))
                row[f"soft_{key}_shadow_hedge_underlying_move_pct"] = (
                    shadow.get("underlying_move_pct"))
                row[f"soft_{key}_shadow_hedge_entry_verdict"] = shadow.get(
                    "entry_verdict")
                row[f"soft_{key}_shadow_hedge_close_reason"] = shadow.get(
                    "close_reason")
                whip = self.whiplash_latest.get(index) or {}
                row[f"soft_{key}_whiplash_score"] = whip.get(
                    "whiplash_score")
                row[f"soft_{key}_whiplash_level"] = whip.get(
                    "whiplash_level")
                row[f"soft_{key}_whiplash_factors"] = ",".join(
                    whip.get("whiplash_factors") or [])
                row[f"soft_{key}_whiplash_actions"] = ",".join(
                    whip.get("whiplash_actions") or [])
                row[f"soft_{key}_hedge_tier"] = whip.get("hedge_tier")
                row[f"soft_{key}_insurance_cost_pct"] = whip.get(
                    "insurance_cost_pct")
                cal = self._calendar_context(index)
                row[f"soft_{key}_days_to_expiry"] = cal.get("days_to_expiry")
                row[f"soft_{key}_is_expiry_day"] = cal.get("is_expiry_day")
                row[f"soft_{key}_is_monthly_expiry"] = cal.get(
                    "is_monthly_expiry")
                vix_val = getattr(self, "india_vix", None)
                row[f"soft_{key}_vix_change_pct"] = compute_vix_change_pct(
                    vix_val, getattr(self, "vix_prev_close", None))
                vix1d = compute_vix1d_proxy(
                    vix_pct=vix_val,
                    straddle_pct=pos.get("atm_straddle_pct"),
                    dte_days=pos.get("dte_days"))
                row[f"soft_{key}_vix1d_proxy"] = vix1d.get("vix1d_proxy")
                row[f"soft_{key}_vix1d_source"] = vix1d.get("vix1d_source")
                intraday = None
                idf = getattr(self, "indicator_df", None)
                if isinstance(idf, dict):
                    intraday = idf.get(index)
                spot = None
                last_spots = getattr(self, "last_spot_price", None)
                if isinstance(last_spots, dict):
                    spot = last_spots.get(index)
                vwap = compute_vwap_proxy(intraday=intraday, spot=spot)
                row[f"soft_{key}_spot_vs_vwap_pct"] = vwap.get(
                    "spot_vs_vwap_pct")
                row[f"soft_{key}_vwap_side"] = vwap.get("vwap_side")
                row[f"soft_{key}_vwap_proxy"] = vwap.get("vwap_proxy")
                row[f"soft_{key}_vwap_proxy_value"] = vwap.get(
                    "vwap_proxy_value")
                latest_sig = {}
                sig_latest = getattr(self, "soft_signal_latest", None)
                if isinstance(sig_latest, dict):
                    latest_sig = sig_latest.get(index) or {}
                row[f"soft_{key}_wick_rejection_ratio"] = latest_sig.get(
                    "wick_rejection_ratio")
                row[f"soft_{key}_volume_ratio"] = latest_sig.get("volume_ratio")
                if "would_pass_second_close" in latest_sig:
                    row[f"soft_{key}_would_pass_second_close"] = latest_sig.get(
                        "would_pass_second_close")
                    row[f"soft_{key}_would_pass_retest"] = latest_sig.get(
                        "would_pass_retest")
                else:
                    counts = getattr(self, "_breakout_close_count", None)
                    retests = getattr(self, "_breakout_retest_seen", None)
                    flags = compute_confirmation_flags(
                        counts.get(index) if isinstance(counts, dict) else None,
                        (retests.get(index)
                         if isinstance(retests, dict) else None))
                    row[f"soft_{key}_would_pass_second_close"] = flags.get(
                        "would_pass_second_close")
                    row[f"soft_{key}_would_pass_retest"] = flags.get(
                        "would_pass_retest")
            impact = self._shadow_hedge_context()
            if impact:
                for imp_key, imp_val in impact.items():
                    row[f"soft_{imp_key}"] = imp_val
            flow = self.flow_snapshot or {}
            row["soft_fii_net_cr"] = flow.get("fii_net_cr")
            row["soft_dii_net_cr"] = flow.get("dii_net_cr")
            row["soft_fii_dii_net_cr"] = flow.get("fii_dii_net_cr")
            row["soft_flows_date"] = flow.get("date")
            cal0 = self._calendar_context("NIFTY")
            row["soft_rebalance_window"] = cal0.get("rebalance_window")
            row["soft_rebalance_phase"] = cal0.get("rebalance_phase")
            row["soft_rebalance_date"] = cal0.get("rebalance_date")
        except Exception as exc:
            logging.debug("Soft daily row failed: %s", exc)
        return row

    # -------------------------------------------------------------- notify
    def _notify(self, msg: str) -> None:
        """Queue a message for ntfy (mobile). Never blocks the trading loop.

        The push runs on a daemon thread with its own retries. Doing the retries
        inline blocked the WebSocket callback for up to 3 x (5s + 1s) = 21s per
        message during an ntfy outage, so a stop-loss could be missed while the
        bot waited on a notification.
        """
        try:
            self._notify_queue.put_nowait(msg)
            return
        except queue.Full:
            pass
        except Exception as exc:               # pragma: no cover - defensive
            logging.warning("Could not queue ntfy message: %s | %s", exc, msg)
            return
        with self._notify_lock:
            # Re-check: the worker may have drained a slot while we failed.
            try:
                self._notify_queue.put_nowait(msg)
                return
            except queue.Full:
                pass
            # Still full. Drop the OLDEST message rather than the newest: the
            # newest is the one the operator most needs (entry/exit), and the
            # queue must not grow without bound if the worker has died.
            try:
                oldest = self._notify_queue.get_nowait()
                self._notify_queue.task_done()
            except queue.Empty:                # pragma: no cover - race
                oldest = None
            try:
                self._notify_queue.put_nowait(msg)
            except queue.Full:                 # pragma: no cover - race
                logging.warning("ntfy queue full; dropped the newest message | %s",
                                msg)
                return
            logging.warning("ntfy queue full; dropped the oldest message | %s",
                            oldest)

    def _notify_worker(self) -> None:
        """Drain the queue, retrying each push; logs any message it loses."""
        while True:
            msg = self._notify_queue.get()
            try:
                self._push_ntfy(msg)
            except Exception as exc:           # pragma: no cover - defensive
                logging.warning("ntfy worker error: %s | %s", exc, msg)
            finally:
                self._notify_queue.task_done()

    def _push_ntfy(self, msg: str) -> None:
        """One message, up to notify_retries attempts, then log and give up."""
        err = ntfy_send(msg, tag=self.tag, retries=self.cfg.notify_retries,
                        sleep=self.cfg.notify_retry_sleep)
        if err is not None:
            # A lost alert used to leave no trace at all, so the phone log had
            # holes exactly when the network was flaky. Log it and keep trading.
            logging.warning("ntfy push failed after %d attempt(s): %s | [%s] %s",
                            self.cfg.notify_retries, err, self.tag, msg)

    # ------------------------------------------------------------ session
    def _square_off(self, reason: str, outcome: str = "EOD_EXIT") -> None:
        for index in self.indices:
            # Snapshot the position under the lock; the network quote below runs
            # outside it, and the position is re-read under the lock before use.
            with self.lock:
                tr = self.positions[index]
            if tr is None:
                continue
            symbol = tr["symbol"]
            # Always ask Kite for a fresh quote. The last WebSocket tick can be
            # minutes stale (or missing entirely), and squaring off at a stale
            # mark silently books the wrong P&L.
            price = self._fetch_ltp(symbol, exchange=option_exchange(index))
            if price is None:
                price = self.last_option_ltp.get(self._option_token_for(index))
                if price is not None:
                    logging.warning("[EOD] Fresh quote for %s unavailable; "
                                    "squaring off at last tick Rs.%.2f.",
                                    symbol, price)
            if price is None:
                logging.error("[EOD] Cannot square off %s %s: no LTP available. "
                              "Square this position off MANUALLY.",
                              index, symbol)
                continue
            with self.lock:
                # The WebSocket thread can book this trade while the quote above
                # is in flight: the fetch is a network call, and a stop/target
                # tick may land in that window. Re-read under the lock instead of
                # trusting the snapshot, or the `.get()` below raises
                # AttributeError on None and takes down the heartbeat loop.
                live = self.positions[index]
                if live is None:
                    logging.info("[EOD] %s was already closed by a tick while "
                                 "fetching its square-off quote; nothing to do.",
                                 index)
                    self._square_off_price.pop(index, None)
                    continue
                if live.get("symbol") != symbol:
                    # A new trade opened on the same index in the meantime. The
                    # price belongs to the old contract, so it must not be used.
                    logging.warning("[EOD] %s now holds %s, not %s; skipping "
                                    "this square-off.", index,
                                    live.get("symbol"), symbol)
                    self._square_off_price.pop(index, None)
                    continue
                # Record why before booking, so the report can name the trigger.
                if not live.get("exit_reason"):
                    live["exit_reason"] = reason
                # heartbeat() at session_end and stop() both call this. If the
                # first attempt fell back to the last tick and the second gets a
                # fresh quote, the two would book different prices for the same
                # trade. Reuse the price already committed to for this index.
                pending = self._square_off_price.get(index)
                if pending is not None:
                    logging.warning("[EOD] %s already has a pending square-off "
                                    "price Rs.%.2f; reusing it instead of "
                                    "Rs.%.2f.", symbol, pending, price)
                    price = pending
                self._exit_trade(price, now_ist(), outcome, index, note=reason,
                                 exit_source="halt" if outcome == "HALT_EXIT"
                                 else "eod")
                # Only remember it while the position is still open; a successful
                # exit clears the position, so a stale entry cannot leak.
                if self.positions[index] is not None:
                    self._square_off_price[index] = price
                else:
                    self._square_off_price.pop(index, None)

    def _roll_day_if_needed(self) -> None:
        today = now_ist().date()
        if today != self.current_day:
            # Under the lock: _exit_trade (ticker thread) updates capital,
            # day_realized_pnl and trades_today while holding it; resetting them
            # here without the lock could drop a trade's P&L from the day total
            # or snapshot a half-updated capital as the new day's start.
            with self.lock:
                # Read the closing day from the CSV: a mid-session restart resets
                # the in-memory counters, so the log is the only complete record.
                stats = self._day_stats(self.current_day)
                if stats is None:
                    stats = (self.trades_today, self.day_realized_pnl)
                trades, day_pnl = stats
                logging.info("[DAY] %s closed with %d trades, day P&L Rs.%.2f, balance Rs.%.2f",
                             self.current_day, trades, day_pnl, self.capital)
                self._notify(
                    f"[EOD] Day closed: {self.current_day} | trades: {trades} | "
                    f"Day P&L Rs.{day_pnl:,.0f} | Balance Rs.{self.capital:,.0f}"
                )
                # Session summary for the CLOSING day, before the counters reset.
                # Close paper shadow hedges at day roll (log-only, never touches ledger).
                try:
                    self._close_shadow_hedges("day_roll", now_ist())
                except Exception:
                    logging.debug("Day-roll shadow hedge close failed.")
                try:
                    self._fg_force_close_all("EOD")
                except Exception:
                    logging.debug("Day-roll failed-gap shadow close failed.")
                try:
                    self._fgd_force_close_all("EOD")
                except Exception:
                    logging.debug("Day-roll failed-gap-down shadow close failed.")
                self._day_session_end = now_ist()
                self._write_daily_row(self.current_day)
                self.current_day = today
                self.trades_today = 0
                self.day_start_capital = self.capital
                self.day_realized_pnl = 0.0
                self.trading_halted_today = False
                self.halt_reason = ""
                self._pending_halt_flatten = False
                self._halt_flatten_attempt = None
                # New session: the forced-reconnect budget resets (holiday cap).
                self._force_reconnects_today = 0
                self._force_reconnect_cap_alerted = False
                self._day_session_start = now_ist()
                self._day_session_end = None
                self._day_reconnects = 0
                self._day_rest_fallbacks = 0
                self._day_reprimes = 0
                self._day_warmup_misses = 0
                self._day_missed_candles = 0
                self._day_drift_bars = 0
                self._day_drift_dhigh = 0.0
                self._day_drift_dlow = 0.0
                self._day_reconcile_bars = 0
                self._day_reconcile_misses = 0
                self._day_equity_peak = self.capital
                self._day_max_dd = 0.0
                self._day_max_dd_pct = 0.0
                self._day_open_gap = {i: None for i in self.indices}
                self._today_open = {i: None for i in self.indices}
                self._path_last_sample = {i: None for i in self.indices}
                # Reset failed-gap shadow state machine for the new session.
                for _i in self.indices:
                    self._fg_state[_i] = None
                    self._fg_day_open[_i] = None
                    self._fg_gap_pct[_i] = None
                    self._fg_morning_high[_i] = None
                    self._fg_mc_low[_i] = None
                    self._fg_failure_time[_i] = None
                    self._fg_signal_time[_i] = None
                    self._fg_signal_close[_i] = None
                    self._fg_stop[_i] = None
                    self._fg_entry_price[_i] = None
                    self._fg_entry_time[_i] = None
                    self._fgd_state[_i] = None
                    self._fgd_day_open[_i] = None
                    self._fgd_gap_pct[_i] = None
                    self._fgd_morning_low[_i] = None
                    self._fgd_mc_high[_i] = None
                    self._fgd_failure_time[_i] = None
                    self._fgd_signal_time[_i] = None
                    self._fgd_signal_close[_i] = None
                    self._fgd_stop[_i] = None
                    self._fgd_entry_price[_i] = None
                    self._fgd_entry_time[_i] = None
                for _opt_attr in ("_fg_option", "_fgd_option"):
                    _opt_map = getattr(self, _opt_attr, None)
                    if isinstance(_opt_map, dict):
                        for _i in self.indices:
                            _opt_map[_i] = None
                for _cache_attr in ("_fg_quote_cache", "_fg_plan_cache"):
                    _cache = getattr(self, _cache_attr, None)
                    if isinstance(_cache, dict):
                        for _i in self.indices:
                            _cache[_i] = {}
                _prefetch_bar = getattr(self, "_fg_prefetch_bar", None)
                if isinstance(_prefetch_bar, dict):
                    for _i in self.indices:
                        _prefetch_bar[_i] = None
                # Soft observability: reset per-session breadth history / alerts.
                self.constituent_breadth_history = {
                    i: deque(maxlen=max(SOFT_BREADTH_WINDOWS))
                    for i in self.indices
                }
                self._last_breadth_history_key = {
                    i: None for i in self.indices
                }
                self.soft_latest = {i: {} for i in self.indices}
                self.soft_signal_latest = {i: {} for i in self.indices}
                try:
                    if self.india_vix is not None:
                        self.vix_prev_close = float(self.india_vix)
                except Exception:
                    pass
                self.arbitrage_latest = {i: {} for i in self.indices}
                self.basket_hedge_latest = {i: {} for i in self.indices}
                self.whiplash_latest = {i: {} for i in self.indices}
                self.shadow_hedge_active = {i: None for i in self.indices}
                self.shadow_hedge_closed_history = []
                self.shadow_hedge_latest = {i: {} for i in self.indices}
                self._last_option_positioning_fetch = None
                self._last_flow_attempt_date = None
                self._last_daily_write = now_ist()
                logging.info("[DAY] New session %s | capital Rs.%.2f | daily loss limit Rs.%.2f",
                             today, self.capital,
                             self.capital * self.cfg.max_daily_loss_pct)

    def _check_staleness(self) -> None:
        now = now_ist()
        if not (dtime(9, 20) <= now.time() <= dtime(15, 30)):
            return
        for index in self.indices:
            ts = self.last_spot_tick[index]
            if ts is None:
                # Never ticked: measure from the socket connect (or process
                # start when on_connect never fired), so the 24 Nov case
                # (connected, zero ticks) is warned about, not skipped.
                ref = self._feed_since if self._feed_since is not None \
                    else self._started_at
                age = (now - ref).total_seconds()
                detail = "since %s" % ref.strftime("%H:%M:%S")
            else:
                age = (now - ts).total_seconds()
                detail = "last tick %s" % ts.strftime("%H:%M:%S")
            if age > 300 and (self.last_stale_warning is None or
                              (now - self.last_stale_warning).total_seconds() > 300):
                self.last_stale_warning = now
                logging.warning("No %s spot tick for %.0f seconds (%s) - check "
                                "the WebSocket.", index, age, detail)

    def _check_vix_staleness(self) -> None:
        """Rule 9 needs a live VIX. Warn if the feed goes quiet mid-session."""
        if not self.cfg.vix_filter:
            return
        now = now_ist()
        if not (dtime(9, 20) <= now.time() <= dtime(15, 30)):
            return
        if self.last_vix_time is None:
            age = float("inf")
        else:
            age = (now - self.last_vix_time).total_seconds()
        if age <= 600:
            return
        if self.last_vix_warning is not None and \
                (now - self.last_vix_warning).total_seconds() < 900:
            return
        self.last_vix_warning = now
        if self.last_vix_time is None:
            logging.warning("India VIX has never printed; rule 9 is %s.",
                            "BLOCKING entries (vix_required=True)" if self.cfg.vix_required
                            else "failing OPEN - entries are NOT VIX-filtered")
        else:
            logging.warning("India VIX last updated %s (%.0f min ago); rule 9 is "
                            "using a stale value. Check the VIX subscription.",
                            self.last_vix_time.strftime("%H:%M"), age / 60.0)

    def _option_feed_fallback(self) -> None:
        """Re-price open positions over REST when their option feed goes quiet.

        Stops/targets are only evaluated on option ticks (_on_option_tick). If
        the option subscription dies while spot ticks continue, the position
        would have NO stop until the 15:25 square-off. The heartbeat (main
        thread, independent of the ticker thread) closes that gap: when an index
        has had no option tick for option_feed_stale_seconds, fetch its LTP over
        REST and run the same stop/target/scale logic via _on_option_tick.
        """
        if self.cfg.option_feed_stale_seconds <= 0:
            return
        now = now_ist()
        if not (dtime(9, 20) <= now.time() <= dtime(15, 30)):
            return
        stale_for = self.cfg.option_feed_stale_seconds
        for index in self.indices:
            tr = self.positions[index]
            if tr is None:
                continue
            last = self.last_option_tick.get(index)
            if last is not None and (now - last).total_seconds() < stale_for:
                continue                       # feed live; ticks evaluate the stop
            # Throttle REST attempts to once per stale window so a dead feed does
            # not hammer kite.ltp (3 req/s limit) every second.
            attempt = self._last_option_rest.get(index)
            if attempt is not None and (now - attempt).total_seconds() < stale_for:
                continue
            self._last_option_rest[index] = now
            price = self._fetch_ltp(tr["symbol"], exchange=option_exchange(index))
            if price is None or price <= 0:
                logging.warning("[FEED] %s option feed stale (last tick %s) and REST "
                                "price unavailable; stop NOT evaluated.",
                                index, "never" if last is None
                                else last.strftime("%H:%M:%S"))
                continue
            age = float("inf") if last is None else (now - last).total_seconds()
            logging.warning("[FEED] %s option feed stale (%.0fs, last %s); re-priced "
                            "Rs.%.2f over REST.", index, age,
                            "never" if last is None else last.strftime("%H:%M:%S"),
                            price)
            self._day_rest_fallbacks += 1
            self._on_option_tick(index, price, now, source="rest")

    def _force_reconnect_if_spot_dead(self) -> None:
        """Force a WebSocket reconnect when the spot feed is silently dead.

        A socket can stay "connected" while no ticks arrive (24 Nov: connected
        at 08:28, zero spot ticks all day). The library only reconnects on a
        dropped socket, so a silently-dead-but-open one never recovers and the
        bot produces no candles/signals. We send a close frame (_close, NOT
        close(), which would call stop_retry and disable reconnection); the
        factory then reconnects and on_connect re-subscribes and re-primes.
        """
        cfg = self.cfg.spot_feed_reconnect_seconds
        if cfg <= 0 or self.kws is None:
            return
        now = now_ist()
        if not (dtime(9, 20) <= now.time() <= dtime(15, 30)):
            return
        # Only when the socket claims to be connected; a real drop is already
        # handled by the library's own reconnect.
        try:
            if not self.kws.is_connected():
                return
        except Exception:
            return
        dead = []
        for i in self.indices:
            last = self.last_spot_tick.get(i)
            # No tick EVER (24 Nov: socket up, zero ticks all day) is the case
            # this watchdog was written for - last_spot_tick is still None, so
            # the old `is not None` check skipped exactly that index. Fall back
            # to the socket's connect time (on_connect). A socket that never
            # completes the handshake is NOT handled here: is_connected() is
            # False for it, and the library owns that reconnect; the staleness
            # warning covers it with the _started_at baseline.
            ref = last
            if ref is None:
                if self._feed_since is not None:
                    ref = self._feed_since
                else:
                    ref = self._started_at
            if (now - ref).total_seconds() >= cfg:
                dead.append(i)
        if not dead:
            return
        if (self._last_force_reconnect is not None
                and (now - self._last_force_reconnect).total_seconds() < cfg):
            return                            # throttled
        cap = self.cfg.spot_feed_reconnect_max_per_day
        if cap > 0 and self._force_reconnects_today >= cap:
            # Market holiday: zero ticks all day would otherwise force a
            # reconnect (and a re-prime fetch) every cfg seconds. Cap it and
            # alert once; the staleness warning still fires every 5 minutes.
            if not self._force_reconnect_cap_alerted:
                self._force_reconnect_cap_alerted = True
                logging.warning("[FEED] forced-reconnect cap (%d/day) reached; "
                                "not forcing more today.", cap)
                self._notify(f"[FEED] {self.tag or 'bot'} forced-reconnect cap "
                             f"({cap}/day) reached - no spot ticks all day. "
                             f"Market holiday or a dead feed; check manually.")
            return
        self._last_force_reconnect = now
        self._force_reconnects_today += 1
        logging.warning("[FEED] no %s spot tick for >= %.0fs while connected; "
                        "forcing a WebSocket reconnect.",
                        "/".join(dead), cfg)
        try:
            self.kws._close()   # send close frame only; library reconnects
        except Exception:
            logging.exception("[FEED] forced reconnect failed.")

    def _fetch_bar(self, token: int, bar_start: datetime,
                   retries: Optional[int] = None) -> Optional[dict]:
        """Exchange OHLC for one 15m bar (by its start), or None.

        Narrow ±1-day window so this is cheap; used to reconcile a just-closed
        live (tick-built) bar against the authoritative exchange candle.
        """
        attempts = max(1, int(retries if retries is not None
                               else self.cfg.quote_retries))
        for attempt in range(1, attempts + 1):
            try:
                rows = self.kite.historical_data(
                    token, bar_start - timedelta(days=1),
                    bar_start + timedelta(days=1), "15minute", continuous=False)
                for r in rows or []:
                    ts = r.get("date")
                    if isinstance(ts, pd.Timestamp):
                        ts = ts.to_pydatetime()
                    if ts is not None and ts.tzinfo is not None:
                        ts = ts.astimezone(IST).replace(tzinfo=None)
                    if ts == bar_start:
                        return {"open": float(r["open"]), "high": float(r["high"]),
                                "low": float(r["low"]), "close": float(r["close"]),
                                "volume": float(r.get("volume") or 0.0)}
                return None
            except Exception as exc:
                if _is_auth_failure(exc):
                    raise
                logging.warning("Bar reconcile fetch for %s %s failed (attempt "
                                "%d/%d): %s", token, bar_start.strftime("%H:%M"),
                                attempt, attempts, exc)
                if attempt < attempts:
                    time_mod.sleep(self.cfg.quote_retry_sleep)
        return None

    def _archive_bar(self, index: str, bar: dict, bar_start: datetime,
                     oh: dict) -> None:
        """Record one closed bar's exchange OHLC beside the live bar.

        Shared by the pre-signal reconcile and the heartbeat sweep, so the
        archive row and the drift counters are written exactly once per bar
        whichever path got there first.
        """
        live_len = bar["high"] - bar["low"]
        true_len = oh["high"] - oh["low"]
        # Archive the authoritative bar alongside the live one, so the drift
        # analysis (and any later re-backtest) has the exchange OHLC on disk
        # instead of only the summed [DRIFT] log lines.
        self._append_fixed_csv(self._ohlc_csv_path, {
            "index": index,
            "bar_start": bar_start,
            "open": oh.get("open"),
            "high": oh.get("high"),
            "low": oh.get("low"),
            "close": oh.get("close"),
            "volume": oh.get("volume"),
            "live_high": bar["high"],
            "live_low": bar["low"],
            "d_high": oh["high"] - bar["high"],
            "d_low": oh["low"] - bar["low"],
        }, OHLC_CSV_COLUMNS)
        if self.cfg.reconcile_drift_log:
            logging.info(
                "[DRIFT] %s %s bar | live H/L %.1f/%.1f len %.1f vs exchange "
                "%.1f/%.1f len %.1f | dHigh %+.2f dLow %+.2f dLen %+.1f",
                index, bar_start.strftime("%H:%M"), bar["high"], bar["low"],
                live_len, oh["high"], oh["low"], true_len,
                oh["high"] - bar["high"], oh["low"] - bar["low"],
                true_len - live_len)
            self._day_drift_bars += 1
            self._day_drift_dhigh += oh["high"] - bar["high"]
            self._day_drift_dlow += oh["low"] - bar["low"]

    def _reconcile_signal_bar(self, index: str) -> bool:
        """Replace the just-closed bar with exchange OHLC before its signal.

        The signal for a bar must be evaluated on the bar the exchange
        published, not on the one this process built from ticks: the close is
        only the last tick before the boundary, and that sampling jitter is
        enough to flip the mother-candle tests (see reconcile_before_signal).

        Runs on the ticker thread but never blocks it for more than
        reconcile_wait_seconds: the request goes to a helper thread and is
        awaited with a deadline. Any failure is fail-open - the live bar is
        traded, the miss is counted, and the heartbeat still archives the
        exchange bar for analysis.
        """
        if not self.cfg.reconcile_before_signal:
            return False
        # Offline harnesses (unit tests, replays) have no history API. The
        # production client always does.
        if not hasattr(self.kite, "historical_data"):
            return False
        builder = self.candles.get(index)
        if builder is None or not builder.candles:
            return False
        bar = builder.candles[-1]
        bar_start = bar["start"]
        # Snapshot the live values: `bar` is the same dict that gets updated in
        # place below, so reading it afterwards would show the exchange numbers
        # on both sides of the log line.
        live = {k: bar[k] for k in ("open", "high", "low", "close")}
        if self._last_reconciled.get(index) == bar_start:
            return False
        # Only a fully closed bar (the in-progress one is `current`, not here).
        if now_ist() < bar_start + timedelta(minutes=builder.interval):
            return False

        token = self.spot_token.get(index)
        budget = max(0.0, float(self.cfg.reconcile_wait_seconds))
        box: dict = {}

        def _work() -> None:
            try:
                box["oh"] = self._fetch_bar(token, bar_start, retries=1)
            except Exception as exc:           # re-raised on the caller thread
                box["err"] = exc

        worker = threading.Thread(target=_work, name=f"recon-{index}",
                                  daemon=True)
        worker.start()
        worker.join(budget)
        err = box.get("err")
        if err is not None:
            if _is_auth_failure(err):
                raise err
            self._day_reconcile_misses += 1
            logging.warning("[RECON] %s %s bar fetch failed (%s); trading the "
                            "live bar.", index, bar_start.strftime("%H:%M"), err)
            return False
        oh = box.get("oh")
        if oh is None:
            self._day_reconcile_misses += 1
            logging.warning(
                "[RECON] %s %s bar not available from the exchange within "
                "%.1fs (%s); trading the live bar.", index,
                bar_start.strftime("%H:%M"), budget,
                "fetch still running" if worker.is_alive() else "no such bar")
            return False

        self._archive_bar(index, live, bar_start, oh)
        with self.lock:
            cur = self.candles[index].candles
            if not cur or cur[-1]["start"] != bar_start:
                # A newer bar arrived while we were fetching. Applying this one
                # now would rewrite a bar that is no longer the last, and the
                # signal for it has already been decided.
                logging.warning("[RECON] %s %s bar moved on during the fetch; "
                                "keeping the live bar.", index,
                                bar_start.strftime("%H:%M"))
                return False
            cur[-1].update(oh)
        self._last_reconciled[index] = bar_start
        self._day_reconcile_bars += 1
        logging.info(
            "[RECON] %s %s bar | close %.2f -> %.2f | body %.1f -> %.1f "
            "(%.1f%% -> %.1f%% of range) | H/L %.1f/%.1f -> %.1f/%.1f",
            index, bar_start.strftime("%H:%M"), live["close"], oh["close"],
            abs(live["close"] - live["open"]),
            abs(oh["close"] - oh["open"]),
            _body_pct(live["open"], live["high"], live["low"], live["close"]),
            _body_pct(oh["open"], oh["high"], oh["low"], oh["close"]),
            live["high"], live["low"], oh["high"], oh["low"])
        return True

    def _reconcile_last_bar(self, index: str) -> None:
        """Compare the just-closed live bar to exchange OHLC; log the drift.

        Live bars come from LTP ticks, whose high/low understate the true range
        (so is_mc's 0.70*length test is easier and mc_high/low are slightly low).
        The fetch runs on the main thread with no lock held; the optional
        replace swaps the bar under the lock. Default is log-only.

        This is the archive/audit pass. The decision itself was already taken
        on the exchange bar by _reconcile_signal_bar, which sets
        _last_reconciled and makes this a no-op for that bar.
        """
        if not (self.cfg.reconcile_drift_log or self.cfg.reconcile_live_bars):
            return
        builder = self.candles[index]
        if not builder.candles:
            return
        bar = builder.candles[-1]
        bar_start = bar["start"]
        if self._last_reconciled.get(index) == bar_start:
            return
        # Only a fully closed bar (the in-progress one is `current`, not here).
        if now_ist() < bar_start + timedelta(minutes=builder.interval):
            return
        oh = self._fetch_bar(self.spot_token[index], bar_start)   # network, no lock
        if oh is None:
            self._last_reconciled[index] = bar_start   # don't retry every second
            logging.debug("[DRIFT] %s %s exchange OHLC unavailable; keeping the "
                          "live bar.", index, bar_start.strftime("%H:%M"))
            return
        self._archive_bar(index, bar, bar_start, oh)
        if self.cfg.reconcile_live_bars:
            with self.lock:
                cur = self.candles[index].candles
                if cur and cur[-1]["start"] == bar_start:
                    cur[-1].update(oh)
                    self.indicator_df[index] = compute_indicators(
                        self.candles[index].closed_dataframe())
        self._last_reconciled[index] = bar_start

    def _process_reprime(self) -> None:
        """Rebuild a gapped candle series from history (main thread).

        _warmup does the network fetch OUTSIDE the lock and applies under it, so
        this is safe to run while the ticker thread is live. Throttled per index
        so a genuinely empty bar (no history to fill it) cannot re-trigger a
        fetch every candle.
        """
        now = now_ist()
        for index in self.indices:
            if not self._reprime_requested[index]:
                continue
            last = self._last_reprime.get(index)
            if last is not None and (now - last).total_seconds() < 300:
                continue                       # throttled; keep the flag for later
            self._reprime_requested[index] = False
            self._last_reprime[index] = now
            try:
                ok = self._warmup(index, notify=False)
            except Exception:
                logging.exception("[REPRIME] %s re-prime failed; keeping the "
                                  "existing series.", index)
                ok = False
            if ok:
                self._day_reprimes += 1
                logging.info("[REPRIME] %s history rebuilt; indicators recomputed.",
                             index)
            else:
                # Retry after the throttle window: the flag was cleared above,
                # so set it again or the gap is never filled.
                self._reprime_requested[index] = True
                logging.warning("[REPRIME] %s history unavailable; keeping the "
                                "existing series and retrying within 300s.",
                                index)

    def heartbeat(self) -> None:
        """Runs on the main thread once a second."""
        self._roll_day_if_needed()
        now = now_ist()

        # Wall-clock exit. systemd's RuntimeMaxSec used to measure from service
        # start, so an 08:38 token refresh killed the bot at 15:08 - before the
        # 15:25 square-off - and the restart forgot the open positions.
        #
        # Ordering: the 15:25 square-off block below runs first; this block is
        # the last attempt before the process exits. It must not `return` before
        # trying, or a position that could not be priced at 15:25 is never
        # retried and survives to the next session (booked a day late).
        if now.time() >= self.cfg.session_end:
            if any(p is not None for p in self.positions.values()):
                self._square_off("session end")
            if any(p is not None for p in self.positions.values()):
                logging.error("[EOD] Session end %s reached with an open position "
                              "that could not be priced. It stays in the state "
                              "file and will be booked on the next start; square "
                              "it off MANUALLY if that is not acceptable.",
                              self.cfg.session_end.strftime('%H:%M'))
            else:
                logging.info("[EOD] Session end %s reached; exiting cleanly.",
                             self.cfg.session_end.strftime('%H:%M'))
            # Close paper shadow hedges at session end (log-only, never touches ledger).
            try:
                self._close_shadow_hedges("session_end", now_ist())
            except Exception:
                logging.debug("Session-end shadow hedge close failed.")
            self._day_session_end = now_ist()
            self._write_daily_row(self.current_day)
            self.running = False
            return

        if self._pending_halt_flatten:
            open_now = [i for i, p in self.positions.items() if p is not None]
            if open_now and (self._halt_flatten_attempt is None
                             or (now - self._halt_flatten_attempt).total_seconds() >= 30):
                self._halt_flatten_attempt = now
                logging.warning("[RULE 1] Flattening %d open position(s) after the "
                                "daily loss halt: %s", len(open_now),
                                ", ".join(open_now))
                # Normally already stamped by the trip. This covers the restore
                # path, where the breach was found in the CSV before any
                # position had been adopted or priced.
                self._stamp_halt_legs()
                self._square_off(f"rule 1 halt: {self.halt_reason}",
                                 outcome="HALT_EXIT")
            if not any(p is not None for p in self.positions.values()):
                self._pending_halt_flatten = False
                self._write_daily_row(self.current_day)

        if now.time() >= self.cfg.square_off and \
                any(p is not None for p in self.positions.values()):
            # Retry at most once a minute: a position with no quote used to log
            # an error every second for the whole 15:25-15:40 window.
            if (self._last_square_off_attempt is None
                    or (now - self._last_square_off_attempt).total_seconds() >= 60):
                self._last_square_off_attempt = now
                self._square_off(
                    f"square-off {self.cfg.square_off.strftime('%H:%M')}")

        # Keep the on-disk snapshot fresh (last price included) so a restart
        # resumes with an accurate mark even before the first new tick.
        if any(p is not None for p in self.positions.values()):
            if (self._last_position_save is None
                    or (now - self._last_position_save).total_seconds() >= 60):
                self._save_positions()

        self._check_staleness()
        self._check_vix_staleness()
        self._option_feed_fallback()
        self._force_reconnect_if_spot_dead()
        self._process_reprime()
        for index in self.indices:
            self._reconcile_last_bar(index)

        # Refresh the global-index trend snapshot on its own cadence so the
        # Nifty movement probability stays current through the session.
        self._fetch_global_index_trends()
        # Constituent breadth/impact snapshot (log-only, fail-open).
        self._fetch_constituent_impact()
        # Keep futures volume cache warm off the ticker thread (fail-open).
        self._refresh_futures_volume(now)
        # Soft, log-only regime inputs (never gate entries).
        self._fetch_option_positioning()
        self._maybe_fetch_flows()

        # Periodic daily.csv refresh: makes the row trustworthy intraday and
        # survives a crash; the session-end write is then just the final update.
        refresh = self.cfg.daily_csv_refresh_seconds
        if refresh > 0 and (self._last_daily_write is None
                            or (now - self._last_daily_write).total_seconds()
                            >= refresh):
            self._last_daily_write = now
            self._write_daily_row(self.current_day)

    def start(self) -> None:
        if not KITECONNECT_AVAILABLE:
            raise SystemExit("kiteconnect is not installed. Run:\n  pip install kiteconnect")

        self.kws = KiteTicker(self._api_key, self.access_token)

        if self.stop_requested:
            logging.info("Stop was requested before start; not connecting.")
            return

        def on_ticks(ws, ticks):
            for tick in ticks:
                try:
                    self.on_tick(tick)
                except Exception:
                    logging.exception("Error while handling tick: %s",
                                      tick.get("instrument_token"))

        def on_connect(ws, response):
            # A reconnect (not the first connect) means ticks may have been
            # missed while the socket was down; ask the heartbeat to re-prime so
            # the candle series has no hole. The fetch runs on the main thread.
            if self._ws_ever_connected:
                for i in self.indices:
                    self._reprime_requested[i] = True
                self._day_reconnects += 1
                logging.info("WebSocket reconnected; requesting a history "
                             "re-prime to fill any gap.")
                # A fresh socket has a fresh feed lifetime: restart the
                # watchdog window from this connect.
                self._feed_since = now_ist()
                self.last_spot_tick = {i: None for i in self.indices}
            else:
                self._feed_since = now_ist()
            self._ws_ever_connected = True
            tokens = [self.spot_token[i] for i in self.indices if self.spot_token[i]]
            if self.cfg.vix_filter and self.vix_token:
                tokens.append(self.vix_token)
            # Restored positions must be re-subscribed too, otherwise a restart
            # would resume a trade it can never see a price for.
            tokens.extend(self.active_token_to_index.keys())
            logging.info("WebSocket connected; subscribing to %s.", tokens)
            ws.subscribe(tokens)
            ws.set_mode(ws.MODE_FULL, tokens)

        def on_close(ws, code, reason):
            logging.warning("WebSocket closed (%s): %s", code, reason)

        def on_error(ws, code, reason):
            logging.error("WebSocket error (%s): %s", code, reason)

        def on_reconnect(ws, attempts):
            logging.info("WebSocket reconnecting (attempt %s).", attempts)

        def on_noreconnect(ws):
            logging.critical("WebSocket gave up reconnecting. Shutting down; "
                             "any open position will be squared off.")
            self.running = False

        self.kws.on_ticks = on_ticks
        self.kws.on_connect = on_connect
        self.kws.on_close = on_close
        self.kws.on_error = on_error
        self.kws.on_reconnect = on_reconnect
        self.kws.on_noreconnect = on_noreconnect

        self.running = True
        modes = ", ".join(f"{i}={self.execution_mode[i]}" for i in self.indices)
        logging.info("Starting paper trader | %s | capital Rs.%.0f | risk Rs.%.0f per index",
                     modes, self.capital, self.cfg.max_risk_per_trade)
        self.kws.connect(threaded=True)

    def request_stop(self, reason: str = "signal") -> None:
        """Ask the main loop to exit; stop() squares off on the way out.

        Used by the SIGTERM/SIGINT handlers. systemd's default SIGTERM action
        kills Python without running `finally`, which is how the 27 Nov 2026
        restart orphaned two open positions.
        """
        if self.stop_requested:
            return
        self.stop_requested = True
        self.running = False
        logging.info("Stop requested (%s); squaring off open positions.", reason)

    def stop(self) -> None:
        if self.stopping:
            return
        self.stopping = True
        logging.info("Shutting down...")
        # Wait for any in-flight entry to finish BEFORE squaring off, so a
        # signal that was mid-flight at shutdown is either booked or dropped,
        # never opened after the square-off. Bounded by the REST timeouts
        # (quote_retries x sleep + margins), roughly 25-30s - inside the
        # 90s TimeoutStopSec, so systemd will not SIGKILL mid-square-off.
        pool = self._entry_pool
        if pool is not None:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                logging.exception("Entry pool shutdown failed.")
            self._entry_pool = None
        try:
            self._square_off("shutdown")
        except Exception:
            logging.exception("Square-off during shutdown failed.")
        # Close paper shadow hedges at shutdown (log-only, never touches ledger).
        try:
            self._close_shadow_hedges("shutdown", now_ist())
        except Exception:
            logging.debug("Shutdown shadow hedge close failed.")
        try:
            self._fg_force_close_all("EOD")
        except Exception:
            logging.debug("Shutdown failed-gap shadow close failed.")
        try:
            self._fgd_force_close_all("EOD")
        except Exception:
            logging.debug("Shutdown failed-gap-down shadow close failed.")
        self._day_session_end = now_ist()
        self._write_daily_row(self.current_day)
        try:
            for index in self.indices:
                self.candles[index].flush()
        except Exception:
            pass
        try:
            if self.kws is not None:
                self.kws.close()
        except Exception as exc:
            logging.debug("WebSocket close failed: %s", exc)
        # Let the ntfy worker flush what is already queued, but never wait
        # forever: without a running worker (e.g. an embedding test harness) or
        # with a network that is down, join() would block the shutdown forever.
        #
        # Wait on unfinished_tasks, not empty(): empty() turns True as soon as
        # the worker TAKES the last message, so the old loop returned while the
        # final push (often the shutdown square-off alert) was still in flight.
        if self._notify_thread is not None and self._notify_thread.is_alive():
            deadline = time_mod.monotonic() + self.cfg.notify_flush_seconds
            while (getattr(self._notify_queue, "unfinished_tasks", 0) > 0
                   and time_mod.monotonic() < deadline):
                time_mod.sleep(0.05)
        self.running = False
        logging.info("Session summary | realized P&L Rs.%.2f | balance Rs.%.2f",
                     self.realized_pnl, self.capital)


# =====================================================================
# 7. CREDENTIALS (.env)
# =====================================================================
def load_dotenv(path: str = ENV_FILE, override: bool = False) -> int:
    """Minimal .env loader (no external dependency).

    Real environment variables win unless override=True. Returns the number of
    keys loaded. Missing file is not an error.
    """
    if not os.path.exists(path):
        return 0
    loaded = 0
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.lower().startswith("export "):
                    line = line[7:].lstrip()
                key, sep, value = line.partition("=")
                if not sep:
                    continue
                key = key.strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                if not key:
                    continue
                if override or not os.environ.get(key):
                    os.environ[key] = value
                    loaded += 1
    except OSError:
        return 0
    return loaded


def save_env_value(key: str, value: str, path: str = ENV_FILE) -> None:
    """Insert or replace KEY=value in .env, preserving comments and order."""
    lines: list[str] = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8-sig") as fh:
            lines = fh.read().splitlines()

    pattern = re.compile(rf"^\s*(?:export\s+)?{re.escape(key)}\s*=")
    for i, line in enumerate(lines):
        if pattern.match(line):
            lines[i] = f"{key}={value}"
            break
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(f"{key}={value}")

    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def load_credentials(require_secret: bool = False,
                     require_access_token: bool = True) -> tuple[str, str, str]:
    """Resolve credentials from .env / environment, with access_token.txt fallback."""
    load_dotenv()

    api_key = os.environ.get("KITE_API_KEY", "").strip()
    api_secret = os.environ.get("KITE_API_SECRET", "").strip()
    access_token = os.environ.get("KITE_ACCESS_TOKEN", "").strip()

    # Legacy fallback only fills values that are still blank.
    if os.path.exists(TOKEN_FILE):
        try:
            with open(TOKEN_FILE, "r", encoding="utf-8") as fh:
                raw = fh.read().strip()
            if raw.startswith("{"):
                data = json.loads(raw)
                api_key = api_key or str(data.get("api_key") or "").strip()
                api_secret = api_secret or str(data.get("api_secret") or "").strip()
                access_token = access_token or str(data.get("access_token") or "").strip()
            elif raw:
                access_token = access_token or raw
        except (OSError, ValueError):
            pass

    placeholders = {"your_api_key_here", "your_api_secret_here", ""}
    if api_key in placeholders:
        api_key = ""
    if api_secret in placeholders:
        api_secret = ""

    missing = []
    if not api_key:
        missing.append("KITE_API_KEY")
    if require_secret and not api_secret:
        missing.append("KITE_API_SECRET")
    if require_access_token and not access_token:
        missing.append("KITE_ACCESS_TOKEN")

    if missing:
        raise SystemExit(
            "Missing credentials: " + ", ".join(missing) + "\n"
            f"Create {ENV_FILE} (copy .env.example) and fill in:\n"
            "  KITE_API_KEY=...\n"
            "  KITE_API_SECRET=...\n"
            "  KITE_ACCESS_TOKEN=...   (generate with: "
            "python live_kite_api_paper_trading.py --login)"
        )
    return api_key, api_secret, access_token


class KiteAuthError(RuntimeError):
    """Missing or expired Kite credentials: retrying cannot help until --login."""


class KiteConnectError(RuntimeError):
    """Transient Kite/network failure: a retry can succeed, so exit non-zero."""


_AUTH_MARKERS = ("tokenexception", "invalid access token", "invalid token",
                 "token has expired", "token expired", "authentication failed",
                 "invalid api_key", "invalid api key")


def _is_auth_failure(exc: BaseException) -> bool:
    """True only when the exception text points at credentials, not the network."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(marker in text for marker in _AUTH_MARKERS):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return False
    return "token" in text and "expired" in text


def connect_kite() -> tuple[KiteConnect, str, str]:
    if not KITECONNECT_AVAILABLE:
        raise SystemExit("kiteconnect is not installed. Run:\n"
                         "  pip install kiteconnect")
    api_key, _api_secret, access_token = load_credentials()
    # The SDK defaults to timeout=None, i.e. a hung request blocks its caller
    # forever. The signal path now fetches a bar on the ticker thread, so an
    # unbounded call there would stop stops from firing; bound every REST call.
    kite = KiteConnect(api_key=api_key)
    kite.timeout = HTTP_TIMEOUT_SECONDS
    kite.set_access_token(access_token)
    try:
        profile = kite.profile()
        logging.info("Connected as %s (%s).", profile.get("user_id"), profile.get("user_name"))
    except Exception as exc:
        # Not every profile() failure means a dead token: a DNS blip, timeout or
        # 5xx used to be reported as KiteAuthError, so main() exited 0 and
        # Restart=on-failure never retried a perfectly good session.
        msg = f"{type(exc).__name__}: {exc}"
        if _is_auth_failure(exc):
            raise KiteAuthError(f"Kite connection failed: {msg}\n"
                                "Run: python live_kite_api_paper_trading.py --login") from exc
        raise KiteConnectError(f"Kite profile check failed: {msg}") from exc
    return kite, access_token, api_key


def connect_or_log_failure() -> Optional[tuple[KiteConnect, str, str]]:
    """Connect, or log one clear line and return None.

    main() then exits 0 for a missing/expired token: that is a config state, not
    a crash, and systemd's Restart=on-failure must not retry it every 30s for
    hours (25 Nov: ~140 restarts, reason visible only in journald).

    A transient network failure is the opposite: retrying can succeed, so
    KiteConnectError is re-raised (main returns 1) and systemd restarts.
    """
    try:
        return connect_kite()
    except KiteConnectError:
        raise
    except KiteAuthError as exc:
        logging.error("[AUTH] %s", exc)
        logging.error("[AUTH] Access token is missing or expired. Refresh it with "
                      "`python live_kite_api_paper_trading.py --login` (or "
                      "./daily_start.sh), then start the service. Exiting 0 so "
                      "systemd does not restart-loop.")
    except SystemExit as exc:
        logging.error("[AUTH] %s", exc)
        logging.error("[AUTH] Fix the configuration, then start the service. "
                      "Exiting 0 so systemd does not restart-loop.")
    return None


def login_flow() -> int:
    """Interactive login: exchange request_token for an access_token saved to .env."""
    if not KITECONNECT_AVAILABLE:
        print("kiteconnect is not installed. Run:\n  pip install kiteconnect")
        return 1

    try:
        api_key, api_secret, _ = load_credentials(require_secret=True,
                                              require_access_token=False)
    except SystemExit as exc:
        print(exc)
        return 1

    kite = KiteConnect(api_key=api_key)

    print("=" * 74)
    print("Kite Connect login - MotherCandleAlgo")
    print("=" * 74)
    print("1) Open this URL, log in with your Zerodha account and authorise the app:\n")
    print(f"   {kite.login_url()}\n")
    print("2) You will be redirected to your redirect URL, for example:")
    print("   http://127.0.0.1/?request_token=AbCdEf123456&action=login&status=success")
    print("   Copy only the request_token value.\n")

    request_token = input("Paste request_token here: ").strip()
    if not request_token:
        print("No request token entered - nothing changed.")
        return 1

    try:
        data = kite.generate_session(request_token, api_secret=api_secret)
    except Exception as exc:
        print(f"Login failed: {exc}")
        print("Request tokens are single-use and expire quickly - rerun --login.")
        return 1

    token = data.get("access_token")
    if not token:
        print("Kite did not return an access_token.")
        return 1

    try:
        save_env_value("KITE_ACCESS_TOKEN", token)
    except OSError as exc:
        print(f"Could not write {ENV_FILE}: {exc}\nToken: {token}")
        return 1

    os.environ["KITE_ACCESS_TOKEN"] = token
    print(f"\nAccess token saved to {ENV_FILE}")
    print(f"User: {data.get('user_id', 'unknown')} | token valid until ~6:00 AM IST tomorrow.")
    print("Next: python live_kite_api_paper_trading.py --paper-only")
    return 0


# =====================================================================
# 8. OFFLINE SELF-TEST
# =====================================================================
def count_signals(df: pd.DataFrame, index_name: str,
                  backtest_ref: Optional[tuple[int, int]] = None,
                  min_body_mult: float = 0.0,
                  allow_mc_breakout: bool = False) -> dict:
    """Replay a 15m CSV through the live signal path and count signals.

    Returns a dict with candles, signals, days, late_signals, per_day, and
    whether it matches the optional (signals, days) backtest reference.
    No P&L is computed — signal counts only. `min_body_mult > 0` applies the
    same breakout-body filter as the live entry path. `allow_mc_breakout`
    measures the candidate rule that breaks against the PRIOR active level.
    """
    signals = 0
    late_signals = 0
    days: set = set()

    for i in range(1, len(df)):
        curr = df.iloc[i]
        prev = df.iloc[i - 1]
        ts = df.index[i].to_pydatetime()

        if ts.time() == dtime(9, 15):
            continue
        if not (dtime(9, 30) <= ts.time() < dtime(15, 15)):
            continue
        adx = curr.get("ADX_14")
        if adx is not None and pd.notna(adx) and adx > 35:
            continue

        if allow_mc_breakout:
            # Candidate rule: the level in force BEFORE this bar, so a bar that
            # is itself a mother candle can still break the previous range.
            level_high = prev.get("active_mc_high")
            level_low = prev.get("active_mc_low")
            if pd.isna(level_high) or pd.isna(level_low):
                continue
            close = float(curr["close"])
            prev_close = float(prev["close"])
            prev_prev_high = df.iloc[i - 2].get("active_mc_high") if i >= 2 else None
            prev_prev_low = df.iloc[i - 2].get("active_mc_low") if i >= 2 else None
            fresh_long = (prev_prev_high is not None and not pd.isna(prev_prev_high)
                          and prev_close <= float(prev_prev_high))
            fresh_short = (prev_prev_low is not None and not pd.isna(prev_prev_low)
                           and prev_close >= float(prev_prev_low))
            signal = None
            if fresh_long and close > float(level_high) and curr.get("trend") == "UP":
                signal, opt_type = "LONG", "CE"
            elif fresh_short and close < float(level_low) and curr.get("trend") == "DOWN":
                signal, opt_type = "SHORT", "PE"
        else:
            signal, opt_type = detect_signal(curr, prev)
        if signal and min_body_mult > 0:
            if not (breakout_body_ratio(curr) >= min_body_mult):
                signal = None
        if signal:
            signals += 1
            days.add(ts.date())
            # Live entry requires >= 15 min before square-off, so the 15:00
            # candle (closing 15:15) is not tradable.
            if (ts + timedelta(minutes=15)).time() >= dtime(15, 15):
                late_signals += 1

    match = True
    if backtest_ref is not None:
        match = (signals == backtest_ref[0] and len(days) == backtest_ref[1])

    return {
        "index": index_name,
        "candles": len(df),
        "signals": signals,
        "days": len(days),
        "late_signals": late_signals,
        "per_day": signals / len(days) if days else 0.0,
        "match": match,
    }


def run_self_test(spot_csv: str = SPOT_CSV) -> int:
    """Replay the local 15m CSVs through the live signal path (no API needed)."""

    def load_and_index(path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        df.columns = [c.lower().strip() for c in df.columns]
        time_col = next(c for c in df.columns if "date" in c or "time" in c)
        df["datetime"] = pd.to_datetime(df[time_col])
        df = df.set_index("datetime").sort_index()
        df = df.loc["2024-09-30":"2026-03-12"][["open", "high", "low", "close"]]
        return compute_indicators(df)

    results = []

    # ---- Nifty (validated against Experiment 3 backtest) ----
    if not os.path.exists(spot_csv):
        print(f"Self-test failed: {spot_csv} not found.")
        return 1
    nifty_df = load_and_index(spot_csv)
    results.append(count_signals(nifty_df, "NIFTY", backtest_ref=(567, 273)))

    # ---- Bank Nifty (signal count only; no P&L history available) ----
    bank_csv = os.path.join(os.path.dirname(spot_csv), "NIFTY BANK_15minute.csv")
    if os.path.exists(bank_csv):
        bank_df = load_and_index(bank_csv)
        results.append(count_signals(bank_df, "BANKNIFTY"))
    else:
        print(f"Self-test note: {bank_csv} not found; skipping Bank Nifty.")

    print("Self-test complete.")
    all_match = True
    for r in results:
        print(f"  {r['index']}:")
        print(f"    Candles replayed : {r['candles']}")
        print(f"    Signals detected : {r['signals']} across {r['days']} trading days")
        print(f"    Signals per day  : {r['per_day']:.2f}")
        print(f"    Late-session     : {r['late_signals']} (candle closes at 15:15)")
        if r['index'] == "NIFTY":
            print("    Backtest ref     : 567 signals / 273 days "
                  f"({'MATCH' if r['match'] else 'DIFFERS - check filters'})")
            all_match = all_match and r['match']
        else:
            print("    Backtest ref     : n/a (no P&L history for Bank Nifty)")
    body_mult = StrategyConfig().min_breakout_body_mult
    if body_mult:
        kept = count_signals(nifty_df, "NIFTY", min_body_mult=body_mult)
        print(f"  Body filter      : {kept['signals']} NIFTY signals kept "
              f"(body >= {body_mult:.1f}x avg8; raw reference above is unfiltered)")
    # Candidate rule, measured only: a bar that is itself a mother candle
    # overwrites the active level with its own high, so it can never close above
    # it. This counts what breaking the PRIOR level would add. Not applied.
    try:
        extra = count_signals(nifty_df, "NIFTY", allow_mc_breakout=True)
        print(f"  MC-breakout rule : {extra['signals']} NIFTY signals if a bar may "
              f"break the PRIOR active level (+{extra['signals'] - 567} vs the "
              f"default 567; measurement only, not applied)")
    except Exception as exc:                 # pragma: no cover - diagnostic only
        print(f"  MC-breakout rule : could not measure ({exc})")
    print(f"  Result: {'MATCH' if all_match else 'DIFFERS - check filters'}")
    return 0 if all_match else 2


# =====================================================================
# 9. MAIN
# =====================================================================
def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name) or default)
    except (TypeError, ValueError):
        return default
    # "nan"/"inf" parse as floats but poison every later comparison.
    return value if np.isfinite(value) else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name) or default))
    except (TypeError, ValueError):
        return default


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "y")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Kite paper trader - Experiment 3")
    parser.add_argument("--login", action="store_true",
                        help="exchange a request_token for today's access token and save it to .env")
    parser.add_argument("--capital", type=float, default=None,
                        help="starting capital in Rs. (default: KITE_CAPITAL or 500000)")
    parser.add_argument("--risk", type=float, default=None,
                        help="rupee risk per trade per index (default: KITE_RISK_PER_TRADE or 8750)")
    parser.add_argument("--banknifty-risk", type=float, default=None,
                        help="rupee risk per trade for BANKNIFTY only (default: "
                             "KITE_RISK_BANKNIFTY or 9100; set equal to --risk to disable)")
    parser.add_argument("--enable-sensex", action="store_true",
                        help="also trade BSE SENSEX (BFO). OFF by default: no local "
                             "backtest data yet, so this is plumbing only until measured")
    parser.add_argument("--sensex-risk", type=float, default=None,
                        help="rupee risk per trade for SENSEX only (default: "
                             "KITE_RISK_SENSEX or 9100)")
    parser.add_argument("--paper-only", action="store_true",
                        help="paper mode (default): simulated fills logged to the CSV; "
                             "the bot never places a real order, with or without "
                             "this flag (it is kept for readability/aliases)")
    parser.add_argument("--self-test", action="store_true",
                        help="validate signal logic against the local 15m CSV, then exit")
    parser.add_argument("--no-margin-check", action="store_true",
                        help="skip the available-cash check before entries")
    parser.add_argument("--broker-margin", action="store_true",
                        help="check the real Kite cash balance instead of the simulated "
                             "capital (default: simulated capital)")
    parser.add_argument("--vix-min", type=float, default=None,
                        help="rule 9: block entries while India VIX is below this "
                             "(default: KITE_VIX_MIN or 10.0)")
    parser.add_argument("--no-vix-filter", action="store_true",
                        help="disable the India VIX filter entirely")
    parser.add_argument("--require-vix", action="store_true",
                        help="fail CLOSED: block entries if India VIX data is unavailable")
    parser.add_argument("--global-index-trend", action="store_true",
                        help="log global-index trends (S&P 500, Dow, Nikkei, ... "
                             "via yfinance) and a Nifty movement probability "
                             "(default: KITE_GLOBAL_INDEX_TREND)")
    parser.add_argument("--constituent-impact", action="store_true",
                        help="log NIFTY 50/BANKNIFTY constituent breadth and "
                             "top free-float-weighted impact contributors "
                             "(log-only, fail-open; default: KITE_CONSTITUENT_IMPACT)")
    parser.add_argument("--soft-observability", action="store_true",
                        help="enable log-only soft observability: arbitrage/basis, "
                             "basket+hedge, whiplash/insurance monitors plus paper "
                             "shadow hedge cost/benefit/P&L tracking "
                             "(log-only, fail-open; default: KITE_SOFT_OBSERVABILITY)")
    parser.add_argument("--failed-gap-shadow", action="store_true",
                        help="expD shadow arm: paper-only failed-gap-up -> "
                        "mother-bar breakdown short. Log-only, separate virtual "
                        "ledger, never touches expD entries/exits/risk "
                        "(default: KITE_FAILED_GAP_SHADOW or off)")
    parser.add_argument("--failed-gap-down-shadow", action="store_true",
                        help="expD shadow arm: paper-only failed-gap-down -> "
                        "mother-bar breakout long. Log-only, separate virtual "
                        "ledger, never touches expD entries/exits/risk "
                        "(default: KITE_FAILED_GAP_DOWN_SHADOW or off)")
    parser.add_argument("--fg-gap-min-pct", type=float, default=None,
                        help="failed-gap shadow (both directions): minimum "
                        "absolute gap percent (default: "
                        "KITE_FG_GAP_MIN_PCT or 0.10)")
    parser.add_argument("--fg-last-signal", type=str, default=None,
                        help="failed-gap shadow (both directions): no new signals "
                        "at/after this HH:MM IST (default: "
                        "KITE_FG_LAST_SIGNAL or 13:00)")
    parser.add_argument("--max-daily-loss-pct", type=float, default=None,
                        help="rule 1: stop new entries after this %% of day-start capital "
                             "is lost (default: KITE_DAILY_LOSS_PCT or 3.5)")
    parser.add_argument("--no-daily-loss-limit", action="store_true",
                        help="disable the daily loss kill switch")
    parser.add_argument("--no-flatten-on-halt", action="store_true",
                        help="when the daily loss limit is hit, only block new "
                             "entries; do not flatten open positions "
                             "(default: flatten)")
    parser.add_argument("--trail-giveback", type=float, default=None,
                        help="after scaling, trail the stop at this fraction of "
                             "the peak gain, e.g. 0.30 gives back at most 30%% "
                             "(default: KITE_TRAIL_GIVEBACK or 0.30; 0 keeps the "
                             "fixed scale lock)")
    parser.add_argument("--no-arm-trail-without-add", action="store_true",
                        help="old behaviour: a trade whose add floors to 0 lots "
                             "(1-lot) or is margin-blocked keeps the fixed entry "
                             "stop (default: arm the lock + ratchet at the "
                             "trigger anyway)")
    parser.add_argument("--slippage", type=float, default=None,
                        help="premium points lost per side on entry and exit "
                             "(default: KITE_SLIPPAGE or 0.10)")
    parser.add_argument("--sl-pct", type=float, default=None,
                        help="stop as a fraction of the entry premium "
                             "(default: KITE_SL_PCT or 0.20 = -20%%; the "
                             "experiment C arm runs 0.10 = -10%%, which "
                             "doubles the lot count for the same rupee risk)")
    parser.add_argument("--target-pct", type=float, default=None,
                        help="target as a fraction of the entry premium "
                             "(default: KITE_TARGET_PCT or 0.40 = +40%%)")
    parser.add_argument("--min-premium-atr", type=float, default=None,
                        help="skip entries whose ATM premium is below this multiple of "
                             "the index ATR(14) (default: KITE_MIN_PREMIUM_ATR or 2.5; "
                             "0 disables the gate)")
    parser.add_argument("--min-dte", type=int, default=None,
                        help="buy the nearest expiry with at least this many days left "
                             "(default: KITE_MIN_DTE or 3; 0 = nearest expiry)")
    parser.add_argument("--body-min", type=float, default=None,
                        help="skip breakouts whose body is below this multiple of the "
                             "8-bar average body (default: KITE_BODY_MIN or 0.6; "
                             "0 disables the filter)")
    parser.add_argument("--body-min-adaptive", action="store_true",
                        help="experimental: adjust --body-min per signal from soft "
                             "regime inputs (whiplash level, realized/implied, "
                             "breadth gap); effective threshold is logged to "
                             "signals.csv (default: KITE_BODY_MIN_ADAPTIVE or off)")
    parser.add_argument("--volume-confirm-mult", type=float, default=None,
                        help="require the breakout candle's volume to be at least this "
                             "multiple of the prior N-bar average volume (default: "
                             "KITE_VOLUME_CONFIRM_MULT or 0 = off; uses index futures "
                             "volume since spot index volume is 0)")
    parser.add_argument("--volume-lookback", type=int, default=None,
                        help="bars used for the average-volume reference (default: "
                             "KITE_VOLUME_LOOKBACK or 20)")
    parser.add_argument("--mc-reentry-exit", action="store_true",
                        help="exit a trade when spot re-enters the mother candle for "
                             "mc-confirm-samples consecutive samples (failed breakout "
                             "invalidation; default: KITE_MC_REENTRY_EXIT or off)")
    parser.add_argument("--mc-confirm-samples", type=int, default=None,
                        help="consecutive samples for mother-candle re-entry exit "
                             "(default: KITE_MC_CONFIRM_SAMPLES or 2)")
    parser.add_argument("--stagnation-stop", action="store_true",
                        help="exit an unscaled trade that has not reached +1R within "
                             "stagnation-minutes (default: KITE_STAGNATION_STOP or off)")
    parser.add_argument("--stagnation-minutes", type=int, default=None,
                        help="minutes before the stagnation time stop fires "
                             "(default: KITE_STAGNATION_MINUTES or 45)")
    parser.add_argument("--stagnation-mult-r", type=float, default=None,
                        help="stagnation threshold as multiple of 1R; exit if below "
                             "entry*(1+mult*R) (default: KITE_STAGNATION_MULT_R or 1.0)")
    parser.add_argument("--adx-heavy", type=float, default=None,
                        help="rule 7: switch an index to PAPER at ADX(14) above this "
                             "(default: KITE_ADX_HEAVY or 35; the experiment D arm "
                             "runs 45 so the 35-45 band still trades)")
    parser.add_argument("--adx-calm", type=float, default=None,
                        help="rule 7: switch back to LIVE below this (default: "
                             "KITE_ADX_CALM or 25; must stay below --adx-heavy)")
    parser.add_argument("--no-late-entry-block", action="store_true",
                        help="allow entries whose candle closes at/after 14:00 "
                             "(default: blocked - the last hour measured -5.26R "
                             "under expB exits / -22.63R under expC exits on the "
                             "chain; KITE_LATE_ENTRY_BLOCK=0 disables too)")
    parser.add_argument("--shadow-tracking", action="store_true",
                        help="log-only shadow early-exit tracking on open "
                             "positions: every tick is replayed through "
                             "Mother-Candle re-entry (tick and 1-minute "
                             "close), a -6% stop and a 30-minute underwater "
                             "time-stop, with sh_* columns appended to the "
                             "trade ledger. Live exits are never modified "
                             "(default: KITE_SHADOW_TRACKING or off; expD "
                             "runs it on)")
    parser.add_argument("--shadow-atr-k", type=float, default=None,
                        help="shadow ATR-normalized scale trigger: k x ATR "
                             "spot move (approx delta 0.5), e.g. 1.0 fires at "
                             "entry + 0.5 x ATR premium points (default: "
                             "KITE_SHADOW_ATR_K or 1.0)")
    parser.add_argument("--shadow-premium-atr-cap", type=float, default=None,
                        help="shadow premium_atr upper ceiling: trades above "
                             "this are flagged but NOT blocked (default: "
                             "KITE_SHADOW_PREMIUM_ATR_CAP or 7.0)")
    parser.add_argument("--shadow-body-ratio-hi", type=float, default=None,
                        help="shadow raised body filter threshold: trades "
                             "below this are flagged but NOT blocked "
                             "(default: KITE_SHADOW_BODY_RATIO_HI or 0.70)")
    parser.add_argument("--shadow-break-atr-hi", type=float, default=None,
                        help="shadow raised break_atr threshold: trades below "
                             "this are flagged but NOT blocked (default: "
                             "KITE_SHADOW_BREAK_ATR_HI or 0.50)")
    parser.add_argument("--shadow-daily-cap", type=int, default=None,
                        help="shadow max entries per arm per day: trades "
                             "above this are flagged but NOT blocked "
                             "(default: KITE_SHADOW_DAILY_CAP or 3)")
    parser.add_argument("--scale-lock-pct", type=float, default=None,
                        help="fraction of the scale gain locked in when the stop moves "
                             "after scaling (default: KITE_SCALE_LOCK_PCT or 0.5; "
                             "0 = combined breakeven)")
    parser.add_argument("--event-day", action="store_true",
                        help="mark the session as an event day (budget, RBI policy, "
                             "...) in the trade and daily logs (default: KITE_EVENT_DAY)")
    parser.add_argument("--event-label", default=None,
                        help="free-text label for --event-day (default: KITE_EVENT_LABEL)")
    parser.add_argument("--path-sample", type=float, default=None,
                        help="premium-path sample interval in seconds while a position "
                             "is open (default: KITE_PATH_SAMPLE or 30; 0 disables)")
    parser.add_argument("--log-csv", default=LOG_CSV)
    parser.add_argument("--log-file", default=LOG_FILE)
    parser.add_argument("--tag", default=None,
                        help="label shown in the ntfy notification title (default: "
                             "derived from --log-csv, e.g. expA)")
    parser.add_argument("--debug", action="store_true",
                        help="log a detailed rule-by-rule trace for every closed candle "
                             "(why a trade was taken or skipped)")
    parser.add_argument("--no-trade-report", action="store_true",
                        help="disable the per-trade report file "
                             "(<log-csv>_trades.txt)")
    parser.add_argument("--no-reconcile-before-signal", action="store_true",
                        help="evaluate each signal on the tick-built live bar "
                             "instead of the exchange's published bar "
                             "(default: reconcile first, fail-open)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    tag = clean_tag(args.tag) if args.tag is not None else derive_tag(args.log_csv)

    setup_logging(args.log_file, args.verbose or args.debug)
    loaded = load_dotenv()
    logging.debug("Loaded %d value(s) from %s", loaded, ENV_FILE)

    if args.self_test:
        code = run_self_test()
        logging.shutdown()
        return code

    if args.login:
        code = login_flow()
        logging.shutdown()
        return code

    capital = args.capital if args.capital is not None else _env_float("KITE_CAPITAL", 500000.0)
    risk = args.risk if args.risk is not None else _env_float("KITE_RISK_PER_TRADE", 8750.0)
    risk_bn = (args.banknifty_risk if args.banknifty_risk is not None
               else _env_float("KITE_RISK_BANKNIFTY", 9100.0))
    risk_sx = (args.sensex_risk if args.sensex_risk is not None
               else _env_float("KITE_RISK_SENSEX", 9100.0))
    enable_sensex = bool(args.enable_sensex or _env_flag("KITE_ENABLE_SENSEX"))

    vix_min = args.vix_min if args.vix_min is not None else _env_float("KITE_VIX_MIN", 10.0)
    global_index_trend = bool(args.global_index_trend
                              or _env_flag("KITE_GLOBAL_INDEX_TREND"))
    global_index_interval = _env_int("KITE_GLOBAL_INDEX_INTERVAL",
                                     GLOBAL_INDEX_LOG_INTERVAL_SECONDS)
    constituent_impact = bool(args.constituent_impact
                              or _env_flag("KITE_CONSTITUENT_IMPACT"))
    constituent_impact_interval = _env_int(
        "KITE_CONSTITUENT_IMPACT_INTERVAL",
        CONSTITUENT_IMPACT_LOG_INTERVAL_SECONDS)
    soft_observability = bool(args.soft_observability
                              or _env_flag("KITE_SOFT_OBSERVABILITY"))
    failed_gap_shadow = bool(args.failed_gap_shadow
                             or _env_flag("KITE_FAILED_GAP_SHADOW"))
    failed_gap_down_shadow = bool(args.failed_gap_down_shadow
                                  or _env_flag("KITE_FAILED_GAP_DOWN_SHADOW"))
    fg_gap_min_pct = (args.fg_gap_min_pct if args.fg_gap_min_pct is not None
                      else _env_float("KITE_FG_GAP_MIN_PCT", 0.10))
    fg_last_signal_time = None
    if args.fg_last_signal is not None:
        _fh, _fm = args.fg_last_signal.split(":")
        fg_last_signal_time = dtime(int(_fh), int(_fm))
    else:
        _fgs = os.environ.get("KITE_FG_LAST_SIGNAL", "13:00")
        _fh, _fm = _fgs.split(":")
        fg_last_signal_time = dtime(int(_fh), int(_fm))
    daily_pct = (args.max_daily_loss_pct if args.max_daily_loss_pct is not None
                 else _env_float("KITE_DAILY_LOSS_PCT", 3.5))
    trail_giveback = (args.trail_giveback if args.trail_giveback is not None
                      else _env_float("KITE_TRAIL_GIVEBACK", 0.30))
    arm_trail_without_add = (not args.no_arm_trail_without_add
                             and _env_flag("KITE_ARM_TRAIL_WITHOUT_ADD", True))
    flatten_on_halt = (not args.no_flatten_on_halt
                       and _env_flag("KITE_FLATTEN_ON_HALT", True))
    slippage = (args.slippage if args.slippage is not None
                else _env_float("KITE_SLIPPAGE", 0.10))
    sl_pct = (args.sl_pct if args.sl_pct is not None
              else _env_float("KITE_SL_PCT", 0.20))
    target_pct = (args.target_pct if args.target_pct is not None
                  else _env_float("KITE_TARGET_PCT", 0.40))
    min_premium_atr = (args.min_premium_atr if args.min_premium_atr is not None
                       else _env_float("KITE_MIN_PREMIUM_ATR", 2.5))
    scale_lock = (args.scale_lock_pct if args.scale_lock_pct is not None
                  else _env_float("KITE_SCALE_LOCK_PCT", 0.5))
    min_dte = (args.min_dte if args.min_dte is not None
               else _env_int("KITE_MIN_DTE", 3))
    body_min = (args.body_min if args.body_min is not None
                else _env_float("KITE_BODY_MIN", 0.6))
    body_min_adaptive = bool(args.body_min_adaptive
                             or _env_flag("KITE_BODY_MIN_ADAPTIVE"))
    volume_confirm_mult = (args.volume_confirm_mult if args.volume_confirm_mult is not None
                           else _env_float("KITE_VOLUME_CONFIRM_MULT", 0.0))
    volume_lookback = (args.volume_lookback if args.volume_lookback is not None
                       else _env_int("KITE_VOLUME_LOOKBACK", 20))
    mc_reentry_exit = bool(args.mc_reentry_exit
                           or _env_flag("KITE_MC_REENTRY_EXIT"))
    mc_confirm_samples = (args.mc_confirm_samples if args.mc_confirm_samples is not None
                          else _env_int("KITE_MC_CONFIRM_SAMPLES", 2))
    stagnation_stop = bool(args.stagnation_stop
                           or _env_flag("KITE_STAGNATION_STOP"))
    stagnation_minutes = (args.stagnation_minutes if args.stagnation_minutes is not None
                          else _env_int("KITE_STAGNATION_MINUTES", 45))
    stagnation_mult_r = (args.stagnation_mult_r if args.stagnation_mult_r is not None
                         else _env_float("KITE_STAGNATION_MULT_R", 1.0))
    adx_heavy = (args.adx_heavy if args.adx_heavy is not None
                 else _env_float("KITE_ADX_HEAVY", 35.0))
    adx_calm = (args.adx_calm if args.adx_calm is not None
                else _env_float("KITE_ADX_CALM", 25.0))
    late_entry_block = (not args.no_late_entry_block
                        and _env_flag("KITE_LATE_ENTRY_BLOCK", True))
    shadow_tracking = bool(args.shadow_tracking
                           or _env_flag("KITE_SHADOW_TRACKING"))
    shadow_atr_k = (args.shadow_atr_k if args.shadow_atr_k is not None
                    else _env_float("KITE_SHADOW_ATR_K", 1.0))
    shadow_premium_atr_cap = (args.shadow_premium_atr_cap
                              if args.shadow_premium_atr_cap is not None
                              else _env_float("KITE_SHADOW_PREMIUM_ATR_CAP", 7.0))
    shadow_body_ratio_hi = (args.shadow_body_ratio_hi
                            if args.shadow_body_ratio_hi is not None
                            else _env_float("KITE_SHADOW_BODY_RATIO_HI", 0.70))
    shadow_break_atr_hi = (args.shadow_break_atr_hi
                           if args.shadow_break_atr_hi is not None
                           else _env_float("KITE_SHADOW_BREAK_ATR_HI", 0.50))
    shadow_daily_cap = (args.shadow_daily_cap if args.shadow_daily_cap is not None
                        else _env_int("KITE_SHADOW_DAILY_CAP", 3))
    path_sample = (args.path_sample if args.path_sample is not None
                   else _env_float("KITE_PATH_SAMPLE", 30.0))
    event_day = bool(args.event_day or _env_flag("KITE_EVENT_DAY"))
    event_label = (args.event_label if args.event_label is not None
                   else os.environ.get("KITE_EVENT_LABEL", ""))

    # Every range check below is a <= / < comparison, and NaN makes all of
    # them False - so a NaN from the CLI (--vix-min nan) would sail through
    # and silently disable the gate it was meant to tune. Reject non-finite
    # values up front; _env_float already falls back for env-sourced ones.
    for _name, _val in (("capital", capital), ("risk", risk),
                        ("banknifty-risk", risk_bn), ("sensex-risk", risk_sx),
                        ("vix-min", vix_min), ("max-daily-loss-pct", daily_pct),
                        ("trail-giveback", trail_giveback),
                        ("slippage", slippage), ("sl-pct", sl_pct),
                        ("target-pct", target_pct),
                        ("min-premium-atr", min_premium_atr),
                        ("body-min", body_min), ("adx-heavy", adx_heavy),
                        ("adx-calm", adx_calm), ("scale-lock-pct", scale_lock),
                        ("path-sample", path_sample),
                        ("shadow-atr-k", shadow_atr_k),
                        ("shadow-premium-atr-cap", shadow_premium_atr_cap),
                        ("shadow-body-ratio-hi", shadow_body_ratio_hi),
                        ("shadow-break-atr-hi", shadow_break_atr_hi)):
        if not np.isfinite(_val):
            parser.error(f"--{_name} must be a finite number")
    if capital <= 0:
        parser.error("--capital must be greater than zero")
    if risk <= 0:
        parser.error("--risk must be greater than zero")
    if risk_bn <= 0:
        parser.error("--banknifty-risk must be greater than zero")
    if enable_sensex and risk_sx <= 0:
        parser.error("--sensex-risk must be greater than zero when SENSEX is enabled")
    if vix_min < 0:
        parser.error("--vix-min cannot be negative")
    if not 0 < daily_pct < 100:
        parser.error("--max-daily-loss-pct must be between 0 and 100")
    if not 0 <= trail_giveback < 1:
        parser.error("--trail-giveback must be between 0 (off) and 1")
    if slippage < 0:
        parser.error("--slippage cannot be negative")
    if not 0 < sl_pct < 1:
        parser.error("--sl-pct must be between 0 and 1")
    if target_pct <= 0:
        parser.error("--target-pct must be greater than zero")
    if min_premium_atr < 0:
        parser.error("--min-premium-atr cannot be negative")
    if min_dte < 0:
        parser.error("--min-dte cannot be negative")
    if body_min < 0:
        parser.error("--body-min cannot be negative")
    if volume_confirm_mult < 0:
        parser.error("--volume-confirm-mult cannot be negative")
    if volume_lookback < 2:
        parser.error("--volume-lookback must be at least 2")
    if mc_confirm_samples < 1:
        parser.error("--mc-confirm-samples must be at least 1")
    if stagnation_minutes < 1:
        parser.error("--stagnation-minutes must be at least 1")
    if stagnation_mult_r < 0:
        parser.error("--stagnation-mult-r cannot be negative")
    if adx_heavy <= 0:
        parser.error("--adx-heavy must be greater than zero")
    if not 0 <= adx_calm < adx_heavy:
        parser.error("--adx-calm must be at least 0 and below --adx-heavy")
    if not 0 <= scale_lock < 1:
        parser.error("--scale-lock-pct must be between 0 (breakeven) and 1")
    if path_sample < 0:
        parser.error("--path-sample cannot be negative")
    if shadow_atr_k <= 0:
        parser.error("--shadow-atr-k must be greater than zero")
    if shadow_premium_atr_cap < 0:
        parser.error("--shadow-premium-atr-cap cannot be negative")
    if shadow_body_ratio_hi < 0:
        parser.error("--shadow-body-ratio-hi cannot be negative")
    if shadow_break_atr_hi < 0:
        parser.error("--shadow-break-atr-hi cannot be negative")
    if shadow_daily_cap < 0:
        parser.error("--shadow-daily-cap cannot be negative")
    if fg_gap_min_pct < 0:
        parser.error("--fg-gap-min-pct cannot be negative")

    cfg = StrategyConfig(initial_capital=capital,
                         max_risk_per_trade=risk,
                         max_risk_per_trade_banknifty=risk_bn,
                         enable_sensex=enable_sensex,
                         max_risk_per_trade_sensex=risk_sx,
                         slippage_points=slippage,
                         sl_pct=sl_pct,
                         target_pct=target_pct,
                         min_premium_atr_mult=min_premium_atr,
                         min_days_to_expiry=min_dte,
                         min_breakout_body_mult=body_min,
                         body_min_adaptive=body_min_adaptive,
                         volume_confirm_mult=volume_confirm_mult,
                         volume_lookback=volume_lookback,
                         mc_reentry_exit=mc_reentry_exit,
                         mc_confirm_samples=mc_confirm_samples,
                         stagnation_stop=stagnation_stop,
                         stagnation_minutes=stagnation_minutes,
                         stagnation_mult_r=stagnation_mult_r,
                         adx_heavy=adx_heavy,
                         adx_calm=adx_calm,
                         late_entry_block_from=(dtime(14, 0)
                                                if late_entry_block else None),
                         shadow_tracking=shadow_tracking,
                         shadow_atr_trigger_k=shadow_atr_k,
                         shadow_premium_atr_cap=shadow_premium_atr_cap,
                         shadow_body_ratio_hi=shadow_body_ratio_hi,
                         shadow_break_atr_hi=shadow_break_atr_hi,
                         shadow_daily_cap=shadow_daily_cap,
                         scale_lock_pct=scale_lock,
                         path_sample_seconds=path_sample,
                         event_day=event_day,
                         event_label=event_label,
                         margin_check=not args.no_margin_check,
                         margin_from_broker=(args.broker_margin
                                             or _env_flag("KITE_BROKER_MARGIN")),
                         vix_filter=not args.no_vix_filter,
                         vix_min=vix_min,
                         vix_required=args.require_vix,
                         global_index_trend=global_index_trend,
                         global_index_log_interval_seconds=global_index_interval,
                         constituent_impact=constituent_impact,
                         constituent_impact_interval_seconds=constituent_impact_interval,
                         soft_observability=soft_observability,
                         failed_gap_shadow=failed_gap_shadow,
                         failed_gap_down_shadow=failed_gap_down_shadow,
                         fg_gap_min_pct=fg_gap_min_pct,
                         fg_last_signal_time=fg_last_signal_time,
                         daily_loss_limit=not args.no_daily_loss_limit,
                         max_daily_loss_pct=daily_pct / 100.0,
                         flatten_on_halt=flatten_on_halt,
                         trail_giveback_pct=trail_giveback,
                         arm_trail_without_add=arm_trail_without_add,
                         debug_signals=args.debug or _env_flag("KITE_DEBUG_SIGNALS"),
                         reconcile_before_signal=(
                             not args.no_reconcile_before_signal
                             and _env_flag("KITE_RECONCILE_BEFORE_SIGNAL", True)),
                         trade_report=(not args.no_trade_report
                                       and _env_flag("KITE_TRADE_REPORT", True)))

    # A session_end at or before the square-off would exit without ever
    # flattening the book.
    if cfg.session_end <= cfg.square_off:
        parser.error("session_end must be later than square_off")

    logging.info("Handbook gates: VIX %s (min %.2f, %s) | daily loss %s (%.1f%% = Rs.%.2f) | "
                 "slippage %s | rule trace %s",
                 "ON" if cfg.vix_filter else "OFF", cfg.vix_min,
                 "required" if cfg.vix_required else "fail-open",
                 "ON" if cfg.daily_loss_limit else "OFF",
                 daily_pct, capital * cfg.max_daily_loss_pct,
                 f"{cfg.slippage_points:.2f} pts/side" if cfg.slippage_points else "off",
                 "ON" if cfg.debug_signals else "off")
    logging.info("Bar source: %s | drift log %s",
                 (f"exchange OHLC applied before the signal (wait <= "
                  f"{cfg.reconcile_wait_seconds:.1f}s, fail-open)"
                  if cfg.reconcile_before_signal else
                  "tick-built live bars (reconcile_before_signal OFF)"),
                 "ON" if cfg.reconcile_drift_log else "off")

    gate_txt = (f">= {cfg.min_premium_atr_mult:.1f} x ATR(14)"
                if cfg.min_premium_atr_mult else "off")
    lock_txt = (f"{cfg.scale_lock_pct * 100:.0f}% of the scale gain"
                if cfg.scale_lock_pct else "combined breakeven")
    dte_txt = (f"nearest expiry with >= {cfg.min_days_to_expiry} days left"
               if cfg.min_days_to_expiry else "nearest expiry")
    body_txt = (f"body >= {cfg.min_breakout_body_mult:.2f}x avg8"
                if cfg.min_breakout_body_mult else "body off")
    if cfg.min_breakout_body_mult and getattr(cfg, "body_min_adaptive", False):
        body_txt += (f" [adaptive {cfg.body_min_min:.2f}-{cfg.body_min_max:.2f}x, "
                     f"step {cfg.body_min_adj_step:.2f}]")
    adx_txt = (f"ADX > {cfg.adx_heavy:.0f} -> PAPER, LIVE below "
               f"{cfg.adx_calm:.0f}")
    late_txt = (f"no entries closing >= {cfg.late_entry_block_from:%H:%M}"
                if cfg.late_entry_block_from is not None else "late entries allowed")
    shadow_txt = ("shadow tracking ON (log-only, no exit changes)"
                  if cfg.shadow_tracking else "shadow tracking off")
    if cfg.shadow_tracking:
        shadow_txt += (f" | ATR trigger k={cfg.shadow_atr_trigger_k}, "
                       f"premium_atr cap {cfg.shadow_premium_atr_cap}x, "
                       f"body {cfg.shadow_body_ratio_hi:.2f}x, "
                       f"break {cfg.shadow_break_atr_hi:.2f}x, "
                       f"daily cap {cfg.shadow_daily_cap}")
    risk_txt = f"Rs.{cfg.max_risk_per_trade:.0f}/trade"
    risk_extras = []
    if abs(risk_bn - risk) > 1e-9:
        risk_extras.append(f"Rs.{risk_bn:.0f} BANKNIFTY")
    if enable_sensex:
        risk_extras.append(f"Rs.{risk_sx:.0f} SENSEX")
    if risk_extras:
        risk_txt += " (" + ", ".join(risk_extras) + ")"

    active_indices = list(TRADE_INDICES)
    if enable_sensex:
        active_indices.append("SENSEX")
    logging.info("Indices: %s", ", ".join(active_indices))
    logging.info("Entry rules: risk %s (%.2f%% of capital) | premium gate %s | "
                 "%s | %s | %s | %s | scale lock %s | expiry %s | stop -%.0f%% / target +%.0f%%",
                 risk_txt,
                 cfg.max_risk_per_trade / cfg.initial_capital * 100,
                 gate_txt, body_txt, adx_txt, late_txt, shadow_txt, lock_txt, dte_txt,
                 cfg.sl_pct * 100, cfg.target_pct * 100)
    vol_txt = (f"volume >= {cfg.volume_confirm_mult:.2f}x avg{cfg.volume_lookback}"
               if cfg.volume_confirm_mult else "volume filter off")
    mc_txt = (f"MC re-entry exit ({cfg.mc_confirm_samples} samples)"
              if cfg.mc_reentry_exit else "MC re-entry exit off")
    stag_txt = (f"stagnation stop {cfg.stagnation_minutes}m <+{cfg.stagnation_mult_r:g}R"
                if cfg.stagnation_stop else "stagnation stop off")
    logging.info("Entry filters: %s | %s | %s | %s", vol_txt, mc_txt, stag_txt, "")
    trail_txt = "trail off"
    if cfg.trail_giveback_pct:
        trail_txt = (f"trail {cfg.trail_giveback_pct * 100:.0f}% giveback "
                     f"after scale")
        if cfg.arm_trail_without_add:
            trail_txt += " / armed at trigger with no add"
    logging.info("Exits: %s | daily loss halt %s | drawdown on portfolio MTM",
                 trail_txt,
                 "flattens the book" if cfg.flatten_on_halt
                 else "blocks new entries only")

    try:
        conn = connect_or_log_failure()
    except KiteConnectError as exc:
        # Transient failure: exit non-zero so systemd's Restart=on-failure
        # retries (the token itself is fine).
        logging.error("[NET] %s", exc)
        logging.shutdown()
        return 1
    if conn is None:
        alert_auth_failure(tag)
        logging.shutdown()
        return 0
    kite, access_token, api_key = conn
    trader = LivePaperTrader(kite, access_token, api_key, cfg,
                             # --paper-only is documented as changing nothing
                             # (the bot never sends real orders), so do NOT wire
                             # it to force_paper: that pinned PAPER mode AND
                             # bypassed the PAPER-mode signal skip, silently
                             # trading heavy-ADX signals the default arm skips.
                             # force_paper remains an internal/test-only mode.
                             log_csv=args.log_csv, force_paper=False,
                             tag=tag)

    # systemd stops the service with SIGTERM, whose default action kills Python
    # without running the `finally` block. Route both signals through
    # request_stop() so the main loop exits and stop() squares off.
    def _handle_stop(signum, _frame):
        trader.request_stop(f"signal {signum}")

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _handle_stop)
        except (ValueError, OSError):
            # Not the main thread (e.g. an embedding test harness).
            pass

    try:
        trader.initialize()
    except KiteAuthError as exc:
        # Expired token surfaced during the master download: exit 0, do not
        # restart-loop (same policy as connect_or_log_failure).
        logging.error("[AUTH] %s", exc)
        alert_auth_failure(tag, str(exc).splitlines()[0])
        logging.error("[AUTH] Access token is missing or expired. Refresh it with "
                      "`python live_kite_api_paper_trading.py --login` (or "
                      "./daily_start.sh), then start the service. Exiting 0 so "
                      "systemd does not restart-loop.")
        logging.shutdown()
        return 0
    except KiteConnectError as exc:
        logging.error("[NET] %s", exc)
        logging.shutdown()
        return 1
    # start() can also fail (KiteTicker construction, a bad token). Route it
    # through the same classification so it cannot restart-loop either.
    try:
        trader.start()
    except KiteAuthError as exc:
        logging.error("[AUTH] %s", exc)
        alert_auth_failure(tag, str(exc).splitlines()[0])
        logging.error("[AUTH] Access token is missing or expired. Refresh it with "
                      "`python live_kite_api_paper_trading.py --login` (or "
                      "./daily_start.sh), then start the service. Exiting 0 so "
                      "systemd does not restart-loop.")
        logging.shutdown()
        return 0
    except KiteConnectError as exc:
        logging.error("[NET] %s", exc)
        logging.shutdown()
        return 1
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if _is_auth_failure(exc):
            logging.error("[AUTH] %s", msg)
            alert_auth_failure(tag, msg)
            logging.shutdown()
            return 0
        logging.error("[NET] Could not start the WebSocket: %s", msg)
        logging.shutdown()
        return 1

    try:
        while trader.running:
            trader.heartbeat()
            time_mod.sleep(1)
    except KeyboardInterrupt:
        logging.info("Ctrl+C received.")
    finally:
        trader.stop()
        logging.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
