#!/usr/bin/env python3
"""
1-YEAR BACKTEST of the expE soft observability bundle.

Evaluates the log-only features added to expE over the last year of cached
1-hour index/constituent data (2025-12-18 .. 2026-12-18):

  * Sector contribution & heavyweight (top-5) decomposition
  * Breadth divergence (index day move vs constituent breadth)
  * Equal-weighted vs free-float-weighted breadth
  * Smoothed breadth (3 / 5 snapshot moving averages)
  * Breadth excluding the top-5 FF constituents
  * Asia-led global weights (Nikkei 225 + Hang Seng)
  * FII/DII flows & option positioning (historical feeds unavailable ->
    India VIX proxy reported separately; PCR/OI/GEX cannot be reconstructed)
  * Advance-decline line / McClellan oscillator
  * 52-week new highs / new lows / % above 200DMA
  * Weekly/monthly expiry and semi-annual Nifty rebalance calendar
  * Log-only relative-value / hedge / whiplash proxies: index-vs-FF-basket
    basis + alert, constituent dispersion, Black-Scholes VIX/spot insurance
    cost proxy and a whiplash-risk proxy. Option OI/PCR/GEX, option flow,
    real option premiums/greeks and FII/DII history remain UNAVAILABLE and
    are explicitly labelled in the output rather than fabricated.

Method mirrors backtest_breadth_2y.py: hourly mother-candle breakout signals
on the index, proxy option P&L = index move % x leverage, SL/target/scale
on premium. This is a relational proxy backtest, not a tradable P&L curve:

  * 1-hour bars (live bot uses 15-minute candles), static current constituents
    and static FF weights (survivorship bias).
  * No historical option premiums, FII/DII flows or option OI -> PCR/GEX and
    flow features cannot be backtested (listed as N/A).
  * Global daily closes for the Asia/main schemes are lagged to the prior
    completed global session (no lookahead).
  * Daily A-D/McClellan/NH-NL/200DMA at signal date use the prior completed
    session, never same-day close.

Usage:
    python backtest_soft_1y.py                 # NIFTY + BANKNIFTY, 1 year
    python backtest_soft_1y.py --index NIFTY
    python backtest_soft_1y.py --refresh-global
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from backtest_breadth_2y import (
    LEVERAGE,
    SCALE_PCT,
    SCALE_RATIO,
    TARGET_PCT,
    compute_indicators,
    generate_signals,
    simulate_trade,
)
from soft_observability import (
    ARB_BASIS_THRESHOLD_PP,
    ARB_MIN_WEIGHT_COVERAGE,
    HEDGE_BASIS_RISK_DISPERSION_PCT,
    HEDGE_HORIZON_DAYS,
    HEDGE_OTM_PCT,
    WHIPLASH_ELEVATED_SCORE,
    WHIPLASH_HIGH_SCORE,
    estimate_hedge_cost,
    rebalance_window,
)
from constituent_impact import compute_breakout_signals

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except Exception:  # pragma: no cover
    yf = None
    YFINANCE_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent

# expD/expE trade an 8% premium stop (live Config.sl_pct); the shared
# backtest_breadth_2y default is still the older 10%, so pin the live value
# here instead of inheriting it.
EXP_E_SL_PCT = 0.08
CACHE_DIR = BASE_DIR / ".cache" / "breadth_2y"
META_DIR = BASE_DIR / ".cache" / "constituents"
SOFT_CACHE_DIR = BASE_DIR / ".cache" / "soft_1y"
IST = ZoneInfo("Asia/Kolkata")

DEFAULT_START = "2025-12-18"
DEFAULT_END = "2026-12-18"

INDEX_PREFIX = {"NIFTY": "idx_NSEI_", "BANKNIFTY": "idx_NSEBANK_"}
GLOBAL_TICKERS = {
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
    "Dow Jones": "^DJI",
    "Nikkei 225": "^N225",
    "Hang Seng": "^HSI",
    "FTSE 100": "^FTSE",
    "DAX": "^GDAXI",
    "Crude Oil": "CL=F",
    "USD / INR": "INR=X",
}
MAIN_WEIGHTS = {
    "S&P 500": 0.25,
    "Nasdaq": 0.20,
    "Dow Jones": 0.15,
    "Nikkei 225": 0.15,
    "Hang Seng": 0.10,
    "FTSE 100": 0.05,
    "DAX": 0.05,
    "Crude Oil": -0.05,
    "USD / INR": -0.05,
}
ASIA_WEIGHTS = {"Nikkei 225": 0.40, "Hang Seng": 0.30}
GLOBAL_PROB_SCALE = 5.0
GLOBAL_FFILL_START = "2024-11-01"
GLOBAL_FFILL_END = "2026-12-20"

# NSE shifted the Nifty weekly/monthly expiry day from Thursday to Tuesday
# effective September 2025. Used only for calendar-tagging context.
EXPIRY_CHANGE_DATE = date(2025, 9, 1)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def _find_cached_file(prefix: str, index_symbols: set[str]) -> Path | None:
    """Pick the cached file whose symbol coverage matches the index best."""
    best = None
    best_score = (-1, -10**9)
    for path in sorted(CACHE_DIR.glob(f"{prefix}*.csv")):
        try:
            df = pd.read_csv(path, usecols=["symbol"], dtype=str)
            syms = {str(s).strip() for s in df["symbol"].dropna().unique()}
        except Exception:
            continue
        overlap = len(syms & index_symbols)
        score = (overlap, -len(syms))
        if score > best_score:
            best_score = score
            best = path
    return best


def load_weights(index: str) -> pd.DataFrame:
    """Prefer the complete live weights used by expE; fall back to 2y cache.

    .cache/constituents/ff_weights_<index>.csv has all 50 NIFTY / 14 BANKNIFTY
    names (the legacy 2y file dropped names whose reference price was missing,
    which excluded ~18% of NIFTY constituents from breadth).
    """
    live_path = META_DIR / f"ff_weights_{index.lower()}.csv"
    legacy_path = CACHE_DIR / f"ff_weights_{index.lower()}_2y.csv"
    path = live_path if live_path.exists() else legacy_path
    if not path.exists():
        raise FileNotFoundError(f"No FF weights for {index}")
    df = pd.read_csv(path)
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df = df.dropna(subset=["symbol", "weight"]).reset_index(drop=True)
    return df


def load_industries(index: str) -> dict[str, str]:
    path = META_DIR / f"constituents_{index.lower()}.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    sym_col = cols.get("symbol")
    ind_col = cols.get("industry") or cols.get("sector")
    if not sym_col or not ind_col:
        return {}
    out: dict[str, str] = {}
    for sym, ind in zip(df[sym_col], df[ind_col]):
        s = str(sym).strip()
        if not s or s.lower() == "nan":
            continue
        v = str(ind).strip() if ind is not None else ""
        if not v or v.lower() == "nan":
            v = "Unknown"
        out[s] = v
    return out


def load_index_hourly(index: str) -> pd.DataFrame:
    prefix = INDEX_PREFIX[index]
    matches = sorted(CACHE_DIR.glob(f"{prefix}*.csv"))
    if not matches:
        raise FileNotFoundError(f"No cached hourly index data for {index}")
    df = pd.read_csv(matches[0], parse_dates=["Datetime"])
    df = df.rename(columns={"Datetime": "ts"}).set_index("ts").sort_index()
    df = df.between_time("09:15", "15:30")
    return df


def load_daily_panel(index: str, symbols: list[str]) -> pd.DataFrame:
    path = _find_cached_file("daily_", set(symbols))
    if path is None:
        raise FileNotFoundError(f"No cached daily constituent data for {index}")
    df = pd.read_csv(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    ts_col = cols.get("ts") or cols.get("date")
    close_col = cols.get("close")
    sym_col = cols.get("symbol")
    df = df[[ts_col, close_col, sym_col]].copy()
    df.columns = ["ts", "close", "symbol"]
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True)
    df["date"] = df["ts"].dt.tz_convert(IST).dt.tz_localize(None).dt.normalize()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df.dropna(subset=["date", "close", "symbol"])
    panel = df.pivot_table(index="date", columns="symbol", values="close",
                           aggfunc="last").sort_index()
    keep = [s for s in symbols if s in panel.columns]
    panel = panel[keep]
    return panel


def load_hourly_constituents(index: str, symbols: list[str]) -> pd.DataFrame:
    path = _find_cached_file("cons_", set(symbols))
    if path is None:
        raise FileNotFoundError(f"No cached hourly constituent data for {index}")
    df = pd.read_csv(path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    ts_col = cols.get("ts") or cols.get("datetime")
    close_col = cols.get("close")
    sym_col = cols.get("symbol")
    df = df[[ts_col, close_col, sym_col]].copy()
    df.columns = ["ts", "close", "symbol"]
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df.dropna(subset=["ts", "close", "symbol"])
    panel = df.pivot_table(index="ts", columns="symbol", values="close",
                           aggfunc="last").sort_index()
    keep = [s for s in symbols if s in panel.columns]
    panel = panel[keep]
    return panel


def load_constituent_breakout_signals(
    index: str, symbols: list[str],
) -> dict[str, pd.DataFrame]:
    """Load cached 5m constituent bars, resample to 15m, compute MC flags.

    The 1h cache (7 bars/day) is too coarse for a 15m mother-candle monitor;
    the 5m intraday cache is resampled to the live 15m timeframe. Returns
    {symbol: DataFrame[ts -> long_signal, short_signal, body_ratio]}.
    """
    files = sorted(META_DIR.glob(f"intraday_5m_{index.lower()}_*.csv"))
    if not files:
        return {}
    symset = {str(s).strip() for s in symbols if str(s).strip()}
    best = None
    best_score = (-1, -10**30)
    for path in files:
        try:
            head = pd.read_csv(path, usecols=["symbol", "ts"])
        except Exception:
            continue
        covered = {str(x).strip() for x in head["symbol"].dropna().unique()}
        overlap = len(covered & symset)
        ts = pd.to_datetime(head["ts"], errors="coerce").dropna()
        start = ts.min().value if not ts.empty else 10**30
        score = (overlap, -int(start))
        if score > best_score:
            best_score = score
            best = path
    if best is None:
        return {}
    try:
        raw = pd.read_csv(best, usecols=["symbol", "ts", "open", "high",
                                         "low", "close"], low_memory=False)
    except Exception:
        return {}
    raw["symbol"] = raw["symbol"].astype(str).str.strip()
    raw = raw[raw["symbol"].isin(symset)].copy()
    raw["ts"] = pd.to_datetime(raw["ts"], errors="coerce")
    raw = raw.dropna(subset=["ts"])
    out: dict[str, pd.DataFrame] = {}
    for sym, grp in raw.groupby("symbol"):
        try:
            sig = compute_breakout_signals(grp, interval_minutes=15,
                                           resample=True)
            if not sig.empty:
                sig = sig.set_index("ts").sort_index()
                out[str(sym)] = sig[["long_signal", "short_signal",
                                     "body_ratio"]]
        except Exception:
            continue
    return out


def build_daily_regime(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily A-D line, McClellan oscillator, 52w NH/NL and % > 200DMA."""
    panel = panel.sort_index()
    diffs = panel.diff()
    advances = (diffs > 0).sum(axis=1)
    declines = (diffs < 0).sum(axis=1)
    net = (advances - declines).astype(float)
    ad_line = net.cumsum()
    ema19 = net.ewm(span=19, adjust=False).mean()
    ema39 = net.ewm(span=39, adjust=False).mean()
    mcclellan = ema19 - ema39
    mcclellan_sum = mcclellan.cumsum()

    window = 252
    min_periods = 60
    roll_max = panel.rolling(window=window, min_periods=min_periods).max()
    roll_min = panel.rolling(window=window, min_periods=min_periods).min()
    valid = panel.notna()
    new_highs = ((panel >= roll_max) & valid & roll_max.notna()).sum(axis=1)
    new_lows = ((panel <= roll_min) & valid & roll_min.notna()).sum(axis=1)

    ma200 = panel.rolling(window=200, min_periods=200).mean()
    valid_ma = valid & ma200.notna()
    denom = valid_ma.sum(axis=1).replace(0, np.nan)
    pct_above = ((panel > ma200) & valid_ma).sum(axis=1) / denom * 100.0
    return pd.DataFrame({
        "asof": [d.date().isoformat() for d in panel.index],
        "advances": advances.astype(int),
        "declines": declines.astype(int),
        "net_advances": net,
        "ad_line": ad_line,
        "ad_slope_5d": ad_line - ad_line.shift(5),
        "mcclellan_osc": mcclellan,
        "mcclellan_sum": mcclellan_sum,
        "new_highs_52w": new_highs.astype(int),
        "new_lows_52w": new_lows.astype(int),
        "nh_nl_net": (new_highs - new_lows).astype(int),
        "pct_above_200dma": pct_above,
        "n_symbols": valid.sum(axis=1).astype(int),
    }, index=panel.index)


def _asof_previous(df: pd.DataFrame, dates: list[pd.Timestamp]) -> pd.DataFrame:
    """Last row strictly before each date (no same-day lookahead)."""
    if df.empty:
        return pd.DataFrame(index=pd.DatetimeIndex(dates))
    idx = df.index.values
    positions = np.searchsorted(idx, np.array(
        [np.datetime64(d) for d in dates], dtype="datetime64[ns]"), side="left") - 1
    rows = []
    for pos in positions:
        rows.append(df.iloc[int(pos)] if pos >= 0 else
                    pd.Series(np.nan, index=df.columns))
    out = pd.DataFrame(rows, index=pd.DatetimeIndex(dates))
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def load_global_daily(refresh: bool = False) -> pd.DataFrame:
    """Download/cache daily closes for global indexes + India VIX."""
    SOFT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = SOFT_CACHE_DIR / "global_daily.csv"
    if cache_path.exists() and not refresh:
        df = pd.read_csv(cache_path, parse_dates=["date"]).set_index("date")
        if not df.empty:
            return df
    if not YFINANCE_AVAILABLE:
        return pd.DataFrame()
    tickers = dict(GLOBAL_TICKERS)
    tickers["India VIX"] = "^INDIAVIX"
    frames: dict[str, pd.Series] = {}
    for name, tic in tickers.items():
        try:
            hist = yf.Ticker(tic).history(start=GLOBAL_FFILL_START,
                                          end=GLOBAL_FFILL_END,
                                          interval="1d", auto_adjust=False)
            if hist is None or hist.empty:
                logging.warning("No global data for %s (%s)", name, tic)
                continue
            closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
            # Preserve each exchange's local session date.
            dates = [pd.Timestamp(d.date()) for d in closes.index]
            s = pd.Series(closes.values, index=pd.DatetimeIndex(dates))
            s = s[~s.index.duplicated(keep="last")].sort_index()
            frames[name] = s
        except Exception as exc:
            logging.warning("Failed to fetch %s (%s): %s", name, tic, exc)
    if not frames:
        return pd.DataFrame()
    df = pd.DataFrame(frames).sort_index()
    df.index.name = "date"
    df.to_csv(cache_path)
    return df


def build_global_features(global_daily: pd.DataFrame,
                          signal_dates: list[pd.Timestamp]) -> pd.DataFrame:
    """Prior-session global moves and Asia/main biases per signal date."""
    if global_daily.empty or not signal_dates:
        return pd.DataFrame(index=pd.DatetimeIndex(signal_dates))
    dates = sorted(set(signal_dates))
    # Session-to-session returns on each exchange's own trading dates. ffill
    # carries the last session return across exchange-specific holidays, and
    # _asof_previous() only ever takes rows strictly before the Indian signal
    # date (never same-day/missing-day zero returns).
    closes = global_daily.sort_index()
    rets = (closes.pct_change(fill_method=None) * 100.0).ffill()
    prev_rets = _asof_previous(rets, dates)
    if "India VIX" in closes.columns:
        vix_prev_df = _asof_previous(closes[["India VIX"]].ffill(), dates)
        prev_vix = vix_prev_df["India VIX"].reindex(pd.DatetimeIndex(dates))
        vix_chg_raw = (closes["India VIX"].pct_change(
            5, fill_method=None) * 100.0).ffill()
        vix_chg_df = _asof_previous(vix_chg_raw.to_frame("chg"), dates)
        vix_chg5 = vix_chg_df["chg"].reindex(pd.DatetimeIndex(dates))
    else:
        prev_vix = pd.Series(np.nan, index=pd.DatetimeIndex(dates))
        vix_chg5 = pd.Series(np.nan, index=pd.DatetimeIndex(dates))

    def _scheme(weights: dict[str, float]) -> tuple[pd.Series, pd.Series, pd.Series]:
        cols = [c for c in weights if c in prev_rets.columns]
        if not cols:
            n = len(dates)
            return (pd.Series(np.nan, index=pd.DatetimeIndex(dates)),
                    pd.Series(np.nan, index=pd.DatetimeIndex(dates)),
                    pd.Series("NEUTRAL", index=pd.DatetimeIndex(dates)))
        sub = prev_rets[cols]
        w = pd.Series({c: weights[c] for c in cols})
        num = sub.fillna(0.0).mul(w, axis=1).sum(axis=1)
        den = sub.notna().mul(w.abs(), axis=1).sum(axis=1).replace(0, np.nan)
        move = (num / den).round(4)
        prob = (50.0 + move * GLOBAL_PROB_SCALE).clip(0.0, 100.0).round(1)
        bias = np.where(prob > 55.0, "BULLISH",
                        np.where(prob < 45.0, "BEARISH", "NEUTRAL"))
        return move, prob, pd.Series(bias, index=sub.index)

    main_move, main_prob, main_bias = _scheme(MAIN_WEIGHTS)
    asia_move, asia_prob, asia_bias = _scheme(ASIA_WEIGHTS)
    return pd.DataFrame({
        "global_main_move_pct": main_move,
        "global_main_prob": main_prob,
        "global_main_bias": main_bias,
        "global_asia_move_pct": asia_move,
        "global_asia_prob": asia_prob,
        "global_asia_bias": asia_bias,
        "india_vix_close": prev_vix,
        "india_vix_chg_5d": vix_chg5,
    }, index=pd.DatetimeIndex(dates))


# --------------------------------------------------------------------------
# Breadth tape
# --------------------------------------------------------------------------
def build_enriched_tape(index: str, weights: pd.DataFrame,
                        daily_panel: pd.DataFrame,
                        hourly_cons: pd.DataFrame,
                        industries: dict[str, str],
                        idx_df: pd.DataFrame) -> pd.DataFrame:
    """Per-bar breadth, FF impact, top-5/sector decomposition and smoothing."""
    symbols = [s for s in weights["symbol"].tolist() if s in hourly_cons.columns]
    close = hourly_cons[symbols].sort_index()
    weight_vec = weights.set_index("symbol")["weight"].reindex(symbols).fillna(0.0)

    # Previous daily close for each hourly bar's trading date.
    daily = daily_panel.sort_index()
    day_keys = close.index.normalize()
    prev_daily = daily.shift(1).reindex(day_keys)
    prev_daily.index = close.index
    chg = close.div(prev_daily) - 1.0

    valid = chg.notna()
    n_valid = valid.sum(axis=1)
    keep = n_valid > 0
    chg = chg.loc[keep]
    valid = valid.loc[keep]
    n_valid = n_valid.loc[keep]
    if chg.empty:
        return pd.DataFrame()

    wv = valid.mul(weight_vec, axis=1)
    covered_w = wv.sum(axis=1)
    keep = covered_w > 0
    chg = chg.loc[keep]
    valid = valid.loc[keep]
    n_valid = n_valid.loc[keep]
    wv = wv.loc[keep]
    covered_w = covered_w.loc[keep]

    up = (chg > 0) & valid
    breadth = up.sum(axis=1) / n_valid * 100.0
    up_w = up.mul(weight_vec, axis=1).sum(axis=1)
    ff_breadth = up_w / covered_w * 100.0
    breadth_gap = ff_breadth - breadth

    # Raw contribution in index points-percent, matching live
    # constituent_impact.compute_index_impact (impact_pp = weight * chg_pct).
    contrib = chg.fillna(0.0) * wv * 100.0
    ff_move = contrib.sum(axis=1).div(covered_w) * 100.0

    ranked = weights.sort_values("weight", ascending=False)
    top5 = [s for s in ranked["symbol"].head(5).tolist() if s in symbols]
    rest = [s for s in symbols if s not in set(top5)]
    top5_cols = [c for c in top5 if c in contrib.columns]
    rest_cols = [c for c in rest if c in contrib.columns]

    top5_impact = contrib[top5_cols].sum(axis=1) if top5_cols else pd.Series(0.0, index=contrib.index)
    rest_impact = contrib[rest_cols].sum(axis=1) if rest_cols else pd.Series(0.0, index=contrib.index)
    top5_weight_total_pct = float(ranked["weight"].head(5).sum() * 100.0)

    n_rest = valid[rest_cols].sum(axis=1) if rest_cols else pd.Series(0.0, index=contrib.index)
    up_rest = up[rest_cols].sum(axis=1) if rest_cols else pd.Series(0.0, index=contrib.index)
    breadth_ex_top5 = (up_rest / n_rest.replace(0, np.nan)) * 100.0
    rest_covered_w = wv[rest_cols].sum(axis=1) if rest_cols else pd.Series(0.0, index=contrib.index)
    rest_raw_pct = ((chg.fillna(0.0) * wv[rest_cols]).sum(axis=1) * 100.0
                    if rest_cols else pd.Series(0.0, index=contrib.index))
    ff_move_ex_top5 = (rest_raw_pct / rest_covered_w.replace(0, np.nan))

    # Sector decomposition from cached Industry metadata.
    sector_map = {s: industries.get(s, "Unknown") for s in symbols}
    sec_series = pd.Series(sector_map)
    sector_contrib = contrib.T.groupby(sec_series).sum().T
    sector_weight = wv.T.groupby(sec_series).sum().T
    sector_arr = sector_contrib.to_numpy()
    sector_present = sector_weight.to_numpy() > 0
    n_sector_present = sector_present.sum(axis=1)
    n_sector_pos = ((sector_arr > 0) & sector_present).sum(axis=1)
    sector_breadth = np.where(n_sector_present > 0,
                              n_sector_pos / n_sector_present * 100.0, np.nan)
    # Dispersion only across sectors that actually have priced constituents.
    sector_vals = np.where(sector_present, sector_arr, np.nan)
    with np.errstate(all="ignore"):
        sector_disp = np.nanstd(sector_vals, axis=1)
        sector_disp = np.where(np.isfinite(sector_disp), sector_disp, np.nan)
    abs_sector = np.abs(sector_vals)
    lead_idx = np.nanargmax(np.where(np.isfinite(abs_sector), abs_sector, -1), axis=1)
    sector_names = np.array(sector_contrib.columns)
    top_sector = sector_names[lead_idx]
    top_sector_impact = sector_vals[np.arange(len(sector_vals)), lead_idx]
    pos_sector_vals = np.where((sector_vals > 0), sector_vals, np.nan)
    neg_sector_vals = np.where((sector_vals < 0), sector_vals, np.nan)
    with np.errstate(all="ignore"):
        top_pos_sector = np.nanmax(pos_sector_vals, axis=1)
        top_neg_sector = np.nanmin(neg_sector_vals, axis=1)
    top_pos_sector = np.where(np.isfinite(top_pos_sector), top_pos_sector, 0.0)
    top_neg_sector = np.where(np.isfinite(top_neg_sector), top_neg_sector, 0.0)

    # Index day change vs prior session close, aligned to the same bar close.
    idx_close = idx_df["Close"]
    idx_daily = idx_close.groupby(idx_close.index.normalize()).last().sort_index()
    idx_prev = idx_daily.shift(1).reindex(chg.index.normalize())
    idx_prev.index = chg.index
    idx_now = idx_close.reindex(chg.index)
    idx_day_chg = (idx_now.values / idx_prev.values - 1.0) * 100.0

    breadth_ma3 = breadth.rolling(3, min_periods=3).mean()
    breadth_ma5 = breadth.rolling(5, min_periods=5).mean()
    ff_ma3 = ff_breadth.rolling(3, min_periods=3).mean()
    ff_ma5 = ff_breadth.rolling(5, min_periods=5).mean()

    divergence = np.full(len(chg), "flat", dtype=object)
    day_chg_arr = pd.Series(idx_day_chg, index=chg.index)
    b_arr = breadth
    divergence[(day_chg_arr > 0) & (b_arr < 50.0)] = "index_up_breadth_weak"
    divergence[(day_chg_arr > 0) & (b_arr > 50.0)] = "aligned_up"
    divergence[(day_chg_arr < 0) & (b_arr > 50.0)] = "index_down_breadth_strong"
    divergence[(day_chg_arr < 0) & (b_arr < 50.0)] = "aligned_down"

    # Log-only relative-value / dispersion features (mirror soft_observability
    # compute_basis_arbitrage and constituent_impact dispersion_pct).
    dispersion_pct = chg.where(valid).std(axis=1, ddof=0).fillna(0.0) * 100.0
    basis_arr = (day_chg_arr - ff_move).astype(float)
    basis_abs = basis_arr.abs()
    basis_direction = np.full(len(chg), "unknown", dtype=object)
    finite_basis = np.isfinite(basis_arr.to_numpy(dtype=float))
    b_vals = basis_arr.to_numpy(dtype=float)
    b_abs = basis_abs.to_numpy(dtype=float)
    basis_direction[finite_basis & (b_abs < ARB_BASIS_THRESHOLD_PP / 2.0)] = "aligned"
    basis_direction[finite_basis & (b_abs >= ARB_BASIS_THRESHOLD_PP / 2.0)
                    & (b_abs < ARB_BASIS_THRESHOLD_PP)] = np.where(
        b_vals[finite_basis & (b_abs >= ARB_BASIS_THRESHOLD_PP / 2.0)
               & (b_abs < ARB_BASIS_THRESHOLD_PP)] > 0, "index_rich", "index_cheap")
    basis_direction[finite_basis & (b_abs >= ARB_BASIS_THRESHOLD_PP)] = np.where(
        b_vals[finite_basis & (b_abs >= ARB_BASIS_THRESHOLD_PP)] > 0,
        "index_rich", "index_cheap")
    coverage_pct = covered_w * 100.0
    basis_alert = ((b_abs >= ARB_BASIS_THRESHOLD_PP)
                   & (coverage_pct.to_numpy(dtype=float) >= ARB_MIN_WEIGHT_COVERAGE)
                   & finite_basis)

    tape = pd.DataFrame({
        "breadth_up_pct": breadth,
        "ff_breadth_pct": ff_breadth,
        "breadth_gap_pct": breadth_gap,
        "breadth_weight_divergence": breadth_gap.abs() >= 10.0,
        "breadth_ex_top5_pct": breadth_ex_top5,
        "ff_move_ex_top5_pct": ff_move_ex_top5,
        "ff_move_pct": ff_move,
        "top5_weight_total_pct": top5_weight_total_pct,
        "top5_impact_pp": top5_impact,
        "rest_impact_pp": rest_impact,
        "breadth_ma3": breadth_ma3,
        "breadth_ma5": breadth_ma5,
        "ff_breadth_ma3": ff_ma3,
        "ff_breadth_ma5": ff_ma5,
        "sector_breadth_pct": sector_breadth,
        "sector_dispersion": sector_disp,
        "top_sector": top_sector,
        "top_sector_impact_pp": top_sector_impact,
        "top_pos_sector_pp": top_pos_sector,
        "top_neg_sector_pp": top_neg_sector,
        "index_day_chg_pct": day_chg_arr,
        "breadth_divergence": divergence,
        "dispersion_pct": dispersion_pct,
        "basis_pp": basis_arr,
        "basis_direction": basis_direction,
        "basis_alert": basis_alert,
        "n_symbols_priced": n_valid,
        "covered_weight_pct": covered_w * 100.0,
    }, index=chg.index)
    return tape


# --------------------------------------------------------------------------
# Calendar helpers
# --------------------------------------------------------------------------
def _month_last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    d = nxt - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def build_calendar(trading_dates: list[date]) -> dict:
    """Weekly (Thu -> Tue from Sep-2025) and monthly expiries + DTE."""
    if not trading_dates:
        return {}
    trading_set = set(trading_dates)
    # Group trading dates by ISO week.
    weeks: dict[tuple[int, int], list[date]] = {}
    for d in trading_dates:
        iso = d.isocalendar()
        weeks.setdefault((iso.year, iso.week), []).append(d)

    expiry_days: set[date] = set()
    for (year, week), days in weeks.items():
        days = sorted(days)
        ref = days[len(days) // 2]
        weekday = 3 if ref < EXPIRY_CHANGE_DATE else 1  # Thu -> Tue
        # Target date in the week of the first trading day.
        week_start = days[0] - timedelta(days=days[0].weekday())
        target = week_start + timedelta(days=weekday)
        candidates = [d for d in days if d <= target]
        if candidates:
            expiry_days.add(candidates[-1])
        elif days:
            expiry_days.add(days[0])
    expiry_sorted = sorted(expiry_days)

    months: dict[tuple[int, int], list[date]] = {}
    for d in expiry_sorted:
        months.setdefault((d.year, d.month), []).append(d)
    monthly_expiries = sorted(v[-1] for v in months.values()
                              if v and v[-1] in trading_set)

    trading_sorted = sorted(trading_dates)
    trade_pos = {d: i for i, d in enumerate(trading_sorted)}

    return {
        "weekly_expiries": expiry_sorted,
        "monthly_expiries": monthly_expiries,
        "trade_pos": trade_pos,
    }


def calendar_for_date(d: date, cal: dict) -> dict:
    weekly = cal.get("weekly_expiries", [])
    monthly = cal.get("monthly_expiries", [])
    trade_pos = cal.get("trade_pos", {})
    is_weekly = d in set(weekly)
    is_monthly = d in set(monthly)

    def _dte(expiries: list[date]) -> int | None:
        nxt = next((e for e in expiries if e >= d), None)
        if nxt is None:
            return None
        return trade_pos.get(nxt, 0) - trade_pos.get(d, 0)

    reb = rebalance_window(d)
    return {
        "is_expiry_day": is_weekly,
        "is_monthly_expiry": is_monthly,
        "days_to_expiry": _dte(weekly),
        "days_to_monthly_expiry": _dte(monthly),
        "rebalance_window": bool(reb.get("rebalance_window")),
        "rebalance_phase": reb.get("rebalance_phase", ""),
        "rebalance_date": reb.get("rebalance_date", ""),
    }


# --------------------------------------------------------------------------
# Feature assembly and evaluation
# --------------------------------------------------------------------------
def build_signal_table(index: str, start: date, end: date,
                       leverage: float, sl_pct: float, target_pct: float,
                       scale_pct: float, scale_ratio: float,
                       global_features: pd.DataFrame) -> pd.DataFrame:
    weights = load_weights(index)
    symbols = weights["symbol"].tolist()
    idx_df = load_index_hourly(index)
    idx_df = compute_indicators(idx_df)
    idx_hourly = idx_df.copy()
    # Recompute ADX exactly as backtest_breadth_2y.run does.
    high, low, close = idx_df["High"], idx_df["Low"], idx_df["Close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=idx_df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=idx_df.index)
    tr = pd.concat([high - low, (high - close.shift()).abs(),
                    (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    idx_df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    sig = generate_signals(idx_df).dropna(subset=["datetime"])
    sig["datetime"] = pd.to_datetime(sig["datetime"])
    sig = sig[(sig["datetime"].dt.date >= start) & (sig["datetime"].dt.date <= end)]
    # Exclude entries at or after trade_end (15:15): the live bot refuses them
    # and there are no subsequent bars to simulate an exit.
    sig = sig[sig["datetime"].dt.time < pd.Timestamp("15:15").time()]
    if sig.empty:
        return pd.DataFrame()

    daily_panel = load_daily_panel(index, symbols)
    hourly_cons = load_hourly_constituents(index, symbols)
    industries = load_industries(index)
    tape = build_enriched_tape(index, weights, daily_panel, hourly_cons,
                               industries, idx_hourly)
    daily_regime = build_daily_regime(daily_panel)
    # 15m constituent mother-candle breakout flags (covered window only).
    const_break_sig = load_constituent_breakout_signals(index, symbols)
    const_long = const_short = None
    if const_break_sig:
        const_long = pd.DataFrame({
            s: d["long_signal"] for s, d in const_break_sig.items()})
        const_short = pd.DataFrame({
            s: d["short_signal"] for s, d in const_break_sig.items()})
        idx_c = const_long.index.union(const_short.index).sort_values()
        const_long = const_long.reindex(idx_c).fillna(False).astype(bool)
        const_short = const_short.reindex(idx_c).fillna(False).astype(bool)
    trading_dates = sorted({ts.date() for ts in idx_df.index})
    cal = build_calendar(trading_dates)

    date_end = {}
    for i, ts in enumerate(idx_df.index):
        date_end[ts.date()] = i

    rows = []
    dropped_no_tape = 0
    for _, s in sig.iterrows():
        ts = pd.Timestamp(s["datetime"])
        end_idx = date_end.get(ts.date(), len(idx_df) - 1)
        out = simulate_trade(idx_df, s, end_idx, leverage, sl_pct,
                             target_pct, scale_pct, scale_ratio)
        e = tape.loc[ts] if ts in tape.index else None
        if e is None:
            # Fallback: last tape row within the same session before ts.
            same_day = tape[tape.index.date == ts.date()]
            same_day = same_day[same_day.index <= ts]
            if same_day.empty:
                dropped_no_tape += 1
                continue
            e = same_day.iloc[-1]
        side = int(s["side"])
        row = {
            "index": index,
            "datetime": ts,
            "date": ts.date().isoformat(),
            "side": side,
            "opt": s["opt"],
            "entry_spot": float(s["entry_spot"]),
            "body_ratio": float(s["body_ratio"]),
            "adx": float(s["adx"]),
            "r": float(out["r"]),
            "exit": out["exit"],
            "scaled": bool(out["scaled"]),
            "win": bool(out["r"] > 0),
            "mfe": float(out["mfe"]),
            "mae": float(out["mae"]),
        }
        for c in tape.columns:
            row[c] = e[c]
        row["top_sector"] = str(row["top_sector"])

        # Side-aligned features: higher = more supportive of trade side.
        def align_start(val):
            return val if side > 0 else 100.0 - val

        row["breadth_aligned_pct"] = align_start(row["breadth_up_pct"])
        row["ff_breadth_aligned_pct"] = align_start(row["ff_breadth_pct"])
        row["breadth_ex_top5_aligned_pct"] = align_start(row["breadth_ex_top5_pct"])
        row["breadth_ma3_aligned_pct"] = align_start(row["breadth_ma3"])
        row["breadth_ma5_aligned_pct"] = align_start(row["breadth_ma5"])
        row["sector_breadth_aligned_pct"] = align_start(row["sector_breadth_pct"])
        row["top5_aligned_pp"] = side * float(row["top5_impact_pp"])
        row["rest_aligned_pp"] = side * float(row["rest_impact_pp"])
        row["ff_move_aligned_pct"] = side * float(row["ff_move_pct"])
        row["top_sector_aligned_pp"] = side * float(row["top_sector_impact_pp"])
        row["top5_only_move"] = bool(
            (row["top5_aligned_pp"] > 0) and (row["rest_aligned_pp"] < 0))
        row["broad_participation"] = bool(row["rest_aligned_pp"] > 0)

        # Daily regime (prior completed session only).
        dkey = ts.normalize()
        dreg = _asof_previous(daily_regime, [dkey])
        if not dreg.empty:
            dr = dreg.iloc[0]
            row["daily_asof"] = dr.get("asof")
            for c in ("ad_line", "ad_slope_5d", "mcclellan_osc",
                      "mcclellan_sum", "new_highs_52w", "new_lows_52w",
                      "nh_nl_net", "pct_above_200dma"):
                row[f"daily_{c}"] = dr.get(c)
            row["mcclellan_aligned"] = side * float(row["daily_mcclellan_osc"]) \
                if pd.notna(row["daily_mcclellan_osc"]) else np.nan
            row["ad_slope_aligned"] = side * float(row["daily_ad_slope_5d"]) \
                if pd.notna(row["daily_ad_slope_5d"]) else np.nan
            row["nh_nl_aligned"] = side * float(row["daily_nh_nl_net"]) \
                if pd.notna(row["daily_nh_nl_net"]) else np.nan
            row["pct_above_200_aligned"] = (
                align_start(row["daily_pct_above_200dma"])
                if pd.notna(row["daily_pct_above_200dma"]) else np.nan)
        else:
            row["daily_asof"] = None

        # Global (prior global session).
        if not global_features.empty and dkey in global_features.index:
            gf = global_features.loc[dkey]
            for c in global_features.columns:
                row[c] = gf[c]
            row["global_main_aligned"] = side * float(row["global_main_move_pct"]) \
                if pd.notna(row["global_main_move_pct"]) else np.nan
            row["global_asia_aligned"] = side * float(row["global_asia_move_pct"]) \
                if pd.notna(row["global_asia_move_pct"]) else np.nan
            row["global_main_conflict"] = bool(
                (side > 0 and row["global_main_bias"] == "BEARISH") or
                (side < 0 and row["global_main_bias"] == "BULLISH"))
            row["global_asia_conflict"] = bool(
                (side > 0 and row["global_asia_bias"] == "BEARISH") or
                (side < 0 and row["global_asia_bias"] == "BULLISH"))
        else:
            row["global_main_bias"] = "NEUTRAL"
            row["global_asia_bias"] = "NEUTRAL"
            row["global_main_aligned"] = np.nan
            row["global_asia_aligned"] = np.nan
            row["global_main_conflict"] = False
            row["global_asia_conflict"] = False

        # Calendar context.
        row.update(calendar_for_date(ts.date(), cal))

        # Log-only relative-value / insurance-cost / whiplash proxies.
        # Option OI/PCR/GEX, option-flow bias, real option premiums/greeks and
        # FII/DII flows have no historical cache -> explicitly labelled
        # unavailable instead of fabricated.
        row["fii_dii_flow_data"] = "UNAVAILABLE_BACKTEST"
        row["option_oi_pcr_gex_data"] = "UNAVAILABLE_BACKTEST"
        row["option_flow_bias"] = "UNAVAILABLE_BACKTEST"
        row["hedge_cost_data"] = "VIX_SPOT_BS_PROXY_ONLY"
        row["basket_hedge_data"] = "PROXY_BREADTH_BASIS_DISPERSION_ONLY"
        row["constituent_dispersion_pct"] = float(row.get("dispersion_pct", np.nan))
        try:
            vix_val = float(row.get("india_vix_close"))
            if not math.isfinite(vix_val):
                vix_val = None
        except (TypeError, ValueError):
            vix_val = None
        try:
            spot_val = float(row["entry_spot"])
        except (TypeError, ValueError):
            spot_val = None
        try:
            put_proxy = estimate_hedge_cost(
                index, spot_val, vix_val, side="long",
                otm_pct=HEDGE_OTM_PCT, horizon_days=HEDGE_HORIZON_DAYS)
            call_proxy = estimate_hedge_cost(
                index, spot_val, vix_val, side="short",
                otm_pct=HEDGE_OTM_PCT, horizon_days=HEDGE_HORIZON_DAYS)
        except Exception:
            put_proxy, call_proxy = {}, {}
        aligned_proxy = put_proxy if side > 0 else call_proxy
        row["hedge_cost_proxy_pct"] = aligned_proxy.get("hedge_cost_pct")
        row["hedge_cost_aligned_vs_expected"] = aligned_proxy.get(
            "hedge_cost_vs_expected")
        row["put_hedge_cost_proxy_pct"] = put_proxy.get("hedge_cost_pct")
        row["call_hedge_cost_proxy_pct"] = call_proxy.get("hedge_cost_pct")

        # Whiplash-risk proxy (same weights as compute_whiplash_risk where
        # historical inputs exist; option-conflict factors remain N/A).
        wl_score = 0.0
        if row.get("breadth_divergence") in ("index_up_breadth_weak",
                                              "index_down_breadth_strong"):
            wl_score += 25.0
        if pd.notna(row.get("breadth_gap_pct")) and abs(float(row["breadth_gap_pct"])) >= 10.0:
            wl_score += 10.0
        if pd.notna(row.get("basis_pp")) and abs(float(row["basis_pp"])) >= ARB_BASIS_THRESHOLD_PP:
            wl_score += 10.0
        if pd.notna(row.get("dispersion_pct")) and float(row["dispersion_pct"]) >= HEDGE_BASIS_RISK_DISPERSION_PCT:
            wl_score += 10.0
        if bool(row.get("global_main_conflict")):
            wl_score += 10.0
        if vix_val is not None:
            if vix_val >= 25.0:
                wl_score += 20.0
            elif vix_val >= 20.0:
                wl_score += 15.0
            elif vix_val < 10.0:
                wl_score += 5.0
        if row.get("is_expiry_day"):
            wl_score += 10.0
        elif row.get("is_monthly_expiry"):
            wl_score += 5.0
        wl_score = max(0.0, min(100.0, wl_score))
        row["whiplash_proxy_score"] = round(wl_score, 1)
        row["whiplash_proxy_level"] = (
            "HIGH" if wl_score >= WHIPLASH_HIGH_SCORE else
            "ELEVATED" if wl_score >= WHIPLASH_ELEVATED_SCORE else "LOW")
        row["whiplash_proxy_hedge_tier"] = {
            "HIGH": "protective_index_option_or_collar_or_stand_aside",
            "ELEVATED": "half_size_plus_protective_index_option",
            "LOW": "standard_stop_no_extra_hedge",
        }[row["whiplash_proxy_level"]]

        # Constituent 15m mother-candle breakouts as of the signal bar close.
        row["const_breakout_long_count"] = np.nan
        row["const_breakout_short_count"] = np.nan
        row["const_breakout_net"] = np.nan
        row["const_breakout_aligned_count"] = np.nan
        row["const_breakout_against_count"] = np.nan
        if const_long is not None and len(const_long):
            cut = ts + pd.Timedelta(minutes=45)
            if cut >= const_long.index[0]:
                pos = int(const_long.index.searchsorted(cut, side="right") - 1)
                if pos >= 0:
                    lc = int(const_long.iloc[pos].sum())
                    sc = int(const_short.iloc[pos].sum())
                    row["const_breakout_long_count"] = lc
                    row["const_breakout_short_count"] = sc
                    row["const_breakout_net"] = lc - sc
                    row["const_breakout_aligned_count"] = lc if side > 0 else sc
                    row["const_breakout_against_count"] = sc if side > 0 else lc

        # Existing expE soft-filter decisions (defaults: breadth 50, FF 0).
        row["breadth_conflict"] = bool(
            (side > 0 and row["breadth_up_pct"] < 50.0) or
            (side < 0 and row["breadth_up_pct"] > 50.0))
        row["ff_conflict"] = bool(
            (side > 0 and row["ff_move_pct"] < 0.0) or
            (side < 0 and row["ff_move_pct"] > 0.0))
        row["expE_would_block"] = bool(
            row["global_main_conflict"] or row["breadth_conflict"] or
            row["ff_conflict"])
        rows.append(row)

    if dropped_no_tape:
        print(f"  Dropped {dropped_no_tape} signals (no tape data for entry timestamp)")
    res = pd.DataFrame(rows)
    if not res.empty:
        res = res.sort_values("datetime").reset_index(drop=True)
    return res


def _spearman_test(x: pd.Series, y: pd.Series, n_perm: int = 5000,
                   seed: int = 20261220) -> tuple[float, float, int]:
    """Spearman rho plus two-sided permutation p-value (no scipy required)."""
    sub = pd.concat([pd.to_numeric(x, errors="coerce"),
                     pd.to_numeric(y, errors="coerce")], axis=1).dropna()
    n = len(sub)
    if (n < 10 or sub.iloc[:, 0].nunique() < 2
            or sub.iloc[:, 1].nunique() < 2):
        return np.nan, np.nan, n
    xr = sub.iloc[:, 0].rank().to_numpy(dtype=float)
    yr = sub.iloc[:, 1].rank().to_numpy(dtype=float)
    xr = (xr - xr.mean()) / xr.std()
    yr = (yr - yr.mean()) / yr.std()
    rho = float(np.dot(xr, yr) / n)
    if n_perm <= 0:
        return rho, np.nan, n
    rng = np.random.default_rng(seed)
    perms = rng.permuted(np.tile(yr, (n_perm, 1)), axis=1)
    perm_rho = (perms @ xr) / n
    p = (1.0 + float(np.sum(np.abs(perm_rho) >= abs(rho) - 1e-12))) \
        / (n_perm + 1.0)
    return rho, p, n


def summarize_baseline(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0}
    n = len(df)
    wins = int((df["r"] > 0).sum())
    losses = int((df["r"] < 0).sum())
    gw = float(df.loc[df["r"] > 0, "r"].sum())
    gl = abs(float(df.loc[df["r"] < 0, "r"].sum()))
    return {
        "n": n, "wins": wins, "losses": losses,
        "wr_pct": wins / n * 100.0,
        "total_r": float(df["r"].sum()),
        "avg_r": float(df["r"].mean()),
        "pf": (gw / gl) if gl > 0 else np.inf,
        "exits": df["exit"].value_counts().to_dict(),
    }


def bucket_table(df: pd.DataFrame, col: str, bins: list[float] | None = None,
                 labels: list[str] | None = None) -> pd.DataFrame:
    d = df.dropna(subset=[col, "r"]).copy()
    if d.empty:
        return pd.DataFrame()
    if bins is not None:
        d["_bucket"] = pd.cut(pd.to_numeric(d[col], errors="coerce"),
                              bins=bins, labels=labels, include_lowest=True)
    else:
        try:
            d["_bucket"] = pd.qcut(pd.to_numeric(d[col], errors="coerce"),
                                    5, duplicates="drop")
        except Exception:
            d["_bucket"] = np.nan
    d["_bucket"] = d["_bucket"].astype(str)
    g = d.groupby("_bucket", observed=True).agg(
        n=("r", "size"),
        wr_pct=("r", lambda x: (x > 0).mean() * 100.0),
        avg_r=("r", "mean"),
        total_r=("r", "sum"),
        median_r=("r", "median"),
    ).reset_index().rename(columns={"_bucket": "bucket"})
    return g


def evaluate_filter(df: pd.DataFrame, name: str, mask_block: pd.Series,
                    n_perm: int = 5000,
                    seed: int = 20261220) -> dict:
    """Compare baseline (all signals) with a candidate hard-block rule."""
    d = df.copy()
    block = mask_block.reindex(d.index).fillna(False).astype(bool)
    kept = d[~block]
    blocked = d[block]
    base = summarize_baseline(d)
    k = summarize_baseline(kept)
    b = summarize_baseline(blocked)
    kept_avg = k.get("avg_r", np.nan)
    blocked_avg = b.get("avg_r", np.nan)
    obs = abs(kept_avg - blocked_avg) if pd.notna(kept_avg) and pd.notna(blocked_avg) else np.nan
    p_perm = np.nan
    if n_perm > 0 and pd.notna(obs):
        r = pd.to_numeric(d["r"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        mask = block.to_numpy(dtype=bool)
        if mask.any() and (~mask).any():
            rng = np.random.default_rng(seed)
            perms = rng.permuted(np.tile(r, (n_perm, 1)), axis=1)
            diff = perms[:, ~mask].mean(axis=1) - perms[:, mask].mean(axis=1)
            p_perm = (1.0 + float(np.sum(np.abs(diff) >= obs - 1e-12))) \
                / (n_perm + 1.0)
    return {
        "filter": name,
        "blocked": int(block.sum()),
        "kept": int(k.get("n", 0)),
        "base_n": int(base.get("n", 0)),
        "base_total_r": base.get("total_r", np.nan),
        "blocked_total_r": b.get("total_r", np.nan),
        "kept_total_r": k.get("total_r", np.nan),
        "delta_r": (k.get("total_r", np.nan) - base.get("total_r", np.nan)
                    if k.get("n", 0) > 0 else np.nan),
        "base_avg_r": base.get("avg_r", np.nan),
        "blocked_avg_r": blocked_avg,
        "kept_avg_r": kept_avg,
        "delta_avg_r": (kept_avg - base.get("avg_r", np.nan)
                        if pd.notna(kept_avg) else np.nan),
        "base_wr_pct": base.get("wr_pct", np.nan),
        "blocked_wr_pct": b.get("wr_pct", np.nan),
        "kept_wr_pct": k.get("wr_pct", np.nan),
        "kept_pf": k.get("pf", np.nan),
        "p_perm_block_vs_kept": p_perm,
    }


def evaluate_all(df: pd.DataFrame, label: str,
                 summary_rows: list[dict] | None = None,
                 n_perm: int = 5000) -> tuple[list[dict], list[dict], list[dict]]:
    """Evaluate every soft feature on one dataset (index or pooled)."""
    results: list[dict] = []
    window: list[dict] = []

    def _bucket(name: str, col: str, bins=None, labels=None):
        g = bucket_table(df, col, bins=bins, labels=labels)
        if g.empty:
            return
        print(f"\n  [{name}] buckets on {col} ({label}):")
        print(g.to_string(index=False, formatters={
            "wr_pct": lambda v: f"{v:5.1f}%",
            "avg_r": lambda v: f"{v:+.3f}",
            "total_r": lambda v: f"{v:+.2f}",
            "median_r": lambda v: f"{v:+.3f}",
        }))
        for _, r in g.iterrows():
            window.append({"section": name, "bucket": str(r["bucket"]),
                           "n": int(r["n"]), "wr_pct": float(r["wr_pct"]),
                           "avg_r": float(r["avg_r"]),
                           "total_r": float(r["total_r"]),
                           "median_r": float(r["median_r"])})

    # Baseline
    b = summarize_baseline(df)
    print(f"\n===== {label} 1-YEAR SOFT-FEATURE BACKTEST ({b.get('n')} signals) =====")
    print(f"  Trades {b.get('n')} | Wins {b.get('wins')} | Losses {b.get('losses')} | "
          f"WR {b.get('wr_pct', 0):.1f}% | TotalR {b.get('total_r', 0):+.2f} | "
          f"AvgR {b.get('avg_r', 0):+.3f} | PF {b.get('pf', 0):.2f}")
    print(f"  Exits: {b.get('exits')}")
    if summary_rows is not None:
        summary_rows.append({"index": label, "section": "baseline", "feature": "all",
                             "n": b.get("n"), "wr_pct": b.get("wr_pct"),
                             "avg_r": b.get("avg_r"), "total_r": b.get("total_r"),
                             "pf": b.get("pf")})

    # Practice 1: sector contribution & heavyweight decomposition
    _bucket("P1 heavyweight", "rest_aligned_pp",
            bins=[-100, -0.0001, 0.0001, 100],
            labels=["rest against side", "rest flat", "rest with side"])
    _bucket("P1 top5", "top5_aligned_pp",
            bins=[-100, -0.0001, 0.0001, 100],
            labels=["top5 against side", "top5 flat", "top5 with side"])
    _bucket("P1 sector breadth", "sector_breadth_aligned_pct",
            bins=[0, 40, 50, 60, 101])
    _bucket("P1 sector dispersion", "sector_dispersion")

    # Practice 2: breadth divergence flag
    d2 = df.copy()
    d2["_div_group"] = np.where(
        d2["breadth_divergence"].isin(["index_up_breadth_weak",
                                       "index_down_breadth_strong"]),
        "divergence", "aligned/flat")
    g2 = d2.groupby("_div_group").agg(
        n=("r", "size"), wr=("r", lambda x: (x > 0).mean() * 100.0),
        avg_r=("r", "mean"), total_r=("r", "sum"),
        median_r=("r", "median")).reset_index()
    print(f"\n  [P2 breadth divergence] {label}:")
    print(g2.to_string(index=False))
    for _, r in g2.iterrows():
        window.append({"section": "P2 divergence", "bucket": str(r["_div_group"]),
                       "n": int(r["n"]), "wr_pct": r["wr"],
                       "avg_r": r["avg_r"], "total_r": r["total_r"],
                       "median_r": r["median_r"]})

    # Practice 3: EW vs FF breadth
    _bucket("P3 EW breadth", "breadth_aligned_pct",
            bins=[0, 30, 40, 50, 60, 70, 101])
    _bucket("P3 FF breadth", "ff_breadth_aligned_pct",
            bins=[0, 30, 40, 50, 60, 70, 101])
    _bucket("P3 EW-FF gap", "breadth_gap_pct",
            bins=[-100, -10, -0.0001, 0.0001, 10, 100],
            labels=["FF<EW >=10", "FF<EW <10", "equal", "FF>EW <10", "FF>EW >=10"])

    # Practice 4: smoothed breadth
    _bucket("P4 smoothed MA3", "breadth_ma3_aligned_pct",
            bins=[0, 40, 50, 60, 101])
    _bucket("P4 smoothed MA5", "breadth_ma5_aligned_pct",
            bins=[0, 40, 50, 60, 101])

    # Practice 5: ex-top5 breadth
    _bucket("P5 ex-top5 breadth", "breadth_ex_top5_aligned_pct",
            bins=[0, 30, 40, 50, 60, 70, 101])
    _bucket("P5 ex-top5 FF move", "ff_move_ex_top5_pct")

    # Practice 6: global (Asia-led vs main)
    _bucket("P6 Asia aligned", "global_asia_aligned", bins=[-10, -0.0001, 0.0001, 10],
            labels=["against trade", "flat", "with trade"])
    _bucket("P6 main aligned", "global_main_aligned", bins=[-10, -0.0001, 0.0001, 10],
            labels=["against trade", "flat", "with trade"])
    for col, lab in (("global_asia_bias", "asia"), ("global_main_bias", "main")):
        if col in df.columns:
            tmp = df.copy()
            tmp["_side_bias"] = np.where(
                tmp["side"] > 0, "LONG", "SHORT") + "_" + tmp[col].astype(str)
            g = tmp.groupby("_side_bias").agg(
                n=("r", "size"), wr=("r", lambda x: (x > 0).mean() * 100.0),
                avg_r=("r", "mean"), total_r=("r", "sum"),
                median_r=("r", "median")).reset_index()
            print(f"\n  [P6 global {lab} bias by side] {label}:")
            print(g.to_string(index=False))
            for _, r in g.iterrows():
                window.append({"section": f"P6 global {lab}",
                               "bucket": str(r["_side_bias"]), "n": int(r["n"]),
                               "wr_pct": r["wr"], "avg_r": r["avg_r"],
                               "total_r": r["total_r"], "median_r": r["median_r"]})

    # Practice 7: FII/DII + options (unavailable -> VIX proxy buckets)
    print(f"\n  [P7 flows/options] {label}: historical FII/DII flows and option "
          f"OI/PCR/GEX are not available in cached data -> N/A (remain soft). "
          f"India VIX proxy buckets:")
    _bucket("P7 India VIX", "india_vix_close")
    _bucket("P7 VIX 5d chg", "india_vix_chg_5d")

    # Practice 8: A-D line / McClellan
    _bucket("P8 McClellan aligned", "mcclellan_aligned")
    _bucket("P8 AD slope aligned", "ad_slope_aligned")

    # Practice 9: NH/NL / 200DMA
    _bucket("P9 NH-NL aligned", "nh_nl_aligned")
    _bucket("P9 % above 200DMA aligned", "pct_above_200_aligned",
            bins=[0, 40, 50, 60, 101])

    # Practice 10: expiry / rebalance
    for col, name in (("is_expiry_day", "weekly expiry day"),
                      ("is_monthly_expiry", "monthly expiry day"),
                      ("rebalance_window", "rebalance window")):
        tmp = df.copy()
        tmp["_flag"] = tmp[col].fillna(False).astype(bool).map(
            {True: "yes", False: "no"})
        g = tmp.groupby("_flag").agg(
            n=("r", "size"), wr=("r", lambda x: (x > 0).mean() * 100.0),
            avg_r=("r", "mean"), total_r=("r", "sum"),
            median_r=("r", "median")).reset_index()
        print(f"\n  [P10 {name}] {label}:")
        print(g.to_string(index=False))
        for _, r in g.iterrows():
            window.append({"section": f"P10 {name}", "bucket": str(r["_flag"]),
                           "n": int(r["n"]), "wr_pct": r["wr"],
                           "avg_r": r["avg_r"], "total_r": r["total_r"],
                           "median_r": r["median_r"]})
    _bucket("P10 days to expiry", "days_to_expiry")

    # P11: constituent 15m mother-candle breakouts (covered window only).
    for col, name in (
            ("const_breakout_aligned_count", "P11 const breakout aligned"),
            ("const_breakout_net", "P11 const breakout net")):
        if col in df.columns:
            _bucket(name, col, bins=[-1000, -0.5, 0.5, 1.5, 3.5, 1000],
                    labels=["negative", "0", "1", "2-3", "4+"])

    # P12: relative-value / insurance / whiplash proxies (log-only).
    print(f"\n  [P12 relative-value/hedge/whiplash] {label}: option OI/PCR/GEX, "
          f"option-flow bias, real option premiums/greeks and FII/DII flows are "
          f"UNAVAILABLE in backtest data -> labelled N/A; reporting basis, "
          f"dispersion, VIX/spot BS insurance-cost and whiplash proxies only.")
    _bucket("P12 basis pp (index day move - FF basket move)", "basis_pp",
            bins=[-100, -0.5, -0.25, -0.0001, 0.0001, 0.25, 0.5, 100],
            labels=["<=-0.5", "-0.5..-0.25", "-0.25..0", "0", "0..0.25",
                    "0.25..0.5", ">=0.5"])
    _bucket("P12 constituent dispersion pct", "dispersion_pct")
    _bucket("P12 hedge cost proxy pct", "hedge_cost_proxy_pct")
    _bucket("P12 hedge cost vs expected move", "hedge_cost_aligned_vs_expected")
    _bucket("P12 whiplash proxy score", "whiplash_proxy_score")
    for col, name in (("basis_direction", "basis direction"),
                      ("whiplash_proxy_level", "whiplash proxy level")):
        if col in df.columns:
            tmp = df.dropna(subset=[col, "r"])
            if not tmp.empty:
                g12 = tmp.groupby(col).agg(
                    n=("r", "size"), wr=("r", lambda x: (x > 0).mean() * 100.0),
                    avg_r=("r", "mean"), total_r=("r", "sum"),
                    median_r=("r", "median")).reset_index()
                print(f"\n  [P12 {name}] {label}:")
                print(g12.to_string(index=False))
                for _, r in g12.iterrows():
                    window.append({"section": f"P12 {name}",
                                   "bucket": str(r[col]), "n": int(r["n"]),
                                   "wr_pct": r["wr"], "avg_r": r["avg_r"],
                                   "total_r": r["total_r"],
                                   "median_r": r["median_r"]})

    # Correlation table
    feature_cols = [
        "breadth_up_pct", "ff_breadth_pct", "breadth_gap_pct",
        "breadth_ex_top5_pct", "ff_move_ex_top5_pct", "ff_move_pct",
        "top5_impact_pp", "rest_impact_pp", "breadth_ma3", "breadth_ma5",
        "ff_breadth_ma3", "sector_breadth_pct", "sector_dispersion",
        "top_sector_impact_pp", "index_day_chg_pct",
        "breadth_aligned_pct", "ff_breadth_aligned_pct",
        "breadth_ex_top5_aligned_pct", "breadth_ma3_aligned_pct",
        "breadth_ma5_aligned_pct", "top5_aligned_pp", "rest_aligned_pp",
        "ff_move_aligned_pct", "sector_breadth_aligned_pct",
        "top_sector_aligned_pp",
        "daily_ad_slope_5d", "daily_mcclellan_osc", "daily_nh_nl_net",
        "daily_pct_above_200dma", "mcclellan_aligned", "ad_slope_aligned",
        "nh_nl_aligned", "pct_above_200_aligned",
        "global_main_move_pct", "global_main_aligned",
        "global_asia_move_pct", "global_asia_aligned",
        "india_vix_close", "india_vix_chg_5d",
        "days_to_expiry", "days_to_monthly_expiry",
        "const_breakout_long_count", "const_breakout_short_count",
        "const_breakout_net", "const_breakout_aligned_count",
        "const_breakout_against_count",
        "dispersion_pct", "basis_pp", "basis_alert",
        "hedge_cost_proxy_pct", "hedge_cost_aligned_vs_expected",
        "put_hedge_cost_proxy_pct", "call_hedge_cost_proxy_pct",
        "whiplash_proxy_score",
    ]
    corr_rows = []
    for c in feature_cols:
        if c not in df.columns:
            continue
        rho, pval, n = _spearman_test(df[c], df["r"], n_perm=n_perm)
        corr_rows.append({"feature": c, "n": n, "spearman_rho": rho,
                          "p_value": pval})
    corr = pd.DataFrame(corr_rows)
    corr["_abs"] = corr["spearman_rho"].abs()
    corr = corr.sort_values("_abs", ascending=False).drop(columns="_abs")
    print(f"\n  RANK CORRELATION with trade R ({label}, top 20 by |rho|; "
          f"permutations={n_perm}):")
    print(corr.head(20).to_string(index=False, formatters={
        "spearman_rho": lambda v: f"{v:+.3f}" if pd.notna(v) else "n/a",
        "p_value": lambda v: f"{v:.3f}" if pd.notna(v) else "n/a"}))
    for _, r in corr.iterrows():
        results.append({"index": label, "feature": r["feature"],
                        "n": int(r["n"]), "spearman_rho": r["spearman_rho"],
                        "p_value": r["p_value"]})

    # Candidate soft -> hard filter simulation
    candidates = [
        ("expE_default_combined (global_main|breadth<50|FF<0)",
         df["expE_would_block"]),
        ("global_main_conflict", df["global_main_conflict"]),
        ("global_asia_conflict", df["global_asia_conflict"]),
        ("breadth_aligned < 50", df["breadth_aligned_pct"] < 50.0),
        ("breadth_aligned < 40", df["breadth_aligned_pct"] < 40.0),
        ("FF_breadth_aligned < 50", df["ff_breadth_aligned_pct"] < 50.0),
        ("FF_breadth_aligned < 40", df["ff_breadth_aligned_pct"] < 40.0),
        ("ex_top5_breadth_aligned < 50", df["breadth_ex_top5_aligned_pct"] < 50.0),
        ("smoothed_MA3_aligned < 50", df["breadth_ma3_aligned_pct"] < 50.0),
        ("smoothed_MA5_aligned < 50", df["breadth_ma5_aligned_pct"] < 50.0),
        ("EW/FF breadth divergence >=10pp", df["breadth_weight_divergence"]),
        ("FF_move aligned < 0", df["ff_move_aligned_pct"] < 0.0),
        ("rest (ex-top5) impact aligned < 0", df["rest_aligned_pp"] < 0.0),
        ("top5-only move (rest<0, top5>0)", df["top5_only_move"]),
        ("sector_breadth_aligned < 50", df["sector_breadth_aligned_pct"] < 50.0),
        ("McClellan aligned < 0", df["mcclellan_aligned"] < 0.0),
        ("AD slope aligned < 0", df["ad_slope_aligned"] < 0.0),
        ("NH-NL aligned < 0", df["nh_nl_aligned"] < 0.0),
        ("%>200DMA aligned < 50", df["pct_above_200_aligned"] < 50.0),
        ("India VIX > 75th pct (high vol, per dataset)",
         df["india_vix_close"] > df["india_vix_close"].quantile(0.75)),
        ("enforce monthly expiry-day block", df["is_monthly_expiry"]),
        ("enforce weekly expiry-day block", df["is_expiry_day"]),
        ("block rebalance window", df["rebalance_window"]),
        ("basis stretch >=0.25pp (proxy)", df["basis_alert"]),
        ("constituent dispersion >=2.5% (proxy)",
         df["dispersion_pct"] >= HEDGE_BASIS_RISK_DISPERSION_PCT),
        ("whiplash proxy HIGH (proxy)",
         df["whiplash_proxy_level"] == "HIGH"),
    ]
    filt_rows = [evaluate_filter(df, name, mask, n_perm=n_perm)
                 for name, mask in candidates]
    filt = pd.DataFrame(filt_rows).sort_values("delta_r", ascending=False)
    show_cols = ["filter", "blocked", "kept", "blocked_avg_r", "base_avg_r",
                 "kept_avg_r", "delta_r", "base_wr_pct", "kept_wr_pct",
                 "kept_pf", "p_perm_block_vs_kept"]
    print(f"\n  CANDIDATE HARD-FILTER SIMULATION ({label}; baseline "
          f"n={b.get('n')} totalR={b.get('total_r', 0):+.2f}, sorted by deltaR):")
    print(filt[show_cols].to_string(index=False, formatters={
        "blocked_avg_r": lambda v: f"{v:+.3f}" if pd.notna(v) else "n/a",
        "base_avg_r": lambda v: f"{v:+.3f}",
        "kept_avg_r": lambda v: f"{v:+.3f}" if pd.notna(v) else "n/a",
        "delta_r": lambda v: f"{v:+.2f}" if pd.notna(v) else "n/a",
        "base_wr_pct": lambda v: f"{v:5.1f}%",
        "kept_wr_pct": lambda v: f"{v:5.1f}%" if pd.notna(v) else "n/a",
        "kept_pf": lambda v: f"{v:5.2f}" if pd.notna(v) and math.isfinite(v) else "n/a",
        "p_perm_block_vs_kept": lambda v: f"{v:.3f}" if pd.notna(v) else "n/a",
    }))
    return results, filt_rows, window


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", choices=["NIFTY", "BANKNIFTY", "both"], default="both")
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=DEFAULT_END)
    ap.add_argument("--leverage", type=float, default=LEVERAGE)
    ap.add_argument("--stop", type=float, default=EXP_E_SL_PCT)
    ap.add_argument("--target", type=float, default=TARGET_PCT)
    ap.add_argument("--scale", type=float, default=SCALE_PCT)
    ap.add_argument("--scale-ratio", type=float, default=SCALE_RATIO)
    ap.add_argument("--refresh-global", action="store_true")
    ap.add_argument("--permutations", type=int, default=5000,
                    help="permutations for Spearman/filter p-values (0 disables)")
    ap.add_argument("--log-file", default=str(BASE_DIR / "backtest_soft_1y.log"))
    ap.add_argument("--out-signals", default=str(BASE_DIR / "backtest_soft_1y_signals.csv"))
    ap.add_argument("--out-summary", default=str(BASE_DIR / "backtest_soft_1y_summary.csv"))
    ap.add_argument("--out-filters", default=str(BASE_DIR / "backtest_soft_1y_filters.csv"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    out_stream = sys.stdout
    logf = None
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(log_path, "a", encoding="utf-8")
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logf.write(f"\n{'=' * 100}\n[{stamp}] backtest_soft_1y.py args={vars(args)}\n"
                   f"{'=' * 100}\n")
        logf.flush()

        class _Tee:
            def write(self, data):
                out_stream.write(data)
                logf.write(data)
                return len(data)
            def flush(self):
                out_stream.flush()
                logf.flush()
        sys.stdout = _Tee()

    try:
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)
        indices = ["NIFTY", "BANKNIFTY"] if args.index == "both" else [args.index]

        global_daily = load_global_daily(refresh=args.refresh_global)
        if global_daily.empty:
            print("WARNING: global daily data unavailable; global features N/A (fail-open).")

        frames: list[pd.DataFrame] = []
        all_signal_dates: set[pd.Timestamp] = set()
        for index in indices:
            idx_df = load_index_hourly(index)
            idx_df = compute_indicators(idx_df)
            high, low, close = idx_df["High"], idx_df["Low"], idx_df["Close"]
            up = high.diff(); down = -low.diff()
            plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=idx_df.index)
            minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=idx_df.index)
            tr = pd.concat([high - low, (high - close.shift()).abs(),
                            (low - close.shift()).abs()], axis=1).max(axis=1)
            atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
            pdi = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
            mdi = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
            dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
            idx_df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
            sig = generate_signals(idx_df).dropna(subset=["datetime"])
            sig["datetime"] = pd.to_datetime(sig["datetime"])
            sig = sig[(sig["datetime"].dt.date >= start) &
                      (sig["datetime"].dt.date <= end)]
            for ts in sig["datetime"]:
                all_signal_dates.add(pd.Timestamp(ts).normalize())
        global_features = build_global_features(global_daily,
                                                sorted(all_signal_dates))

        for index in indices:
            res = build_signal_table(
                index, start, end, args.leverage, args.stop, args.target,
                args.scale, args.scale_ratio, global_features)
            if res.empty:
                print(f"{index}: no signals in {start}..{end}")
                continue
            frames.append(res)
            print(f"\n{index}: signals={len(res)}  dates="
                  f"{res['date'].min()}..{res['date'].max()}")

        if not frames:
            print("No signals to evaluate.")
            return
        pooled = pd.concat(frames, ignore_index=True)

        summary_rows: list[dict] = []
        corr_rows_all: list[dict] = []
        filter_rows_all: list[dict] = []
        bucket_rows_all: list[dict] = []

        for index in indices:
            df = pooled[pooled["index"] == index].copy()
            if df.empty:
                continue
            corr, filt, bucket = evaluate_all(
                df, index, summary_rows, n_perm=args.permutations)
            corr_rows_all.extend(corr)
            for fr in filt:
                fr["index"] = index
            filter_rows_all.extend(filt)
            for b in bucket:
                b["index"] = index
                bucket_rows_all.append(b)

        corr, filt, bucket = evaluate_all(
            pooled, "POOLED", summary_rows, n_perm=args.permutations)
        corr_rows_all.extend(corr)
        for fr in filt:
            fr["index"] = "POOLED"
        filter_rows_all.extend(filt)
        for b in bucket:
            b["index"] = "POOLED"
            bucket_rows_all.append(b)

        # Save detailed signal table with all soft features.
        if args.out_signals:
            p = Path(args.out_signals)
            p.parent.mkdir(parents=True, exist_ok=True)
            pooled.to_csv(p, index=False)
            print(f"\nSaved signal-level table: {p} ({len(pooled)} rows)")

        # Save summary tables (baseline + all correlations + all buckets).
        if args.out_summary:
            p = Path(args.out_summary)
            rows = []
            for r in summary_rows:
                rows.append({
                    "index": r["index"], "type": "baseline",
                    "feature": r["feature"], "n": r["n"],
                    "spearman_rho": np.nan, "p_value": np.nan,
                    "bucket": "", "wr_pct": r["wr_pct"],
                    "avg_r": r["avg_r"], "total_r": r["total_r"],
                    "median_r": np.nan, "pf": r["pf"],
                })
            for r in corr_rows_all:
                rows.append({
                    "index": r["index"], "type": "correlation",
                    "feature": r["feature"], "n": r["n"],
                    "spearman_rho": r["spearman_rho"],
                    "p_value": r["p_value"],
                    "bucket": "", "wr_pct": np.nan, "avg_r": np.nan,
                    "total_r": np.nan, "median_r": np.nan, "pf": np.nan,
                })
            for b in bucket_rows_all:
                rows.append({
                    "index": b["index"], "type": "bucket",
                    "feature": b["section"], "n": b["n"],
                    "spearman_rho": np.nan, "p_value": np.nan,
                    "bucket": b["bucket"], "wr_pct": b["wr_pct"],
                    "avg_r": b["avg_r"], "total_r": b["total_r"],
                    "median_r": b.get("median_r", np.nan), "pf": np.nan,
                })
            pd.DataFrame(rows).to_csv(p, index=False)
            print(f"Saved summary table: {p}")

        if args.out_filters:
            p = Path(args.out_filters)
            pd.DataFrame(filter_rows_all).to_csv(p, index=False)
            print(f"Saved filter simulation table: {p}")

        print("\nDONE.")
    finally:
        sys.stdout = out_stream
        if logf is not None:
            logf.close()


if __name__ == "__main__":
    main()
