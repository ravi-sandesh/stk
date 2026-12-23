#!/usr/bin/env python3
"""Live, log-only constituent breadth / impact snapshot for NIFTY/BANKNIFTY.

Uses the free-float weights cached by constituent_analysis.py
(.cache/constituents/ff_weights_*.csv) and fetches the latest quote for every
constituent from the bot's existing Kite Connect session in a single
market-quote request (59 NSE instruments). For each index it reports:

  * breadth up       - % of priced constituents trading above previous close
  * FF-wtd impact    - sum(weight * change_pct), the free-float-weighted
                       contribution of constituents to the index move (% pts)
  * top + / top -    - largest positive / negative contributors by
                       impact = weight * change_pct (percentage points)

This is observational only: the live bot logs the lines on a 5-minute
cadence and never gates entries/exits on them. All network/parse problems
fail open (return no snapshot) so the trading loop is unaffected.

Usage:
    python constituent_impact.py                 # print one snapshot
    python constituent_impact.py --top 5
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / ".cache" / "constituents"
DAILY_CACHE_DIRS = (
    BASE_DIR / ".cache" / "breadth_2y",
    BASE_DIR / ".cache" / "constituents",
)
ENV_FILE = BASE_DIR / ".env"
TOKEN_FILE = BASE_DIR / "access_token.txt"
IST = ZoneInfo("Asia/Kolkata")

INDEX_WEIGHT_FILES = {
    "NIFTY": "ff_weights_nifty.csv",
    "BANKNIFTY": "ff_weights_banknifty.csv",
}
INDEX_META_FILES = {
    "NIFTY": "constituents_nifty.csv",
    "BANKNIFTY": "constituents_banknifty.csv",
}

DEFAULT_TOP = 3
QUOTE_TIMEOUT_SECONDS = 10.0
BREADTH_WEIGHT_DIVERGENCE_PCT = 10.0
NEW_HIGH_LOW_WINDOW_DAYS = 252

_DAILY_PANEL_CACHE: dict[tuple, Optional[pd.DataFrame]] = {}
_DAILY_REGIME_CACHE: dict[tuple, Optional[dict]] = {}


def load_weights(index: str, weights_dir: Path = WEIGHTS_DIR) -> pd.DataFrame:
    """Load cached free-float weights for one index (symbol, weight)."""
    filename = INDEX_WEIGHT_FILES.get(index.upper())
    if filename is None:
        raise KeyError(f"no constituent weights defined for index {index!r}")
    path = Path(weights_dir) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing; run constituent_analysis.py once to build it")
    df = pd.read_csv(path)
    missing = {"symbol", "weight"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    df = df[["symbol", "weight"]].copy()
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df = df.dropna(subset=["symbol", "weight"])
    return df.reset_index(drop=True)


def load_industries(index: str,
                    meta_dir: Path = WEIGHTS_DIR) -> dict[str, str]:
    """Load symbol -> industry mapping from cached NSE constituent metadata."""
    filename = INDEX_META_FILES.get(str(index).upper())
    if not filename:
        return {}
    path = Path(meta_dir) / filename
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
    except Exception:
        return {}
    cols = {str(c).strip().lower(): c for c in df.columns}
    sym_col = cols.get("symbol")
    ind_col = cols.get("industry") or cols.get("sector")
    if not sym_col or not ind_col:
        return {}
    out: dict[str, str] = {}
    for sym, ind in zip(df[sym_col], df[ind_col]):
        sym_s = str(sym).strip()
        if not sym_s or sym_s.lower() == "nan":
            continue
        ind_s = str(ind).strip() if ind is not None else ""
        if not ind_s or ind_s.lower() == "nan":
            ind_s = "Unknown"
        out[sym_s] = ind_s
    return out


def _read_daily_pivot(path: Path) -> Optional[pd.DataFrame]:
    """Read a daily constituent CSV of any supported schema into date x symbol."""
    try:
        header = pd.read_csv(path, nrows=0)
    except Exception:
        return None
    cols = {str(c).strip().lower(): c for c in header.columns}
    sym_col = cols.get("symbol")
    close_col = cols.get("close") or cols.get("adj close")
    ts_col = cols.get("ts") or cols.get("datetime") or cols.get("date")
    if not sym_col or not close_col or not ts_col:
        return None
    try:
        df = pd.read_csv(path, usecols=[ts_col, close_col, sym_col])
    except Exception:
        return None
    df = df.rename(columns={ts_col: "ts", close_col: "close", sym_col: "symbol"})
    ts = pd.to_datetime(df["ts"], errors="coerce", utc=True)
    df["date"] = ts.dt.tz_convert(IST).dt.date
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df.dropna(subset=["date", "close", "symbol"])
    if df.empty:
        return None
    panel = df.pivot_table(index="date", columns="symbol",
                           values="close", aggfunc="last").sort_index()
    return panel if not panel.empty else None


def load_daily_panel(symbols: Iterable[str],
                     cache_dirs: Iterable[Path] = DAILY_CACHE_DIRS
                     ) -> Optional[pd.DataFrame]:
    """Load the best cached daily close panel covering the given symbols.

    Prefers the candidate file with the largest symbol overlap, then the most
    recent/longest history. Read-only and fail-open; returns None if no usable
    daily cache is found.
    """
    wanted = {str(s).strip() for s in symbols if str(s).strip()}
    if not wanted:
        return None
    key = tuple(sorted(wanted))
    if key in _DAILY_PANEL_CACHE:
        return _DAILY_PANEL_CACHE[key]
    best_panel = None
    best_score = (-1, -1, -1)
    for directory in cache_dirs:
        directory = Path(directory)
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*daily*.csv")):
            # Cheap overlap check on the symbol column before loading prices.
            try:
                header = pd.read_csv(path, nrows=0)
                hcols = {str(c).strip().lower(): c for c in header.columns}
                sym_col = hcols.get("symbol")
                if sym_col:
                    syms = pd.read_csv(path, usecols=[sym_col],
                                       dtype=str)[sym_col].dropna()
                    syms = {str(s).strip() for s in syms.unique()}
                    if not (syms & wanted):
                        continue
            except Exception:
                continue
            panel = _read_daily_pivot(path)
            if panel is None or panel.empty:
                continue
            keep = [c for c in panel.columns if c in wanted]
            if not keep:
                continue
            sub = panel[keep].dropna(how="all")
            if sub.empty:
                continue
            score = (len(keep), str(sub.index.max()), len(sub))
            if score > best_score:
                best_score = score
                best_panel = sub
    _DAILY_PANEL_CACHE[key] = best_panel
    return best_panel


def compute_daily_regime(index: str, weights: pd.DataFrame,
                         cache_dirs: Iterable[Path] = DAILY_CACHE_DIRS
                         ) -> Optional[dict]:
    """Daily A-D line, McClellan oscillator and 52-week new highs/lows.

    Computed from the cached daily constituent closes (last available session).
    This is slow-moving, log-only regime context, not an intraday entry signal.
    """
    if weights is None or weights.empty:
        return None
    symbols = sorted({str(s).strip() for s in weights["symbol"]})
    key = (str(index).upper(), tuple(symbols))
    panel = load_daily_panel(symbols, cache_dirs=cache_dirs)
    if panel is None or panel.empty:
        return None
    last_date = panel.index[-1]
    cache_key = key + (str(last_date), len(panel.index))
    if cache_key in _DAILY_REGIME_CACHE:
        return _DAILY_REGIME_CACHE[cache_key]
    panel = panel.sort_index()
    diffs = panel.diff()
    net = ((diffs > 0).sum(axis=1) - (diffs < 0).sum(axis=1)).fillna(0.0)
    adv_series = (diffs > 0).sum(axis=1)
    dec_series = (diffs < 0).sum(axis=1)
    ad_line = net.cumsum()
    ema19 = net.ewm(span=19, adjust=False).mean()
    ema39 = net.ewm(span=39, adjust=False).mean()
    mcclellan = ema19 - ema39
    mcclellan_sum = mcclellan.cumsum()

    latest_diff = diffs.iloc[-1]
    advances = int((latest_diff > 0).sum())
    declines = int((latest_diff < 0).sum())
    unchanged = int((latest_diff == 0).sum())

    new_highs = new_lows = None
    pct_above_200dma = None
    if len(panel) >= 60:
        window = min(NEW_HIGH_LOW_WINDOW_DAYS, len(panel))
        min_periods = min(60, window)
        roll_max = panel.rolling(window=window, min_periods=min_periods).max()
        roll_min = panel.rolling(window=window, min_periods=min_periods).min()
        latest = panel.iloc[-1]
        hi_ref = roll_max.iloc[-1]
        lo_ref = roll_min.iloc[-1]
        valid_hi = latest.notna() & hi_ref.notna()
        valid_lo = latest.notna() & lo_ref.notna()
        new_highs = int(((latest >= hi_ref) & valid_hi).sum())
        new_lows = int(((latest <= lo_ref) & valid_lo).sum())
        ma_len = min(200, max(20, len(panel) // 2))
        ma = panel.rolling(window=ma_len, min_periods=ma_len).mean().iloc[-1]
        valid_ma = latest.notna() & ma.notna()
        if int(valid_ma.sum()) > 0:
            pct_above_200dma = (float((latest > ma)[valid_ma].sum())
                                / float(valid_ma.sum()) * 100.0)

    result = {
        "asof": str(last_date),
        "n_symbols": int(panel.shape[1]),
        "days": int(len(panel.index)),
        "advances": advances,
        "declines": declines,
        "unchanged": unchanged,
        "net_advances": advances - declines,
        "ad_line": float(ad_line.iloc[-1]),
        "mcclellan_osc": float(mcclellan.iloc[-1]),
        "mcclellan_sum": float(mcclellan_sum.iloc[-1]),
        "new_highs_52w": new_highs,
        "new_lows_52w": new_lows,
        "pct_above_200dma": pct_above_200dma,
    }
    _DAILY_REGIME_CACHE[cache_key] = result
    return result


def _positive_float(value) -> Optional[float]:
    """Return value as a finite positive float, or None."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    return num


def _format_asof(value) -> str:
    """Format a Kite timestamp (datetime or string) as YYYY-MM-DD HH:MM IST."""
    if value is None:
        return ""
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return ""
    if pd.isna(ts):
        return ""
    if ts.tzinfo is not None:
        ts = ts.tz_convert(IST).tz_localize(None)
    return ts.strftime("%Y-%m-%d %H:%M")


def fetch_latest_changes(kite, symbols: Iterable[str]) -> pd.DataFrame:
    """Fetch latest price / previous close for NSE symbols via Kite quote.

    `kite` is an authenticated KiteConnect client (or a compatible object with
    a `quote(keys)` method). One quote request covers every symbol; symbols
    missing from the response or without a usable price/previous close are
    skipped. Rows whose last trade is older than the latest session in the
    batch are dropped so stale/suspended names do not distort breadth.
    """
    columns = ["symbol", "price", "prev_close", "chg_pct", "asof"]
    unique = sorted({str(s).strip() for s in symbols if str(s).strip()})
    if not unique or kite is None:
        return pd.DataFrame(columns=columns)
    keys = [f"NSE:{sym}" for sym in unique]
    quotes = kite.quote(keys)
    if not isinstance(quotes, dict) or not quotes:
        return pd.DataFrame(columns=columns)
    rows: list[dict] = []
    for sym, key in zip(unique, keys):
        item = quotes.get(key)
        if isinstance(item, (list, tuple)):
            item = item[0] if item else None
        if not isinstance(item, dict):
            continue
        price = _positive_float(item.get("last_price"))
        ohlc = item.get("ohlc")
        prev_close = (_positive_float(ohlc.get("close"))
                      if isinstance(ohlc, dict) else None)
        if price is None or prev_close is None:
            continue
        asof = (_format_asof(item.get("last_trade_time"))
                or _format_asof(item.get("timestamp")))
        rows.append({
            "symbol": sym,
            "price": price,
            "prev_close": prev_close,
            "chg_pct": (price - prev_close) / prev_close * 100.0,
            "asof": asof,
        })
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty:
        days = df["asof"].str[:10]
        known = days[days != ""]
        if not known.empty:
            latest_day = known.max()
            df = df[(days == latest_day) | (days == "")].reset_index(drop=True)
    return df


def compute_index_impact(index: str, changes: pd.DataFrame,
                         weights: Optional[pd.DataFrame] = None,
                         weights_dir: Path = WEIGHTS_DIR,
                         top: int = DEFAULT_TOP,
                         industries: Optional[dict[str, str]] = None
                         ) -> Optional[dict]:
    """Compute breadth and FF-weighted impact (plus soft decomposition fields)."""
    if weights is None:
        weights = load_weights(index, weights_dir=weights_dir)
    if changes is None or changes.empty:
        return None
    merged = weights.merge(changes, on="symbol", how="inner")
    merged = merged.dropna(subset=["weight", "price", "prev_close", "chg_pct"])
    if merged.empty:
        return None
    merged["symbol"] = merged["symbol"].astype(str)
    merged["impact_pp"] = merged["weight"] * merged["chg_pct"]
    up = int((merged["chg_pct"] > 0).sum())
    n_valid = int(len(merged))
    total_w = float(weights["weight"].sum())
    covered_w = float(merged["weight"].sum())
    # Renormalize the FF-weighted move by the weight actually covered by
    # priced constituents. If only 80% of the index weight has quotes, the
    # raw sum(weight * chg_pct) understates the move; dividing by covered_w
    # restores it to the scale of the full index.
    ff_move_pct = float(merged["impact_pp"].sum() / covered_w) if covered_w > 0 else 0.0
    breadth_pct = up / n_valid * 100.0
    down = int((merged["chg_pct"] < 0).sum())
    flat = int((merged["chg_pct"] == 0).sum())
    chg_vals = merged["chg_pct"].astype(float)
    try:
        disp = float(chg_vals.std(ddof=0)) if n_valid > 1 else 0.0
        dispersion_pct = disp if math.isfinite(disp) else 0.0
    except Exception:
        dispersion_pct = 0.0
    median_chg_pct = float(chg_vals.median())
    avg_abs_chg_pct = float(chg_vals.abs().mean())

    # Equal-weighted vs free-float-weighted breadth (soft observability).
    up_weight = float(merged.loc[merged["chg_pct"] > 0, "weight"].sum())
    ff_breadth_pct = (up_weight / covered_w * 100.0) if covered_w > 0 else 0.0
    breadth_gap_pct = ff_breadth_pct - breadth_pct

    # Heavyweight decomposition: static top-5 FF weights vs the rest.
    ranked = weights.sort_values("weight", ascending=False)
    top5_symbols = [str(s) for s in ranked["symbol"].head(5)]
    top5_weight_total = float(ranked["weight"].head(5).sum())
    in_top5 = merged["symbol"].isin(top5_symbols)
    top5_rows = merged[in_top5]
    rest_rows = merged[~in_top5]
    top5_weight_pct = float(top5_rows["weight"].sum()) * 100.0
    top5_impact_pp = float(top5_rows["impact_pp"].sum())
    rest_impact_pp = float(rest_rows["impact_pp"].sum())
    rest_n = int(len(rest_rows))
    rest_up = int((rest_rows["chg_pct"] > 0).sum()) if rest_n else 0
    breadth_ex_top5_pct = (rest_up / rest_n * 100.0) if rest_n else None
    rest_covered_w = float(rest_rows["weight"].sum())
    ff_move_ex_top5_pct = (
        float(rest_rows["impact_pp"].sum() / rest_covered_w)
        if rest_covered_w > 0 else None)

    # Sector contribution decomposition.
    if industries is None:
        try:
            industries = load_industries(index, meta_dir=weights_dir)
        except Exception:
            industries = {}
    sector_map = {str(k): str(v) for k, v in (industries or {}).items()}
    merged["sector"] = merged["symbol"].map(
        lambda s: sector_map.get(s, "Unknown"))
    sectors: list[dict] = []
    for sector, grp in merged.groupby("sector"):
        sectors.append({
            "sector": str(sector),
            "weight_pct": float(grp["weight"].sum()) * 100.0,
            "impact_pp": float(grp["impact_pp"].sum()),
            "n": int(len(grp)),
            "n_up": int((grp["chg_pct"] > 0).sum()),
        })
    sectors.sort(key=lambda r: abs(r["impact_pp"]), reverse=True)

    asof_vals = ([str(x) for x in merged["asof"].dropna()]
                 if "asof" in merged.columns else [])
    asof = max(asof_vals) if asof_vals else ""
    pos = merged[merged["impact_pp"] > 0].sort_values("impact_pp", ascending=False)
    neg = merged[merged["impact_pp"] < 0].sort_values("impact_pp", ascending=True)

    def _pack(frame: pd.DataFrame) -> list[dict]:
        return [
            {
                "symbol": str(r["symbol"]),
                "impact_pp": float(r["impact_pp"]),
                "weight_pct": float(r["weight"]) * 100.0,
                "chg_pct": float(r["chg_pct"]),
            }
            for _, r in frame.head(top).iterrows()
        ]

    return {
        "index": index.upper(),
        "n": n_valid,
        "n_total": int(len(weights)),
        "weight_coverage": (covered_w / total_w * 100.0) if total_w > 0 else 0.0,
        "breadth_pct": breadth_pct,
        "n_up": up,
        "n_down": down,
        "n_flat": flat,
        "adv_dec_ratio": (up / down) if down > 0 else None,
        "dispersion_pct": dispersion_pct,
        "median_chg_pct": median_chg_pct,
        "avg_abs_chg_pct": avg_abs_chg_pct,
        "ff_move_pct": ff_move_pct,
        "ff_breadth_pct": ff_breadth_pct,
        "breadth_gap_pct": breadth_gap_pct,
        "breadth_weight_divergence": bool(
            abs(breadth_gap_pct) >= BREADTH_WEIGHT_DIVERGENCE_PCT),
        "top5_symbols": top5_symbols,
        "top5_weight_pct": top5_weight_pct,
        "top5_weight_total_pct": top5_weight_total * 100.0,
        "top5_impact_pp": top5_impact_pp,
        "rest_impact_pp": rest_impact_pp,
        "breadth_ex_top5_pct": breadth_ex_top5_pct,
        "ff_move_ex_top5_pct": ff_move_ex_top5_pct,
        "sectors": sectors,
        "top_pos": _pack(pos),
        "top_neg": _pack(neg),
        "asof": asof,
    }


_BARS_CACHE: dict[tuple, pd.DataFrame] = {}
_OHLC_COLS = ["ts", "open", "high", "low", "close", "volume"]


def _empty_breakout(error: str, bars: int = 0) -> dict:
    return {
        "body_ratio": None,
        "mc_breakout": False,
        "direction": "flat",
        "close": None,
        "mc_high": None,
        "mc_low": None,
        "trend": None,
        "bars": int(bars),
        "asof": None,
        "granularity": None,
        "error": error,
    }


def _normalize_ohlc_bars(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Normalize any OHLC schema into sorted ts/open/high/low/close/volume."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=_OHLC_COLS)
    cmap = {str(c).strip().lower(): c for c in df.columns}
    ts_col = cmap.get("ts") or cmap.get("datetime") or cmap.get("date")
    close_col = cmap.get("close")
    if ts_col is None or close_col is None:
        return pd.DataFrame(columns=_OHLC_COLS)
    out = pd.DataFrame()
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert(IST).dt.tz_localize(None)
    out["ts"] = ts
    for col in ("open", "high", "low", "close"):
        src = cmap.get(col) or close_col
        out[col] = pd.to_numeric(df[src], errors="coerce")
    vol_col = cmap.get("volume")
    out["volume"] = (pd.to_numeric(df[vol_col], errors="coerce").fillna(0.0)
                     if vol_col is not None else 0.0)
    out = out.dropna(subset=["ts", "close"])
    out = out.sort_values("ts").drop_duplicates(subset=["ts"], keep="last")
    return out.reset_index(drop=True)


def resample_ohlc_bars(bars: pd.DataFrame,
                       interval_minutes: int = 15) -> pd.DataFrame:
    """Resample OHLCV bars to a fixed intraday interval (left-labelled)."""
    df = _normalize_ohlc_bars(bars)
    if df.empty or not interval_minutes or int(interval_minutes) <= 0:
        return df
    agg = (df.set_index("ts")
             .resample(f"{int(interval_minutes)}min", closed="left", label="left")
             .agg({"open": "first", "high": "max", "low": "min",
                   "close": "last", "volume": "sum"})
             .dropna(subset=["open", "high", "low", "close"]))
    return agg.reset_index()


def compute_breakout_signals(
    bars: Optional[pd.DataFrame],
    *,
    interval_minutes: int = 15,
    resample: bool = False,
) -> pd.DataFrame:
    """Per-bar mother-candle state and breakout flags (matches live rules).

    Mirrors the live index strategy: average body of the prior 8 bars, mother
    candles have body >= 1.5x avg8 and body >= 70% of range, an active MC
    stays valid for 50 bars, and a signal is a fresh close beyond the active
    MC range in the direction of the EMA50 trend with breakout body >= 1x avg8.
    """
    df = (resample_ohlc_bars(bars, interval_minutes) if resample
          else _normalize_ohlc_bars(bars))
    if len(df) < 9:
        return pd.DataFrame()
    body = (df["close"] - df["open"]).abs()
    rng = df["high"] - df["low"]
    avg8 = body.rolling(8).mean().shift(1)
    is_mc = (body >= 1.5 * avg8) & (body >= 0.70 * rng) & (avg8 > 0)
    out = df.copy()
    out["body"] = body
    out["avg_body_8"] = avg8
    out["body_ratio"] = (body / avg8).where(avg8 > 0)
    out["active_mc_high"] = df["high"].where(is_mc).ffill(limit=50)
    out["active_mc_low"] = df["low"].where(is_mc).ffill(limit=50)
    out["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    out["trend"] = (out["close"] > out["ema_50"]).map({True: "UP", False: "DOWN"})
    prev_close = out["close"].shift(1)
    prev_high = out["active_mc_high"].shift(1)
    prev_low = out["active_mc_low"].shift(1)
    body_ok = out["body_ratio"] >= 1.0
    out["long_signal"] = (
        body_ok & out["active_mc_high"].notna() & prev_high.notna()
        & (out["close"] > out["active_mc_high"])
        & (prev_close <= prev_high) & (out["trend"] == "UP"))
    out["short_signal"] = (
        body_ok & out["active_mc_low"].notna() & prev_low.notna()
        & (out["close"] < out["active_mc_low"])
        & (prev_close >= prev_low) & (out["trend"] == "DOWN"))
    return out


def compute_symbol_breakout(
    bars: Optional[pd.DataFrame],
    *,
    interval_minutes: int = 15,
    resample: bool = False,
) -> dict:
    """Mother-candle breakout status at the latest bar for one symbol."""
    df = (resample_ohlc_bars(bars, interval_minutes) if resample
          else _normalize_ohlc_bars(bars))
    if len(df) < 9:
        return _empty_breakout("insufficient_bars", len(df))
    try:
        sig = compute_breakout_signals(df)
        if sig.empty:
            return _empty_breakout("insufficient_bars", len(df))
        last = sig.iloc[-1]
        mc_high = last["active_mc_high"]
        mc_low = last["active_mc_low"]
        body_ratio = last["body_ratio"]
        body_ratio = (float(body_ratio) if pd.notna(body_ratio)
                      and math.isfinite(float(body_ratio)) else None)
        direction = ("LONG" if bool(last["long_signal"]) else
                     "SHORT" if bool(last["short_signal"]) else "flat")
        return {
            "body_ratio": round(body_ratio, 3) if body_ratio is not None else None,
            "mc_breakout": direction != "flat",
            "direction": direction,
            "close": round(float(last["close"]), 2),
            "mc_high": round(float(mc_high), 2) if pd.notna(mc_high) else None,
            "mc_low": round(float(mc_low), 2) if pd.notna(mc_low) else None,
            "trend": str(last["trend"]),
            "bars": int(len(df)),
            "asof": pd.Timestamp(df["ts"].iloc[-1]).strftime("%Y-%m-%d %H:%M"),
            "granularity": None,
            "error": None,
        }
    except Exception as exc:
        return _empty_breakout(str(exc), len(df))


def _load_cache_bars(cache_dir: Path, patterns: tuple[str, ...]) -> pd.DataFrame:
    """Load and cache combined symbol/ts OHLC bars from cache CSV files."""
    cols = ["symbol"] + _OHLC_COLS
    directory = Path(cache_dir)
    try:
        if not directory.exists():
            return pd.DataFrame(columns=cols)
        paths = sorted(p for pat in patterns for p in directory.glob(pat))
        if not paths:
            return pd.DataFrame(columns=cols)
        key = (str(directory), patterns,
               tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size)
                     for p in paths))
    except OSError:
        return pd.DataFrame(columns=cols)
    cached = _BARS_CACHE.get(key)
    if cached is not None:
        return cached

    frames: list[pd.DataFrame] = []
    for path in paths:
        try:
            header = pd.read_csv(path, nrows=0)
            cmap = {str(c).strip().lower(): c for c in header.columns}
            if not {"symbol", "ts", "close"} <= set(cmap):
                continue
            keep = ["symbol", "ts"] + [
                c for c in ("open", "high", "low", "close", "volume")
                if c in cmap]
            raw = pd.read_csv(path, usecols=[cmap[c] for c in keep],
                              low_memory=False)
            raw.columns = keep
            raw["symbol"] = raw["symbol"].astype(str).str.strip()
            ts = pd.to_datetime(raw["ts"], errors="coerce")
            if getattr(ts.dt, "tz", None) is not None:
                ts = ts.dt.tz_convert(IST).dt.tz_localize(None)
            raw["ts"] = ts
            close = pd.to_numeric(raw["close"], errors="coerce")
            raw["close"] = close
            for c in ("open", "high", "low"):
                raw[c] = (pd.to_numeric(raw[c], errors="coerce")
                          if c in raw.columns else close)
            raw["volume"] = (pd.to_numeric(raw["volume"], errors="coerce")
                             .fillna(0.0) if "volume" in raw.columns else 0.0)
            raw = raw.dropna(subset=["ts", "close", "symbol"])
            frames.append(raw[cols])
        except Exception:
            continue
    if frames:
        out = (pd.concat(frames, ignore_index=True)
                 .sort_values(["symbol", "ts"])
                 .drop_duplicates(subset=["symbol", "ts"], keep="last")
                 .reset_index(drop=True))
    else:
        out = pd.DataFrame(columns=cols)
    _BARS_CACHE[key] = out
    return out


def compute_constituent_breakouts(
    symbols: Iterable[str],
    hourly_cache_dir: Path = Path(".cache") / "breadth_2y",
    *,
    bars_by_symbol: Optional[dict[str, pd.DataFrame]] = None,
    intraday_cache_dir: Path = BASE_DIR / ".cache" / "constituents",
    interval_minutes: int = 15,
) -> dict[str, dict]:
    """Mother-candle breakout status per constituent (log-only, soft).

    Uses 15-minute bars (matching the live index candle timeframe). Bars can
    be supplied directly via *bars_by_symbol* (e.g. fetched live from Kite),
    otherwise cached 5-minute constituent bars are resampled to 15 minutes,
    falling back to the legacy hourly cache only when no 5-minute data exists.

    Fail-open: missing data or unparseable bars return an error status for
    that symbol. Never raises to the caller.
    """
    unique = sorted({str(s).strip() for s in symbols if str(s).strip()})
    out: dict[str, dict] = {}
    if not unique:
        return out

    if bars_by_symbol is not None:
        for sym in unique:
            frame = bars_by_symbol.get(sym)
            if frame is None or (isinstance(frame, pd.DataFrame) and frame.empty):
                out[sym] = _empty_breakout("no_data")
                continue
            res = compute_symbol_breakout(frame, interval_minutes=interval_minutes,
                                          resample=False)
            res["granularity"] = f"{interval_minutes}m"
            out[sym] = res
        return out

    intraday = _load_cache_bars(Path(intraday_cache_dir),
                                ("intraday_5m_*.csv",))
    if not intraday.empty:
        intraday = intraday[intraday["symbol"].isin(unique)]
    intra_groups = ({str(sym): grp for sym, grp in intraday.groupby("symbol")}
                    if not intraday.empty else {})
    hourly = _load_cache_bars(Path(hourly_cache_dir), ("cons_*.csv",))
    if not hourly.empty:
        hourly = hourly[hourly["symbol"].isin(unique)]
    hourly_groups = ({str(sym): grp for sym, grp in hourly.groupby("symbol")}
                     if not hourly.empty else {})

    for sym in unique:
        try:
            grp = intra_groups.get(sym)
            if grp is not None and len(grp) >= 9:
                res = compute_symbol_breakout(grp, resample=True,
                                              interval_minutes=interval_minutes)
                res["granularity"] = f"{interval_minutes}m (from 5m cache)"
                out[sym] = res
                continue
            hgrp = hourly_groups.get(sym)
            if hgrp is not None and len(hgrp) >= 9:
                res = compute_symbol_breakout(hgrp)
                res["granularity"] = "60m (legacy cache)"
                out[sym] = res
                continue
            out[sym] = _empty_breakout("no_cache")
        except Exception as exc:
            out[sym] = _empty_breakout(str(exc))
    return out


def fetch_constituent_breakouts(
    kite,
    symbols: Iterable[str],
    *,
    quote_interval: str = "15minute",
    interval_minutes: int = 15,
    lookback_days: int = 5,
    sleep_seconds: float = 0.35,
    now: Optional[datetime] = None,
) -> dict[str, dict]:
    """Fetch 15-minute constituent candles via Kite and evaluate breakouts.

    Resolves instrument tokens with one batched quote call, fetches recent
    historical candles per symbol (paced to stay under Kite's 3 req/s limit),
    and runs the same mother-candle rules as the live index strategy. Log-only
    and fail-open: any network/parse problem returns an error entry or empty
    dict, never raising into the trading loop.
    """
    unique = sorted({str(s).strip() for s in symbols if str(s).strip()})
    if not unique or kite is None:
        return {}
    if not hasattr(kite, "quote") or not hasattr(kite, "historical_data"):
        return {}
    try:
        quotes = kite.quote([f"NSE:{sym}" for sym in unique])
    except Exception as exc:
        logging.debug("Constituent breakout quote failed: %s: %s",
                      type(exc).__name__, exc)
        return {}
    if not isinstance(quotes, dict):
        return {}
    tokens: dict[str, int] = {}
    for sym in unique:
        item = quotes.get(f"NSE:{sym}")
        if isinstance(item, (list, tuple)):
            item = item[0] if item else None
        if not isinstance(item, dict):
            continue
        tok = item.get("instrument_token")
        try:
            if tok is not None:
                tokens[sym] = int(tok)
        except (TypeError, ValueError):
            continue

    end = now or datetime.now(IST).replace(tzinfo=None)
    start = end - timedelta(days=max(1, int(lookback_days)))
    frames: dict[str, pd.DataFrame] = {}
    fetches = 0
    for sym, tok in tokens.items():
        if fetches and sleep_seconds > 0:
            time.sleep(sleep_seconds)
        fetches += 1
        try:
            rows = kite.historical_data(tok, start, end, quote_interval)
            if rows:
                frames[sym] = pd.DataFrame(rows).rename(
                    columns={"date": "ts"})
        except Exception as exc:
            logging.debug("Constituent breakout history failed for %s: %s: %s",
                          sym, type(exc).__name__, exc)

    out = compute_constituent_breakouts(
        unique, bars_by_symbol=frames, interval_minutes=interval_minutes)
    for row in out.values():
        row["granularity"] = quote_interval
    return out


def format_constituent_impact(snap: dict) -> str:
    """Format one index snapshot as a compact main-log line."""
    def legs(rows: list[dict]) -> str:
        if not rows:
            return "none"
        return ", ".join(f"{r['symbol']} {r['impact_pp']:+.2f}pp"
                         for r in rows)

    return (
        f"[CONSTITUENTS] {snap['index']} {snap['n']}/{snap['n_total']} priced "
        f"(w {snap['weight_coverage']:.0f}%) | "
        f"breadth up {snap['breadth_pct']:.1f}% ({snap['n_up']}/{snap['n']}) | "
        f"FF-wtd impact {snap['ff_move_pct']:+.2f}% | "
        f"top +: {legs(snap['top_pos'])} | top -: {legs(snap['top_neg'])} | "
        f"asof {snap['asof']}"
    )


def format_constituent_detail(snap: dict) -> str:
    """Second log line with the softer decomposition / regime fields."""
    parts: list[str] = []
    ff_breadth = snap.get("ff_breadth_pct")
    gap = snap.get("breadth_gap_pct")
    if ff_breadth is not None:
        parts.append(
            f"EW breadth {snap.get('breadth_pct', 0.0):.1f}% vs FF breadth "
            f"{ff_breadth:.1f}% (gap {gap:+.1f}pp)")
    if snap.get("dispersion_pct") is not None:
        parts.append(
            f"dispersion {snap.get('dispersion_pct', 0.0):.2f}% "
            f"(median {snap.get('median_chg_pct', 0.0):+.2f}%)")
    ex_b = snap.get("breadth_ex_top5_pct")
    ex_ff = snap.get("ff_move_ex_top5_pct")
    if ex_b is not None:
        ff_txt = f" / FF {ex_ff:+.2f}%" if ex_ff is not None else ""
        parts.append(f"ex-top5 breadth {ex_b:.1f}%{ff_txt}")
    if snap.get("top5_weight_pct") is not None:
        parts.append(
            f"top5 w {snap.get('top5_weight_pct', 0.0):.1f}% impact "
            f"{snap.get('top5_impact_pp', 0.0):+.2f}pp | rest "
            f"{snap.get('rest_impact_pp', 0.0):+.2f}pp")
    sectors = snap.get("sectors") or []
    if sectors:
        top_secs = sectors[:4]
        parts.append("sectors: " + ", ".join(
            f"{s['sector']} {s['impact_pp']:+.2f}pp/{s['weight_pct']:.0f}%"
            for s in top_secs))
    daily = snap.get("daily_regime")
    if daily:
        nh = daily.get("new_highs_52w")
        nl = daily.get("new_lows_52w")
        nh_txt = f"{nh}/{nl}" if nh is not None and nl is not None else "n/a"
        above = daily.get("pct_above_200dma")
        above_txt = f"{above:.0f}%" if above is not None else "n/a"
        parts.append(
            f"daily asof {daily.get('asof', 'n/a')}: AD "
            f"{daily.get('ad_line', 0.0):+.0f} "
            f"(adv {daily.get('advances', 0)}/dec {daily.get('declines', 0)}) | "
            f"McClellan {daily.get('mcclellan_osc', 0.0):+.1f} | "
            f"NH/NL {nh_txt} | >200dma {above_txt}")
    if not parts:
        return f"[CONSTITUENTS-DETAIL] {snap['index']} | no extra detail"
    return f"[CONSTITUENTS-DETAIL] {snap['index']} | " + " | ".join(parts)


def fetch_constituent_impacts(kite,
                              indices: Iterable[str] = ("NIFTY", "BANKNIFTY"),
                              weights_dir: Path = WEIGHTS_DIR,
                              top: int = DEFAULT_TOP) -> list[dict]:
    """Fetch once via Kite and build snapshots for the requested indices."""
    if kite is None:
        return []
    weights_by_index: dict[str, pd.DataFrame] = {}
    for index in indices:
        idx = str(index).upper()
        try:
            weights_by_index[idx] = load_weights(idx, weights_dir=weights_dir)
        except Exception as exc:
            logging.debug("Constituent weights unavailable for %s: %s", idx, exc)
    if not weights_by_index:
        return []
    symbols = sorted({s for w in weights_by_index.values()
                      for s in w["symbol"].tolist()})
    changes = fetch_latest_changes(kite, symbols)
    if changes.empty:
        return []
    snaps: list[dict] = []
    for idx, weights in weights_by_index.items():
        industries = load_industries(idx, meta_dir=weights_dir)
        snap = compute_index_impact(idx, changes, weights=weights, top=top,
                                    industries=industries)
        if snap is not None:
            try:
                snap["daily_regime"] = compute_daily_regime(idx, weights)
            except Exception as exc:
                logging.debug("Daily regime unavailable for %s: %s", idx, exc)
                snap["daily_regime"] = None
            snaps.append(snap)
    return snaps


def _read_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    """Minimal .env reader for the standalone CLI (no extra dependency)."""
    values: dict[str, str] = {}
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return values
    for raw in lines:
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
        if key:
            values[key] = value
    return values


def _make_kite_client():
    """Build an authenticated KiteConnect client for standalone CLI runs."""
    try:
        from kiteconnect import KiteConnect
    except ImportError as exc:
        raise SystemExit("kiteconnect is not installed; run: "
                         "pip install kiteconnect") from exc
    env = _read_env_file()

    def _cred(name: str) -> str:
        return os.environ.get(name, "").strip() or env.get(name, "").strip()

    api_key = _cred("KITE_API_KEY")
    access_token = _cred("KITE_ACCESS_TOKEN")
    if (not api_key or not access_token) and TOKEN_FILE.exists():
        try:
            raw = TOKEN_FILE.read_text(encoding="utf-8").strip()
            if raw.startswith("{"):
                data = json.loads(raw)
                api_key = api_key or str(data.get("api_key") or "").strip()
                access_token = (access_token
                                or str(data.get("access_token") or "").strip())
            elif raw:
                access_token = access_token or raw
        except (OSError, ValueError):
            pass
    if not api_key or not access_token:
        raise SystemExit("Missing KITE_API_KEY / KITE_ACCESS_TOKEN; run "
                         "python live_kite_api_paper_trading.py --login first.")
    kite = KiteConnect(api_key=api_key)
    kite.timeout = QUOTE_TIMEOUT_SECONDS
    kite.set_access_token(access_token)
    return kite


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", choices=["NIFTY", "BANKNIFTY", "both"],
                    default="both")
    ap.add_argument("--top", type=int, default=DEFAULT_TOP)
    ap.add_argument("--weights-dir", default=str(WEIGHTS_DIR))
    args = ap.parse_args()
    indices = ["NIFTY", "BANKNIFTY"] if args.index == "both" else [args.index]
    kite = _make_kite_client()
    try:
        snaps = fetch_constituent_impacts(
            kite, indices, weights_dir=Path(args.weights_dir), top=args.top)
    except Exception as exc:
        raise SystemExit(f"Kite quote failed: {type(exc).__name__}: {exc}")
    if not snaps:
        raise SystemExit("No constituent impact snapshots available.")
    for snap in snaps:
        print(format_constituent_impact(snap))
        print(format_constituent_detail(snap))


if __name__ == "__main__":
    main()
