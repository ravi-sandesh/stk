#!/usr/bin/env python3
"""
2-YEAR BACKREST of the free-float-weighted breadth hypothesis.

Uses Yahoo 1-hour data (the longest intraday window Yahoo allows, ~730 days)
for NIFTY 50 / BANKNIFTY and their constituents. Generates mother-candle
breakout signals on the index, computes equal-weight AND free-float-weighted
constituent breadth at entry, and measures whether breadth predicts the trade
outcome.

This is a PROXY backtest: no historical options premium exists, so the option
premium move is modelled as index move x leverage (default 60x, the same
convention as backtest_nifty_historical.py). Results are directional/relational
(does FF breadth add signal?), not a tradable P&L curve.

Caveats
-------
* Constituent float-share weights are static (current Yahoo floatShares x latest
  close); the official NSE weight API is blocked from this host.
* 1-hour bars, not the 5-minute bars the live bot uses.
* Current constituent list applied to the whole window (survivorship).
* In-sample by construction; treat as hypothesis-generating, not a rule.

Usage
-----
    python backtest_breadth_2y.py                 # NIFTY + BANKNIFTY, 2 years
    python backtest_breadth_2y.py --index NIFTY   # single index
    python backtest_breadth_2y.py --refresh       # re-download data
    python backtest_breadth_2y.py --leverage 40 --stop 0.08 --target 0.30

The full run is appended to backtest_breadth_2y.log (override with
--log-file; pass --log-file "" to disable).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "breadth_2y"
IST = ZoneInfo("Asia/Kolkata")

INDEX_TICKERS = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}

# Defaults mirror the live experiments (expB/expC/expD) but are overridable.
LEVERAGE = 60.0
SL_PCT = 0.10          # premium stop (fraction of premium)
TARGET_PCT = 0.30      # premium target
SCALE_PCT = 0.20       # scale trigger (+20% premium)
SCALE_RATIO = 0.5      # add 50% of lots on scale
TRADE_START_H, TRADE_START_M = 9, 30
TRADE_END_H, TRADE_END_M = 15, 15
SQUARE_OFF_H, SQUARE_OFF_M = 15, 25


def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def _key(*parts) -> str:
    return hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()[:10]


def _to_ist_naive(didx):
    if didx.tz is None:
        return didx.tz_localize(IST)
    return didx.tz_convert(IST).tz_localize(None)


def download_index(ticker: str, start: date, end: date, refresh: bool = False):
    path = _cache_path(f"idx_{ticker.replace('^','')}_{_key(start,end)}.csv")
    if refresh or not path.exists():
        d = yf.download([ticker], start=str(start), end=str(end + timedelta(days=1)),
                        interval="1h", group_by="ticker", progress=False,
                        auto_adjust=False, threads=True)
        s = d[ticker].dropna(how="all").copy()
        s = s.rename(columns=str.title)
        s.index = _to_ist_naive(s.index)
        s.to_csv(path)
    else:
        s = pd.read_csv(path, parse_dates=["Datetime"], index_col="Datetime")
    s = s.sort_index()
    # regular trading hours only
    s = s.between_time("09:15", "15:30")
    return s


def download_constituents(symbols, start: date, end: date, refresh: bool = False):
    tickers = [s + ".NS" for s in symbols]
    path = _cache_path(f"cons_{_key(start,end,len(symbols))}.csv")
    if refresh or not path.exists():
        print(f"  downloading 1h data for {len(symbols)} constituents ...")
        d = yf.download(tickers, start=str(start), end=str(end + timedelta(days=1)),
                        interval="1h", group_by="ticker", progress=False,
                        auto_adjust=False, threads=True)
        frames = []
        for tk in d.columns.get_level_values(0).unique():
            s = d[tk].dropna(how="all").copy()
            if s.empty:
                continue
            s = s.rename(columns=str.title)
            s.index = _to_ist_naive(s.index)
            s = s.between_time("09:15", "15:30")
            s["symbol"] = tk.replace(".NS", "")
            frames.append(s[["Open", "High", "Low", "Close", "Volume", "symbol"]])
        data = pd.concat(frames) if frames else pd.DataFrame()
        data.index.name = "ts"
        data = data.reset_index()
        data.to_csv(path)
    else:
        data = pd.read_csv(path)
        if "ts" not in data.columns:
            data = pd.read_csv(path, index_col=0).reset_index().rename(columns={"index": "ts"})
        data["ts"] = pd.to_datetime(data["ts"])
    return data


def download_daily(tickers, start: date, end: date, refresh: bool = False):
    path = _cache_path(f"daily_{_key(start,end,len(tickers))}.csv")
    if refresh or not path.exists():
        d = yf.download(tickers, start=str(start - timedelta(days=5)),
                        end=str(end + timedelta(days=2)), interval="1d",
                        group_by="ticker", progress=False, auto_adjust=False,
                        threads=True)
        frames = []
        for tk in d.columns.get_level_values(0).unique():
            s = d[tk].dropna(how="all")[["Close"]].copy()
            s.index = _to_ist_naive(s.index)
            s["symbol"] = tk.replace(".NS", "")
            frames.append(s)
        data = pd.concat(frames) if frames else pd.DataFrame()
        data.index.name = "ts"
        data = data.reset_index()
        data.to_csv(path)
    else:
        data = pd.read_csv(path)
        if "ts" not in data.columns:
            data = pd.read_csv(path, index_col=0).reset_index().rename(columns={"index": "ts"})
        data["ts"] = pd.to_datetime(data["ts"])
    return data


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["body"] = (out["Close"] - out["Open"]).abs()
    out["length"] = out["High"] - out["Low"]
    out["avg_body_8"] = out["body"].rolling(8).mean().shift(1)
    out["is_mc"] = (out["body"] >= 1.5 * out["avg_body_8"]) & \
                   (out["body"] >= 0.70 * out["length"])
    out["mc_high"] = np.where(out["is_mc"], out["High"], np.nan)
    out["mc_low"] = np.where(out["is_mc"], out["Low"], np.nan)
    out["active_mc_high"] = out["mc_high"].ffill(limit=50)
    out["active_mc_low"] = out["mc_low"].ffill(limit=50)
    out["ema50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["trend"] = np.where(out["Close"] > out["ema50"], "UP", "DOWN")
    return out


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Mother-candle breakout signals on 1-hour index bars."""
    sigs = []
    for i in range(1, len(df)):
        ts = df.index[i]
        if ts.hour == TRADE_START_H and ts.minute <= TRADE_START_M:
            continue  # skip opening bar
        cur = df.iloc[i]
        prev = df.iloc[i - 1]
        if pd.isna(cur["active_mc_high"]):
            continue
        close = float(cur["Close"]); prev_close = float(prev["Close"])
        # LONG: breakout above prior mother-candle high, uptrend
        if (not pd.isna(cur["active_mc_high"])
                and close > cur["active_mc_high"]
                and prev_close <= prev["active_mc_high"]
                and cur["trend"] == "UP"):
            sigs.append(dict(datetime=ts, side=1, opt="CE", entry_spot=close,
                             body_ratio=float(cur["body"]/cur["avg_body_8"]) if cur["avg_body_8"]>0 else np.nan,
                             adx=float(cur.get("adx", np.nan))))
        # SHORT: breakdown below prior mother-candle low, downtrend
        elif (not pd.isna(cur["active_mc_low"])
              and close < cur["active_mc_low"]
              and prev_close >= prev["active_mc_low"]
              and cur["trend"] == "DOWN"):
            sigs.append(dict(datetime=ts, side=-1, opt="PE", entry_spot=close,
                             body_ratio=float(cur["body"]/cur["avg_body_8"]) if cur["avg_body_8"]>0 else np.nan,
                             adx=float(cur.get("adx", np.nan))))
    return pd.DataFrame(sigs)


def build_tape(intra: pd.DataFrame, daily: pd.DataFrame, symbols: list[str],
               ff_weights: pd.Series) -> pd.DataFrame:
    """Hourly breadth tape vs previous trading-day close."""
    intra = intra[intra["symbol"].isin(symbols)].copy()
    close = intra.pivot_table(index="ts", columns="symbol", values="Close", aggfunc="last").sort_index()
    daily = daily[daily["symbol"].isin(symbols)].copy()
    daily["day"] = daily["ts"].dt.date
    dclose = daily.pivot_table(index="day", columns="symbol", values="Close", aggfunc="last").sort_index()
    prev_close = dclose.shift(1)

    chunks = []
    for day_ts in sorted(close.index.normalize().unique()):
        day = pd.Timestamp(day_ts).date()
        if day not in prev_close.index:
            continue
        rows = close[close.index.normalize() == day_ts]
        if rows.empty:
            continue
        pc = prev_close.loc[day]
        chg = rows.div(pc, axis=1) - 1.0
        valid = chg.notna().sum(axis=1).replace(0, np.nan)
        breadth_up = (chg > 0).sum(axis=1) / valid
        avg_chg = chg.mean(axis=1)
        w = ff_weights.reindex(chg.columns).fillna(0.0)
        wv = chg.notna().mul(w, axis=1)
        totw = wv.sum(axis=1).replace(0.0, np.nan)
        up_w = (chg > 0).mul(w, axis=1)
        breadth_ff = up_w.sum(axis=1) / totw
        avg_chg_ff = (chg.fillna(0.0) * wv).sum(axis=1) / totw
        med_chg = chg.median(axis=1)
        disp = chg.std(axis=1)
        out = pd.DataFrame({
            "breadth_up": breadth_up, "breadth_up_ff": breadth_ff,
            "avg_chg": avg_chg, "avg_chg_ff": avg_chg_ff,
            "med_chg": med_chg, "disp": disp, "n_valid": valid, "day": day,
        })
        out["mom1h"] = out["avg_chg"] - out["avg_chg"].shift(1)
        out["mom1h_ff"] = out["avg_chg_ff"] - out["avg_chg_ff"].shift(1)
        chunks.append(out)
    if not chunks:
        return pd.DataFrame()
    tape = pd.concat(chunks).sort_index()
    tape.index.name = "ts"
    return tape


def simulate_trade(df, sig, end_idx, leverage, sl_pct, target_pct, scale_pct, scale_ratio):
    """Walk-forward proxy: premium move % = index move % x leverage."""
    direction = sig["side"]
    entry_spot = sig["entry_spot"]
    sig_i = df.index.get_loc(sig["datetime"])
    max_j = min(end_idx + 1, len(df))
    stop_pct = -sl_pct
    target_pct = target_pct
    scaled = False
    scale_done = False
    stop_level = stop_pct
    r_multiple = np.nan
    exit_reason = "EOD"
    exit_move = 0.0
    mfe = 0.0; mae = 0.0
    exit_ts = None
    close_move = 0.0

    for j in range(sig_i + 1, max_j):
        bar = df.iloc[j]
        ts = df.index[j]
        is_eod = (ts.hour == SQUARE_OFF_H and ts.minute >= SQUARE_OFF_M) or \
                 (ts.hour == TRADE_END_H and ts.minute >= TRADE_END_M)
        # For a LONG option (side=+1) the bar's High is the favorable
        # extreme and Low the adverse extreme. For a SHORT/PE trade
        # (side=-1) those roles swap: Low is favorable and High is adverse.
        # Keep the excursions direction-adjusted before testing scale/stop/
        # target so short trades are not simulated with inverted barriers.
        if direction > 0:
            favorable_move = (float(bar["High"]) - entry_spot) / entry_spot * 100 * leverage
            adverse_move = (float(bar["Low"]) - entry_spot) / entry_spot * 100 * leverage
        else:
            favorable_move = (entry_spot - float(bar["Low"])) / entry_spot * 100 * leverage
            adverse_move = (entry_spot - float(bar["High"])) / entry_spot * 100 * leverage
        close_move = (float(bar["Close"]) - entry_spot) / entry_spot * 100 * direction * leverage
        mfe = max(mfe, favorable_move); mae = min(mae, adverse_move)

        if (not scaled and scale_pct > 0 and favorable_move >= scale_pct * 100 and not scale_done):
            scaled = True; scale_done = True
            stop_level = scale_pct * 0.5  # lock half distance
        if not scaled and adverse_move <= stop_pct * 100:
            exit_move = stop_pct * 100; exit_reason = "STOP"; exit_ts = ts; break
        if scaled and adverse_move <= stop_level * 100:
            exit_move = stop_level * 100; exit_reason = "SCALED_SL"; exit_ts = ts; break
        if favorable_move >= target_pct * 100:
            exit_move = target_pct * 100; exit_reason = "TARGET"; exit_ts = ts; break
        if is_eod:
            exit_move = close_move; exit_reason = "EOD"; exit_ts = ts; break

    if exit_ts is None:
        exit_move = close_move; exit_reason = "EOD"

    r1 = exit_move / (sl_pct * 100)
    if scaled:
        # Live net_r divides total P&L (q1 + the 0.5x scaled add) by the
        # q1-only planned_risk, so the add's R adds to the first lot's R
        # rather than replacing it. Averaging by lot weight here understated
        # every scaled winner (e.g. 4.375R booked as 2.69R).
        r2 = (exit_move - scale_pct * 100) / (sl_pct * 100)
        r_multiple = r1 + scale_ratio * r2
    else:
        r_multiple = r1
    return dict(r=r_multiple, exit=exit_reason, scaled=scaled,
                mfe=mfe, mae=mae, exit_move=exit_move, exit_ts=exit_ts)


def fetch_float_shares(symbols, refresh=False):
    path = _cache_path("float_shares.csv")
    import os
    existing = pd.DataFrame(columns=["symbol", "float_shares"])
    if path.exists() and not refresh:
        existing = pd.read_csv(path)
        existing["symbol"] = existing["symbol"].astype(str)
    have = set(existing["symbol"])
    missing = [s for s in symbols if s not in have]
    if missing:
        from concurrent.futures import ThreadPoolExecutor
        def _get(sym):
            for _ in range(2):
                try:
                    info = yf.Ticker(sym + ".NS").info
                    fs = info.get("floatShares") or info.get("sharesOutstanding")
                    if fs:
                        return sym, float(fs)
                except Exception:
                    time.sleep(1)
            return sym, np.nan
        rows = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for sym, fs in ex.map(_get, missing):
                rows.append({"symbol": sym, "float_shares": fs})
        existing = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
        existing = existing.drop_duplicates("symbol", keep="last")
        existing.to_csv(path, index=False)
    out = existing.dropna(subset=["float_shares"])
    return {str(r["symbol"]): float(r["float_shares"]) for _, r in out.iterrows()}


def build_ff_weights(index, symbols, float_shares, reference_prices):
    rows = []
    for s in symbols:
        fs = float_shares.get(s, np.nan)
        px = float(reference_prices.get(s, np.nan))
        fmc = fs * px if np.isfinite(fs) and np.isfinite(px) else np.nan
        rows.append({"symbol": s, "float_shares": fs, "price": px, "float_mcap": fmc})
    df = pd.DataFrame(rows)
    tot = df["float_mcap"].sum()
    df["weight"] = df["float_mcap"] / tot if (tot and np.isfinite(tot) and tot > 0) else np.nan
    df.to_csv(_cache_path(f"ff_weights_{index.lower()}_2y.csv"), index=False)
    return df.set_index("symbol")["weight"]


def fmt_pct(x):
    return "n/a" if pd.isna(x) else f"{x*100:5.1f}%"


def fmt_r(x):
    return "n/a" if pd.isna(x) else f"{x:+.3f}R"


def run(index: str, start: date, end: date, leverage, sl_pct, target_pct,
        scale_pct, scale_ratio, refresh: bool):
    ticker = INDEX_TICKERS[index]
    print(f"Loading {index} ({ticker}) 1-hour data {start} -> {end} ...")
    idx = download_index(ticker, start, end, refresh=refresh)
    print(f"  index bars: {len(idx)}  {idx.index.min()} -> {idx.index.max()}")
    idx = compute_indicators(idx)
    # ADX manual (no pandas_ta dependency)
    high, low, close = idx["High"], idx["Low"], idx["Close"]
    up = high.diff(); down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=idx.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=idx.index)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    mdi = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    idx["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # constituents
    from constituent_analysis import fetch_constituents, HEAVYWEIGHTS
    symbols = fetch_constituents(index, refresh=refresh)
    print(f"  constituents: {len(symbols)}")
    cons = download_constituents(symbols, start, end, refresh=refresh)
    daily = download_daily([s + ".NS" for s in symbols] + [ticker], start, end, refresh=refresh)
    # reference price = latest close of each constituent
    ref = {}
    for s in symbols:
        sub = daily[daily["symbol"] == s].sort_index()
        if not sub.empty:
            ref[s] = float(sub["Close"].iloc[-1])
    float_shares = fetch_float_shares(symbols, refresh=refresh)
    ff_w = build_ff_weights(index, symbols, float_shares, ref)
    weighted_n = int(ff_w.notna().sum())
    print(f"  FF weights available: {weighted_n}/{len(symbols)}")
    top = ff_w.sort_values(ascending=False).head(5)
    print("  top FF weights:", ", ".join(f"{s} {v*100:.1f}%" for s, v in top.items()))

    # breadth tape
    tape = build_tape(cons, daily[daily["symbol"].isin(symbols)], symbols, ff_w)
    print(f"  breadth tape bars: {len(tape)}")

    # signals
    sig = generate_signals(idx)
    sig = sig.dropna(subset=["datetime"])
    print(f"  mother-candle signals: {len(sig)}")
    if sig.empty:
        print("  No signals. Exiting.")
        return

    # join each signal to breadth at entry + simulate outcome
    date_end = {}
    for i, ts in enumerate(idx.index):
        date_end[ts.date()] = i

    rows = []
    for _, s in sig.iterrows():
        ts = pd.Timestamp(s["datetime"])
        end_idx = date_end.get(ts.date(), len(idx) - 1)
        out = simulate_trade(idx, s, end_idx, leverage, sl_pct, target_pct, scale_pct, scale_ratio)
        e = _last_row_before(tape, ts)
        if e is None:
            continue
        d = int(s["side"])
        row = {
            "datetime": ts, "date": ts.date(), "side": s["side"], "opt": s["opt"],
            "entry_spot": s["entry_spot"], "body_ratio": s["body_ratio"], "adx": s["adx"],
            "breadth_up": e["breadth_up"], "breadth_up_ff": e["breadth_up_ff"],
            "breadth_aligned": e["breadth_up"] if d > 0 else 1.0 - e["breadth_up"],
            "breadth_ff_aligned": e["breadth_up_ff"] if d > 0 else 1.0 - e["breadth_up_ff"],
            "avg_chg": e["avg_chg"], "avg_chg_ff": e["avg_chg_ff"],
            "mom1h": e["mom1h"], "mom1h_ff": e["mom1h_ff"],
            "disp": e["disp"],
        }
        row.update(out)
        rows.append(row)

    res = pd.DataFrame(rows)
    print(f"\n===== {index} 2-YEAR BREADTH BACKREST ({len(res)} signals) =====")
    print(f"  leverage={leverage}x  stop={sl_pct*100:.0f}%  target={target_pct*100:.0f}%  scale={scale_pct*100:.0f}%")
    wins = (res["r"] > 0).sum(); losses = (res["r"] < 0).sum()
    print(f"  Trades: {len(res)}  Wins: {wins}  Losses: {losses}  WR: {wins/len(res)*100:.1f}%")
    print(f"  Total R: {res['r'].sum():+.2f}R  Avg R: {res['r'].mean():+.3f}  PF: ", end="")
    gw = res.loc[res["r"]>0,"r"].sum(); gl = abs(res.loc[res["r"]<0,"r"].sum())
    print(f"{gw/gl:.2f}" if gl else "inf")
    print(f"  Exit breakdown: {res['exit'].value_counts().to_dict()}")

    # correlation: entry breadth vs outcome
    print("\n  RANK CORRELATION (entry breadth vs trade R):")
    for c, lab in [("breadth_aligned","equal-weight"), ("breadth_ff_aligned","FF-weighted"),
                   ("mom1h","mom1h equal"), ("mom1h_ff","mom1h FF"), ("disp","dispersion")]:
        sub = res[[c,"r"]].dropna()
        if len(sub) >= 5:
            rho = sub[c].rank().corr(sub["r"].rank())
            print(f"    {lab:<14} rho = {rho:+.3f}  (n={len(sub)})")

    # buckets for FF breadth
    print("\n  FF-WEIGHTED ENTRY BREADTH BUCKETS -> OUTCOME:")
    edges = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    d = res.dropna(subset=["breadth_ff_aligned","r"]).copy()
    d["bucket"] = pd.cut(d["breadth_ff_aligned"], bins=edges, include_lowest=True)
    g = d.groupby("bucket", observed=True).agg(
        n=("r","size"), win=("r", lambda x:(x>0).mean()),
        avg_r=("r","mean"), total_r=("r","sum"))
    for idxb, row in g.iterrows():
        print(f"    {str(idxb):<18} n={int(row['n']):>3}  WR={row['win']*100:5.1f}%  "
              f"avgR={row['avg_r']:+.3f}  totalR={row['total_r']:+.2f}")

    # equal-weight buckets for comparison
    print("\n  EQUAL-WEIGHT ENTRY BREADTH BUCKETS -> OUTCOME:")
    d2 = res.dropna(subset=["breadth_aligned","r"]).copy()
    d2["bucket"] = pd.cut(d2["breadth_aligned"], bins=edges, include_lowest=True)
    g2 = d2.groupby("bucket", observed=True).agg(
        n=("r","size"), win=("r", lambda x:(x>0).mean()),
        avg_r=("r","mean"), total_r=("r","sum"))
    for idxb, row in g2.iterrows():
        print(f"    {str(idxb):<18} n={int(row['n']):>3}  WR={row['win']*100:5.1f}%  "
              f"avgR={row['avg_r']:+.3f}  totalR={row['total_r']:+.2f}")

    # winners vs losers
    res["win"] = res["r"] > 0
    print("\n  WINNERS vs LOSERS at entry:")
    for c, lab in [("breadth_aligned","eq breadth"), ("breadth_ff_aligned","FF breadth"),
                   ("mom1h","mom1h eq"), ("mom1h_ff","mom1h FF"), ("disp","disp")]:
        w = res.loc[res["win"], c].mean(); l = res.loc[~res["win"], c].mean(); a = res[c].mean()
        print(f"    {lab:<12} W={fmt_pct(w)}  L={fmt_pct(l)}  A={fmt_pct(a)}")
    print(f"    {'Trades':<12} {int(res['win'].sum())} / {int((~res['win']).sum())} / {len(res)}")

    # band-filter simulation (entry-gate test): keep only trades whose entry
    # aligned breadth sits inside a band, compare to the baseline (all trades).
    print("\n  ENTRY BAND-FILTER SIMULATION (baseline = all trades):")
    bands = [(0.0, 1.0), (0.40, 0.80), (0.45, 0.75), (0.50, 0.70), (0.50, 0.80)]
    for col, lab in [("breadth_aligned", "equal-weight"), ("breadth_ff_aligned", "FF-weighted")]:
        base_r = res["r"].sum(); base_n = len(res)
        print(f"    --- {lab} breadth ---  baseline: n={base_n} totalR={base_r:+.2f}")
        for lo, hi in bands:
            kept = res.dropna(subset=[col,"r"])
            kept = kept[(kept[col] >= lo) & (kept[col] <= hi)]
            if kept.empty:
                continue
            k_r = kept["r"].sum(); k_n = len(kept)
            k_wr = (kept["r"] > 0).mean()
            print(f"      band {lo*100:.0f}-{hi*100:.0f}%: kept={k_n:>3}/{base_n}  "
                  f"totalR={k_r:+.2f}  delta={k_r-base_r:+.2f}  WR={k_wr*100:5.1f}%")

    res.to_csv(_cache_path(f"{index.lower()}_2y_breadth_signals.csv"), index=False)
    print(f"\n  Saved signal-level results to .cache/breadth_2y/{index.lower()}_2y_breadth_signals.csv")
    return res


def _last_row_before(tape: pd.DataFrame, ts: pd.Timestamp):
    sub = tape[tape.index < ts]
    return sub.iloc[-1] if not sub.empty else None


class _Tee:
    """Mirror writes to several streams (stdout + log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", choices=["NIFTY","BANKNIFTY","both"], default="both")
    ap.add_argument("--start", default="2024-12-20")
    ap.add_argument("--end", default="2026-12-18")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--leverage", type=float, default=LEVERAGE)
    ap.add_argument("--stop", type=float, default=SL_PCT)
    ap.add_argument("--target", type=float, default=TARGET_PCT)
    ap.add_argument("--scale", type=float, default=SCALE_PCT)
    ap.add_argument("--log-file", default=str(BASE_DIR / "backtest_breadth_2y.log"),
                    help="append the full run to this log file (empty string disables)")
    args = ap.parse_args()

    orig_out, orig_err = sys.stdout, sys.stderr
    logf = None
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(log_path, "a", encoding="utf-8")
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logf.write(f"\n{'=' * 100}\n[{stamp}] backtest_breadth_2y.py  args="
                   f"{vars(args)}\n{'=' * 100}\n")
        logf.flush()
        sys.stdout = _Tee(orig_out, logf)
        sys.stderr = _Tee(orig_err, logf)

    try:
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)
        indices = ["NIFTY", "BANKNIFTY"] if args.index == "both" else [args.index]
        for index in indices:
            try:
                run(index, start, end, args.leverage, args.stop, args.target,
                    args.scale, SCALE_RATIO, args.refresh)
            except Exception as e:
                print(f"{index}: ERROR {type(e).__name__}: {e}")
                import traceback; traceback.print_exc()
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err
        if logf is not None:
            logf.close()


if __name__ == "__main__":
    main()
