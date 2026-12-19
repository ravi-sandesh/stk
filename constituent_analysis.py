#!/usr/bin/env python3
"""
Constituent-stock breadth analysis for the Mother Candle paper trades.

Question it answers
-------------------
Do the *constituent stocks* of NIFTY 50 / BANKNIFTY confirm (or contradict) a
breakout at entry, and does their behaviour *after* entry warn us before the
option premium stops out?

What it does
------------
1. Downloads the current NIFTY 50 / BANKNIFTY constituent lists (niftyindices).
2. Downloads 5-minute intraday prices for every constituent (Yahoo Finance)
   plus daily closes for the previous-day reference.
3. Builds an index breadth tape per 5-minute bar:
      - breadth_up          % of constituents up vs previous close
      - breadth_aligned     breadth in the direction of the trade (CE / PE)
      - avg_chg / med_chg   equal-weight constituent move
      - disp                cross-sectional dispersion (std dev)
      - heavy_chg           average move of the index heavyweights
      - mom15               change in avg_chg over the last 15 minutes
4. Joins each unique trade signal to the tape at entry and after entry
   (+5/+10/+15/+30 min and at exit).
5. Reports:
      - winners vs losers: entry breadth, heavyweight move, momentum
      - breadth buckets -> win rate / expectancy
      - post-entry breadth deterioration before stop-outs
      - filter simulation: skip trades whose entry breadth is too weak
      - exit simulation: bail out when breadth deteriorates (uses the
        recorded 30-second option premium path)
6. Writes the report to stdout and optionally to a file.

Usage
-----
    python constituent_analysis.py                       # all trade dates
    python constituent_analysis.py --start 2026-12-04 --end 2026-12-18
    python constituent_analysis.py --refresh             # re-download data
    python constituent_analysis.py --report-file /tmp/constituents.txt

Data is cached in .cache/constituents/ so repeat runs are offline.

Caveats
-------
* Yahoo 5-minute data is a public proxy for NSE; it is good enough for
  breadth/participation analysis but is not tick-exact.
* The constituent list is the *current* one (survivorship bias is tiny over a
  few weeks but non-zero).
* Breadth is computed two ways: equal-weighted across all constituents and
  free-float market-cap weighted (float shares x price).  Heavyweight moves
  are shown separately.
* Free-float weights come from Yahoo/NSE shareholding float data x last close
  (the official NSE weight API is blocked from this host); audit CSVs are
  written to .cache/constituents/ff_weights_*.csv.
* Exit simulation is an approximation: breadth is 5-minute resolution while
  the premium path is 30-second resolution.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "constituents"
IST = ZoneInfo("Asia/Kolkata")

NIFTY50_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"
BANKNIFTY_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftybanklist.csv"

# Approximate index heavyweights (top free-float weights). Used only for a
# separate "heavyweight" breadth line; equal-weight breadth is the primary
# measure and does not depend on these lists.
HEAVYWEIGHTS = {
    "NIFTY": ["HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "TCS", "BHARTIARTL"],
    "BANKNIFTY": ["HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "SBIN", "INDUSINDBK"],
}

ARMS = ["expB", "expC", "expD"]


# ---------------------------------------------------------------------------
# Data acquisition
# ---------------------------------------------------------------------------
def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def fetch_constituents(index: str, refresh: bool = False) -> list[str]:
    """Return the list of NSE symbols for an index (cached for 30 days)."""
    url = NIFTY50_URL if index == "NIFTY" else BANKNIFTY_URL
    path = _cache_path(f"constituents_{index.lower()}.csv")
    if refresh or not path.exists() or (time.time() - path.stat().st_mtime) > 30 * 86400:
        import requests

        resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        path.write_bytes(resp.content)
    df = pd.read_csv(path)
    col = "Symbol" if "Symbol" in df.columns else df.columns[2]
    return [str(s).strip() for s in df[col].dropna().tolist()]


def fetch_float_shares(symbols: list[str], refresh: bool = False) -> dict[str, float]:
    """Free-float share count per symbol, cached in .cache/constituents/.

    Yahoo Finance (which mirrors NSE shareholding/free-float data) supplies
    floatShares, falling back to sharesOutstanding.  The official NSE API is
    blocked from this host, so these share counts are used to build free-float
    market-cap weights: weight = float_shares * price / sum(float_shares * price).
    """
    path = _cache_path("float_shares.csv")
    existing = pd.DataFrame(columns=["symbol", "float_shares", "shares_outstanding"])
    if path.exists() and not refresh:
        existing = pd.read_csv(path)
        existing["symbol"] = existing["symbol"].astype(str)
    have = set(existing["symbol"])
    missing = [s for s in symbols if s not in have]
    if missing:
        from concurrent.futures import ThreadPoolExecutor
        import yfinance as yf

        def _get(sym: str):
            for attempt in range(2):
                try:
                    info = yf.Ticker(sym + ".NS").info
                    fs = info.get("floatShares") or info.get("sharesOutstanding")
                    so = info.get("sharesOutstanding") or fs
                    if fs:
                        return sym, float(fs), float(so)
                except Exception:
                    time.sleep(1)
            return sym, np.nan, np.nan

        print(f"  fetching free-float shares for {len(missing)} constituents ...",
              file=sys.stderr)
        rows = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for sym, fs, so in ex.map(_get, missing):
                rows.append({"symbol": sym, "float_shares": fs, "shares_outstanding": so})
                if not np.isfinite(fs):
                    print(f"  ! no float shares for {sym}", file=sys.stderr)
        existing = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
        existing = existing.drop_duplicates("symbol", keep="last")
        existing.to_csv(path, index=False)
    out = existing.dropna(subset=["float_shares"])
    return {str(r["symbol"]): float(r["float_shares"]) for _, r in out.iterrows()}


def build_ff_weights(index: str, symbols: list[str], float_shares: dict[str, float],
                     intra: pd.DataFrame) -> pd.Series:
    """Free-float market-cap weight per constituent.

    Uses the latest close in the loaded window for each symbol so the weights
    are on the same price basis as the analysis.  Weights are normalised to 1
    and saved to .cache/constituents/ff_weights_<index>.csv for audit.
    """
    last_close = (intra[intra["symbol"].isin(symbols)]
                  .sort_values("ts").groupby("symbol")["close"].last())
    rows = []
    for s in symbols:
        fs = float_shares.get(s, np.nan)
        px = float(last_close.get(s, np.nan))
        fmc = fs * px if np.isfinite(fs) and np.isfinite(px) else np.nan
        rows.append({"symbol": s, "float_shares": fs, "price": px, "float_mcap": fmc})
    df = pd.DataFrame(rows)
    tot = df["float_mcap"].sum()
    df["weight"] = df["float_mcap"] / tot if tot and np.isfinite(tot) and tot > 0 else np.nan
    df.to_csv(_cache_path(f"ff_weights_{index.lower()}.csv"), index=False)
    return df.set_index("symbol")["weight"]


def _download(tickers: list[str], start: str, end: str, interval: str) -> pd.DataFrame:
    """Chunked yfinance download with retries; returns a long dataframe."""
    import yfinance as yf

    frames = []
    chunk = 15
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                raw = yf.download(
                    part, start=start, end=end, interval=interval,
                    group_by="ticker", progress=False, auto_adjust=False,
                    threads=True,
                )
                if raw is not None and not raw.empty:
                    frames.append(raw)
                break
            except Exception as exc:  # pragma: no cover - network dependent
                if attempt == 2:
                    print(f"  ! download failed for {part[0]}..: {exc}", file=sys.stderr)
                time.sleep(2 + attempt * 2)

    if not frames:
        return pd.DataFrame()

    rows = []
    for raw in frames:
        if isinstance(raw.columns, pd.MultiIndex):
            symbols = sorted({c[0] for c in raw.columns})
            for sym in symbols:
                sub = raw[sym].dropna(how="all")
                if sub.empty:
                    continue
                sub = sub.reset_index()
                ts_col = "Datetime" if "Datetime" in sub.columns else sub.columns[0]
                out = pd.DataFrame({
                    "symbol": sym.replace(".NS", ""),
                    "ts": pd.to_datetime(sub[ts_col], errors="coerce"),
                    "open": sub.get("Open"),
                    "high": sub.get("High"),
                    "low": sub.get("Low"),
                    "close": sub.get("Close"),
                    "volume": sub.get("Volume", 0),
                })
                rows.append(out)
        else:
            sub = raw.reset_index()
            ts_col = "Datetime" if "Datetime" in sub.columns else sub.columns[0]
            rows.append(pd.DataFrame({
                "symbol": tickers[0].replace(".NS", ""),
                "ts": pd.to_datetime(sub[ts_col], errors="coerce"),
                "open": sub.get("Open"), "high": sub.get("High"),
                "low": sub.get("Low"), "close": sub.get("Close"),
                "volume": sub.get("Volume", 0),
            }))

    df = pd.concat(rows, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    df = df.dropna(subset=["ts", "close"]).sort_values(["symbol", "ts"])
    return df


def load_prices(index: str, symbols: list[str], start: date, end: date,
                refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 5-minute intraday and daily prices for the constituents."""
    # pad the start so we always have the previous trading day's close
    pad_start = start - timedelta(days=20)
    key = hashlib.md5(
        f"{index}|{start}|{end}|{len(symbols)}".encode()
    ).hexdigest()[:10]
    intra_path = _cache_path(f"intraday_5m_{index.lower()}_{key}.csv")
    daily_path = _cache_path(f"daily_{index.lower()}_{key}.csv")

    tickers = [s + ".NS" for s in symbols]
    if refresh or not intra_path.exists():
        print(f"  downloading 5m data for {len(symbols)} {index} constituents ...")
        intra = _download(tickers, str(pad_start), str(end + timedelta(days=1)), "5m")
        intra.to_csv(intra_path, index=False)
    else:
        intra = pd.read_csv(intra_path, parse_dates=["ts"])

    if refresh or not daily_path.exists():
        print(f"  downloading daily closes for {len(symbols)} {index} constituents ...")
        daily = _download(tickers, str(pad_start), str(end + timedelta(days=1)), "1d")
        daily.to_csv(daily_path, index=False)
    else:
        daily = pd.read_csv(daily_path, parse_dates=["ts"])
    return intra, daily


# ---------------------------------------------------------------------------
# Breadth tape
# ---------------------------------------------------------------------------
def build_chg_panel(intra: pd.DataFrame, daily: pd.DataFrame,
                    symbols: list[str]) -> pd.DataFrame:
    """Wide table of each constituent's % change vs previous close, by 5m bar."""
    intra = intra[intra["symbol"].isin(symbols)].copy()
    close = intra.pivot_table(index="ts", columns="symbol", values="close", aggfunc="last").sort_index()
    daily = daily[daily["symbol"].isin(symbols)].copy()
    daily["day"] = daily["ts"].dt.date
    dclose = daily.pivot_table(index="day", columns="symbol", values="close", aggfunc="last").sort_index()
    prev_close = dclose.shift(1)

    chunks = []
    for day_ts in sorted(close.index.normalize().unique()):
        day = pd.Timestamp(day_ts).date()
        if day not in prev_close.index:
            continue
        rows = close[close.index.normalize() == day_ts]
        if rows.empty:
            continue
        chunks.append(rows.div(prev_close.loc[day], axis=1) - 1.0)
    return pd.concat(chunks).sort_index() if chunks else pd.DataFrame()


def build_breadth(intra: pd.DataFrame, daily: pd.DataFrame, symbols: list[str],
                  heavy: list[str], ff_weights: pd.Series | None = None) -> pd.DataFrame:
    """Build a per-5-minute breadth tape for one index.

    Equal-weight breadth counts every constituent once.  When ff_weights are
    supplied, breadth_up_ff and avg_chg_ff are free-float market-cap weighted:
    each constituent contributes in proportion to float_shares * price.
    """
    intra = intra[intra["symbol"].isin(symbols)].copy()
    intra["day"] = intra["ts"].dt.date

    close = intra.pivot_table(index="ts", columns="symbol", values="close", aggfunc="last")
    close = close.sort_index()

    # previous close per symbol/day from the daily series
    daily = daily[daily["symbol"].isin(symbols)].copy()
    daily["day"] = daily["ts"].dt.date
    dclose = daily.pivot_table(index="day", columns="symbol", values="close", aggfunc="last").sort_index()
    prev_close = dclose.shift(1)

    days = sorted(close.index.normalize().unique())
    chunks = []
    for day_ts in days:
        day = pd.Timestamp(day_ts).date()
        day_rows = close[close.index.normalize() == day_ts]
        if day_rows.empty:
            continue
        if day not in prev_close.index:
            continue
        pc = prev_close.loc[day]
        chg = day_rows.div(pc, axis=1) - 1.0

        valid = chg.notna().sum(axis=1).replace(0, np.nan)
        breadth_up = (chg > 0).sum(axis=1) / valid
        avg_chg = chg.mean(axis=1)
        med_chg = chg.median(axis=1)
        disp = chg.std(axis=1)

        hcols = [c for c in heavy if c in chg.columns]
        heavy_chg = chg[hcols].mean(axis=1) if hcols else pd.Series(np.nan, index=chg.index)

        # Free-float market-cap weighted breadth and average move.
        if ff_weights is not None and ff_weights.notna().any():
            w = ff_weights.reindex(chg.columns).fillna(0.0)
            wv = chg.notna().mul(w, axis=1)        # weight only valid quotes
            totw = wv.sum(axis=1).replace(0.0, np.nan)
            up_w = (chg > 0).mul(w, axis=1)
            breadth_ff = up_w.sum(axis=1) / totw
            avg_chg_ff = (chg.fillna(0.0) * wv).sum(axis=1) / totw
        else:
            breadth_ff = pd.Series(np.nan, index=chg.index)
            avg_chg_ff = pd.Series(np.nan, index=chg.index)

        out = pd.DataFrame({
            "breadth_up": breadth_up,
            "breadth_up_ff": breadth_ff,
            "avg_chg": avg_chg,
            "avg_chg_ff": avg_chg_ff,
            "med_chg": med_chg,
            "disp": disp,
            "heavy_chg": heavy_chg,
            "n_valid": valid,
            "day": day,
        })
        out["mom15"] = out["avg_chg"] - out["avg_chg"].shift(3)
        out["mom15_ff"] = out["avg_chg_ff"] - out["avg_chg_ff"].shift(3)
        chunks.append(out)

    tape = pd.concat(chunks).sort_index()
    tape.index.name = "ts"
    return tape


# ---------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------
def load_trades() -> pd.DataFrame:
    frames = []
    for tag in ARMS:
        path = BASE_DIR / f"live_paper_trade_log_{tag}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        keep = [c for c in [
            "trade_id", "signal_id", "tag", "entry_time", "exit_time", "index", "option_type",
            "entry_premium", "exit_premium", "net_pnl", "gross_pnl", "fees",
            "net_r", "max_favorable", "max_fav_time", "max_adverse", "max_adv_time",
            "exit_reason", "body_ratio", "adx", "scaled", "spot_entry",
        ] if c in df.columns]
        frames.append(df[keep].copy())
    if not frames:
        return pd.DataFrame()
    trades = pd.concat(frames, ignore_index=True)
    for col in ("entry_time", "exit_time", "max_fav_time", "max_adv_time"):
        if col in trades.columns:
            trades[col] = pd.to_datetime(trades[col], errors="coerce")
    return trades


def unique_signals(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per signal with the baseline (expB preferred) outcome."""
    priority = {"expB": 0, "expC": 1, "expD": 2}
    t = trades.copy()
    t["_prio"] = t["tag"].map(priority).fillna(9)
    t = t.sort_values(["signal_id", "_prio"])
    sig = t.drop_duplicates("signal_id", keep="first").copy()
    sig["dir"] = np.where(sig["option_type"].astype(str).str.upper() == "CE", 1, -1)
    return sig.reset_index(drop=True)


def _last_row_before(tape: pd.DataFrame, ts: pd.Timestamp) -> pd.Series | None:
    sub = tape[tape.index < ts]
    return sub.iloc[-1] if not sub.empty else None


def _row_at_or_after(tape: pd.DataFrame, ts: pd.Timestamp) -> pd.Series | None:
    sub = tape[tape.index >= ts]
    return sub.iloc[0] if not sub.empty else None


def attach_features(sig: pd.DataFrame, tapes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for _, r in sig.iterrows():
        tape = tapes.get(r["index"])
        if tape is None or tape.empty:
            continue
        entry = pd.Timestamp(r["entry_time"])
        exit_ts = pd.Timestamp(r["exit_time"]) if pd.notna(r["exit_time"]) else entry + timedelta(minutes=60)
        e = _last_row_before(tape, entry)
        if e is None:
            continue
        d = int(r["dir"])
        row = r.to_dict()
        row.update({
            "feat_ts": tape.index[tape.index < entry][-1],
            "breadth_up": e["breadth_up"],
            "breadth_aligned": e["breadth_up"] if d > 0 else 1.0 - e["breadth_up"],
            "breadth_ff_aligned": e["breadth_up_ff"] if d > 0 else 1.0 - e["breadth_up_ff"],
            "avg_chg": e["avg_chg"],
            "avg_chg_aligned": e["avg_chg"] * d,
            "avg_chg_ff_aligned": e["avg_chg_ff"] * d,
            "disp": e["disp"],
            "heavy_aligned": e["heavy_chg"] * d,
            "mom15_aligned": e["mom15"] * d,
            "mom15_ff_aligned": e["mom15_ff"] * d,
            "n_valid": e["n_valid"],
        })
        for mins in (5, 10, 15, 30):
            p = _row_at_or_after(tape, entry + timedelta(minutes=mins))
            if p is not None and p.name <= exit_ts + timedelta(minutes=5):
                row[f"breadth_aligned_+{mins}"] = p["breadth_up"] if d > 0 else 1.0 - p["breadth_up"]
                row[f"breadth_ff_aligned_+{mins}"] = p["breadth_up_ff"] if d > 0 else 1.0 - p["breadth_up_ff"]
                row[f"avg_chg_aligned_+{mins}"] = p["avg_chg"] * d
                row[f"avg_chg_ff_aligned_+{mins}"] = p["avg_chg_ff"] * d
            else:
                row[f"breadth_aligned_+{mins}"] = np.nan
                row[f"breadth_ff_aligned_+{mins}"] = np.nan
                row[f"avg_chg_aligned_+{mins}"] = np.nan
                row[f"avg_chg_ff_aligned_+{mins}"] = np.nan
        window = tape[(tape.index >= entry) & (tape.index <= exit_ts)]
        if not window.empty:
            b = window["breadth_up"] if d > 0 else 1.0 - window["breadth_up"]
            bff = window["breadth_up_ff"] if d > 0 else 1.0 - window["breadth_up_ff"]
            row["breadth_aligned_min"] = b.min()
            row["breadth_aligned_max"] = b.max()
            row["breadth_aligned_at_exit"] = b.iloc[-1]
            row["breadth_drop_post"] = row["breadth_aligned"] - row["breadth_aligned_min"]
            row["breadth_ff_aligned_min"] = bff.min()
            row["breadth_ff_drop_post"] = row["breadth_ff_aligned"] - row["breadth_ff_aligned_min"]
            row["avg_chg_aligned_min"] = (window["avg_chg"] * d).min()
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def bucket_table(df: pd.DataFrame, col: str, edges: list[float]) -> pd.DataFrame:
    d = df.dropna(subset=[col, "net_r"]).copy()
    if d.empty:
        return pd.DataFrame()
    d["bucket"] = pd.cut(d[col], bins=edges, include_lowest=True)
    g = d.groupby("bucket", observed=True).agg(
        n=("net_r", "size"),
        win_rate=("net_r", lambda x: (x > 0).mean()),
        avg_r=("net_r", "mean"),
        total_r=("net_r", "sum"),
    )
    return g


def fmt_pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x*100:5.1f}%"


def fmt_r(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:+.3f}R"


# ---------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------
def simulate_filter(feat: pd.DataFrame, trades: pd.DataFrame,
                    thresholds: list[float]) -> pd.DataFrame:
    """Skip trades whose aligned breadth at entry is below the threshold."""
    out = []
    for tag in ARMS:
        arm = trades[trades["tag"] == tag].merge(
            feat[["signal_id", "breadth_aligned"]], on="signal_id", how="inner"
        )
        if arm.empty:
            continue
        base_pnl = arm["net_pnl"].sum()
        base_n = len(arm)
        base_win = (arm["net_r"] > 0).mean()
        base_r = arm["net_r"].mean()
        for th in thresholds:
            kept = arm[arm["breadth_aligned"] >= th]
            out.append({
                "arm": tag,
                "threshold": th,
                "kept": len(kept),
                "skipped": base_n - len(kept),
                "pnl": kept["net_pnl"].sum(),
                "delta": kept["net_pnl"].sum() - base_pnl,
                "win_rate": (kept["net_r"] > 0).mean() if len(kept) else np.nan,
                "avg_r": kept["net_r"].mean() if len(kept) else np.nan,
                "base_pnl": base_pnl,
                "base_n": base_n,
                "base_win": base_win,
                "base_r": base_r,
            })
    return pd.DataFrame(out)


def simulate_band_filter(feat: pd.DataFrame, trades: pd.DataFrame,
                         bands: list[tuple[float, float]],
                         breadth_col: str = "breadth_aligned") -> pd.DataFrame:
    """Keep only trades whose entry breadth sits inside a band.

    Tests the idea that both weak participation (< lo) and exhausted moves
    (> hi) are bad, so the sweet spot is a middle band.  `breadth_col`
    selects equal-weight or free-float-weighted breadth.
    """
    out = []
    for tag in ARMS:
        arm = trades[trades["tag"] == tag].merge(
            feat[["signal_id", breadth_col]], on="signal_id", how="inner"
        ).rename(columns={breadth_col: "_breadth"})
        if arm.empty:
            continue
        base_pnl = arm["net_pnl"].sum()
        for lo, hi in bands:
            kept = arm[(arm["_breadth"] >= lo) & (arm["_breadth"] <= hi)]
            out.append({
                "arm": tag, "lo": lo, "hi": hi,
                "kept": len(kept), "skipped": len(arm) - len(kept),
                "pnl": kept["net_pnl"].sum(),
                "delta": kept["net_pnl"].sum() - base_pnl,
                "win_rate": (kept["net_r"] > 0).mean() if len(kept) else np.nan,
                "avg_r": kept["net_r"].mean() if len(kept) else np.nan,
                "base_n": len(arm), "base_pnl": base_pnl,
            })
    return pd.DataFrame(out)


def _load_path(tag: str) -> pd.DataFrame:
    path = BASE_DIR / f"live_paper_trade_log_{tag}_path.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    # The path logs are written in IST with no offset, so parse them as-is.
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    return df.dropna(subset=["ts"]).sort_values("ts")


def simulate_breadth_exit(feat: pd.DataFrame, trades: pd.DataFrame,
                          tape_by_index: dict[str, pd.DataFrame],
                          drop_pp: float, min_hold_min: int = 5,
                          breadth_col: str = "breadth_aligned",
                          tape_col: str = "breadth_up") -> pd.DataFrame:
    """Exit when aligned breadth falls `drop_pp` below its entry value.

    Only triggers while the option is not in profit (premium <= entry), so it
    cannot cut a winner that is simply pausing.  Premium is taken from the
    recorded 30-second path.  `breadth_col` / `tape_col` select equal-weight
    or free-float-weighted breadth.
    """
    out = []
    for tag in ARMS:
        arm = trades[trades["tag"] == tag]
        paths = _load_path(tag)
        if arm.empty or paths.empty:
            continue
        for _, tr in arm.iterrows():
            f = feat[feat["signal_id"] == tr["signal_id"]]
            if f.empty:
                continue
            f = f.iloc[0]
            entry = pd.Timestamp(tr["entry_time"])
            d = int(f["dir"])
            tape = tape_by_index.get(tr["index"])
            if tape is None:
                continue
            sub = paths[paths["trade_id"] == tr.get("trade_id")]
            if sub.empty:
                continue
            actual_exit = pd.Timestamp(tr["exit_time"])
            b0 = f[breadth_col]
            trig = None
            # A 5-minute bar's breadth is only known at its close (ts + 5m).
            for ts, row in tape[(tape.index >= entry + timedelta(minutes=min_hold_min)) &
                                (tape.index + timedelta(minutes=5) < actual_exit)].iterrows():
                bal = row[tape_col] if d > 0 else 1.0 - row[tape_col]
                if b0 - bal >= drop_pp:
                    known_at = ts + timedelta(minutes=5)
                    ticks = sub[(sub["ts"] >= known_at) & (sub["ts"] < actual_exit)]
                    if not ticks.empty:
                        trig = (ticks.iloc[0]["ts"], float(ticks.iloc[0]["premium"]))
                    break
            if trig is None:
                out.append({"tag": tag, "trade_id": tr.get("trade_id"),
                            "signal_id": tr["signal_id"], "triggered": False,
                            "pnl": tr["net_pnl"], "delta": 0.0})
                continue
            exit_ts, exit_prem = trig
            entry_prem = float(tr["entry_premium"])
            gross = float(tr.get("gross_pnl", np.nan))
            actual_exit_prem = float(tr["exit_premium"])
            if not np.isfinite(gross) or actual_exit_prem == entry_prem:
                qty = np.nan
            else:
                qty = gross / (actual_exit_prem - entry_prem)
            if not np.isfinite(qty) or qty <= 0:
                out.append({"tag": tag, "trade_id": tr.get("trade_id"),
                            "signal_id": tr["signal_id"], "triggered": False,
                            "pnl": tr["net_pnl"], "delta": 0.0})
                continue
            new_gross = (exit_prem - entry_prem) * qty
            new_pnl = new_gross - float(tr.get("fees", 0) or 0)
            out.append({"tag": tag, "trade_id": tr.get("trade_id"),
                        "signal_id": tr["signal_id"], "triggered": True,
                        "exit_ts": exit_ts, "exit_prem": exit_prem,
                        "pnl": new_pnl, "delta": new_pnl - tr["net_pnl"]})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", help="first trade date YYYY-MM-DD (default: earliest in logs)")
    ap.add_argument("--end", help="last trade date YYYY-MM-DD (default: latest in logs)")
    ap.add_argument("--refresh", action="store_true", help="re-download market data")
    ap.add_argument("--report-file", help="also write the report to this file")
    args = ap.parse_args()

    trades = load_trades()
    if trades.empty:
        sys.exit("No trade logs found.")
    sig = unique_signals(trades)
    start = pd.Timestamp(args.start).date() if args.start else sig["entry_time"].min().date()
    end = pd.Timestamp(args.end).date() if args.end else sig["entry_time"].max().date()
    sig = sig[(sig["entry_time"].dt.date >= start) & (sig["entry_time"].dt.date <= end)].copy()

    lines: list[str] = []

    def p(s: str = "") -> None:
        lines.append(s)

    p("=" * 100)
    p("CONSTITUENT BREADTH ANALYSIS — Mother Candle paper trades")
    p(f"Window: {start} to {end}   |   unique signals: {len(sig)}   |   "
      f"generated {datetime.now(IST):%d-%b-%Y %H:%M} IST")
    p("=" * 100)

    # ---- market data ----
    tapes: dict[str, pd.DataFrame] = {}
    panels: dict[str, pd.DataFrame] = {}
    weights: dict[str, pd.Series] = {}
    coverage = {}
    symbols_by_index = {
        idx: fetch_constituents(idx, refresh=args.refresh)
        for idx in ("NIFTY", "BANKNIFTY")
        if idx in set(sig["index"].astype(str))
    }
    all_symbols = sorted({s for syms in symbols_by_index.values() for s in syms})
    float_shares = fetch_float_shares(all_symbols, refresh=args.refresh)
    for index, symbols in symbols_by_index.items():
        print(f"Preparing {index} breadth ...", file=sys.stderr)
        intra, daily = load_prices(index, symbols, start, end, refresh=args.refresh)
        ff_w = build_ff_weights(index, symbols, float_shares, intra)
        weights[index] = ff_w
        tape = build_breadth(intra, daily, symbols, HEAVYWEIGHTS.get(index, []),
                             ff_weights=ff_w)
        tapes[index] = tape
        panels[index] = build_chg_panel(intra, daily, symbols)
        coverage[index] = {
            "symbols": len(symbols),
            "downloaded": intra["symbol"].nunique(),
            "weighted": int(ff_w.notna().sum()),
            "bars": len(tape),
            "days": tape["day"].nunique() if not tape.empty else 0,
        }

    p("\nDATA COVERAGE (Yahoo 5-minute breadth: equal-weight + free-float weighted)")
    p("-" * 100)
    p(f"{'Index':<12}{'Constituents':>14}{'With data':>12}{'Weighted':>10}"
      f"{'5m bars':>10}{'Days':>7}")
    for idx, c in coverage.items():
        p(f"{idx:<12}{c['symbols']:>14}{c['downloaded']:>12}{c['weighted']:>10}"
          f"{c['bars']:>10}{c['days']:>7}")

    p("\nFREE-FLOAT MARKET-CAP WEIGHTS (float shares x last close, normalised)")
    p("-" * 100)
    p("  Source: free-float share counts (Yahoo/NSE shareholding data) x latest price.")
    p("  Not the official NSE published weights (NSE API is blocked from this host);")
    p("  audit CSVs: .cache/constituents/ff_weights_*.csv")
    for idx, w in weights.items():
        top = w.sort_values(ascending=False).head(5)
        top_s = ", ".join(f"{s} {v*100:.1f}%" for s, v in top.items())
        p(f"  {idx:<11} {top_s}")

    feat = attach_features(sig, tapes)
    if feat.empty:
        sys.exit("Could not align any trades to the breadth tape.")

    # ---- entry context per signal ----
    p("\nENTRY CONTEXT PER SIGNAL  (breadth = % of constituents moving in trade direction)")
    p("-" * 100)
    p("  Breadth = equal-weight % aligned | FFbrd = free-float-weighted % aligned")
    hdr = (f"{'Date':<11} {'Time':<5} {'Index':<10}{'Dir':<4}"
           f"{'Breadth':>8}{'FFbrd':>8}{'Heavy':>8}{'Mom15':>8}{'Disp':>7}"
           f"{'Arm':>6}{'NetR':>8}  Outcome")
    p(hdr)
    p("-" * 100)
    for _, r in feat.sort_values("entry_time").iterrows():
        t = pd.Timestamp(r["entry_time"])
        reason = str(r.get("exit_reason", ""))[:19]
        p(f"{t:%d-%b-%Y} {t:%H:%M} {str(r['index']):<10}{str(r['option_type']):<4}"
          f"{r['breadth_aligned']*100:>7.1f}%{r['breadth_ff_aligned']*100:>7.1f}%"
          f"{r['heavy_aligned']*100:>7.1f}%{r['mom15_aligned']*100:>7.1f}%"
          f"{r['disp']*100:>6.2f}%{str(r['tag']):>6}{fmt_r(r['net_r']):>8}  {reason}")

    # ---- which constituents were driving the move ----
    p("\nCONSTITUENT LEADERS / LAGGARDS AT ENTRY (move vs previous close)")
    p("-" * 100)
    p("  'With trade' = stocks moving in the option's direction; 'Against' = opposite.")
    for _, r in feat.sort_values("entry_time").iterrows():
        panel = panels.get(r["index"])
        if panel is None or panel.empty or r["feat_ts"] not in panel.index:
            continue
        row = panel.loc[r["feat_ts"]].dropna()
        if row.empty:
            continue
        d = int(r["dir"])
        aligned = (row * d).sort_values(ascending=False)
        top = ", ".join(f"{s} {row[s]*100:+.1f}%" for s in aligned.index[:3])
        bot = ", ".join(f"{s} {row[s]*100:+.1f}%" for s in aligned.index[-3:])
        t = pd.Timestamp(r["entry_time"])
        p(f"  {t:%d-%b %H:%M} {str(r['index']):<10}{str(r['option_type']):<4}"
          f"with: {top}")
        p(f"  {'':<22}{'':<14}against: {bot}")

    # ---- winners vs losers ----
    p("\nWINNERS vs LOSERS — what the constituents were doing at entry")
    p("-" * 100)
    feat["win"] = feat["net_r"] > 0
    cols = [
        ("breadth_aligned", "Entry breadth (equal)"),
        ("breadth_ff_aligned", "Entry breadth (FF-wt)"),
        ("heavy_aligned", "Heavyweight move"),
        ("mom15_aligned", "Mom15 (equal)"),
        ("mom15_ff_aligned", "Mom15 (FF-wt)"),
        ("disp", "Dispersion"),
    ]
    p(f"{'Metric':<24}{'Winners':>12}{'Losers':>12}{'All':>12}")
    for c, label in cols:
        w = feat.loc[feat["win"], c].mean()
        l = feat.loc[~feat["win"], c].mean()
        a = feat[c].mean()
        if c == "disp":
            p(f"{label:<24}{w*100:>11.2f}%{l*100:>11.2f}%{a*100:>11.2f}%")
        else:
            p(f"{label:<24}{fmt_pct(w):>12}{fmt_pct(l):>12}{fmt_pct(a):>12}")
    p(f"{'Trades':<24}{int(feat['win'].sum()):>12}{int((~feat['win']).sum()):>12}{len(feat):>12}")

    # ---- breadth buckets ----
    for title, col in (("EQUAL-WEIGHT ENTRY BREADTH BUCKETS -> OUTCOME", "breadth_aligned"),
                       ("FREE-FLOAT-WEIGHTED ENTRY BREADTH BUCKETS -> OUTCOME", "breadth_ff_aligned")):
        p(f"\n{title}")
        p("-" * 100)
        bt = bucket_table(feat, col, [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
        if not bt.empty:
            p(f"{'Aligned breadth':<20}{'n':>5}{'Win rate':>11}{'Avg R':>10}{'Total R':>10}")
            for idx, row in bt.iterrows():
                p(f"{str(idx):<20}{int(row['n']):>5}{row['win_rate']*100:>10.1f}%"
                  f"{row['avg_r']:>+10.3f}{row['total_r']:>+10.2f}")

    # ---- rank correlations ----
    p("\nRANK CORRELATION WITH TRADE OUTCOME (Spearman, signal level)")
    p("-" * 100)
    for c, label in [
        ("breadth_aligned", "entry breadth (equal-wt)"),
        ("breadth_ff_aligned", "entry breadth (FF-weighted)"),
        ("heavy_aligned", "heavyweight move"),
        ("mom15_aligned", "15-min momentum (equal-wt)"),
        ("mom15_ff_aligned", "15-min momentum (FF-wt)"),
        ("disp", "cross-sectional dispersion"),
        ("breadth_drop_post", "post-entry give-back (equal-wt)"),
        ("breadth_ff_drop_post", "post-entry give-back (FF-wt)"),
    ]:
        sub = feat[[c, "net_r"]].dropna()
        if len(sub) >= 5:
            # Spearman = Pearson on ranks (scipy is not installed)
            rho = sub[c].rank().corr(sub["net_r"].rank())
            p(f"  {label:<34} rho = {rho:+.2f}   (n={len(sub)})")

    # ---- post-entry trajectory ----
    for title, prefix in (("POST-ENTRY BREADTH TRAJECTORY — EQUAL-WEIGHT", "breadth_aligned"),
                          ("POST-ENTRY BREADTH TRAJECTORY — FREE-FLOAT WEIGHTED", "breadth_ff_aligned")):
        p(f"\n{title}")
        p("-" * 100)
        traj_cols = [prefix, prefix + "_+5", prefix + "_+10",
                     prefix + "_+15", prefix + "_+30", prefix + "_min"]
        p(f"{'Group':<12}" + "".join(f"{c.replace(prefix, 't'):>9}" for c in traj_cols))
        for label, mask in (("Winners", feat["win"]), ("Losers", ~feat["win"]),
                            ("All", pd.Series(True, index=feat.index))):
            vals = [feat.loc[mask, c].mean() for c in traj_cols]
            p(f"{label:<12}" + "".join(f"{fmt_pct(v):>9}" for v in vals))

    # deterioration before stop (equal and FF)
    for label_w, col, min_col in (
        ("equal-weight", "breadth_drop_post", "breadth_aligned_min"),
        ("FF-weighted", "breadth_ff_drop_post", "breadth_ff_aligned_min"),
    ):
        losers = feat[~feat["win"]].dropna(subset=[col])
        winners = feat[feat["win"]].dropna(subset=[col])
        if len(losers) and len(winners):
            p(f"\n  Breadth give-back after entry — {label_w} (entry breadth - post-entry min):")
            p(f"    Losers : median {losers[col].median()*100:.1f} pp   "
              f"mean {losers[col].mean()*100:.1f} pp")
            p(f"    Winners: median {winners[col].median()*100:.1f} pp   "
              f"mean {winners[col].mean()*100:.1f} pp")
            det = ((losers[min_col] < 0.40).mean()) * 100
            detw = ((winners[min_col] < 0.40).mean()) * 100
            p(f"    Share of trades where aligned breadth fell below 40% before exit:")
            p(f"      Losers {det:.0f}%   Winners {detw:.0f}%")

    # ---- filter simulation ----
    p("\nFILTER SIMULATION — skip trades with weak aligned breadth at entry")
    p("-" * 100)
    fs = simulate_filter(feat, trades, [0.30, 0.40, 0.50, 0.60])
    if not fs.empty:
        p(f"{'Arm':<6}{'Threshold':>10}{'Kept':>7}{'Skipped':>9}{'Net P&L':>12}"
          f"{'Delta':>12}{'Win rate':>10}{'Avg R':>9}")
        for arm in ARMS:
            sub = fs[fs["arm"] == arm]
            if sub.empty:
                continue
            base = sub.iloc[0]
            p(f"{arm:<6}{'baseline':>10}{int(base['base_n']):>7}{0:>9}"
              f"{base['base_pnl']:>+12,.0f}{0:>+12,.0f}"
              f"{base['base_win']*100:>9.1f}%{base['base_r']:>+9.3f}")
            for _, r in sub.iterrows():
                p(f"{'':<6}{r['threshold']*100:>9.0f}%{int(r['kept']):>7}{int(r['skipped']):>9}"
                  f"{r['pnl']:>+12,.0f}{r['delta']:>+12,.0f}"
                  f"{r['win_rate']*100:>9.1f}%{r['avg_r']:>+9.3f}")

    # ---- band filter (avoid weak participation and exhausted moves) ----
    p("\nBAND FILTER SIMULATION — trade only when entry breadth is in a middle band")
    p("-" * 100)
    p("  Weak participation (< lo) and exhausted moves (> hi) are both skipped.")
    bands = [(0.40, 1.00), (0.40, 0.80), (0.45, 0.75), (0.50, 0.75), (0.50, 0.70)]
    for label, col in (("EQUAL-WEIGHT BREADTH", "breadth_aligned"),
                       ("FREE-FLOAT-WEIGHTED BREADTH", "breadth_ff_aligned")):
        p(f"  --- {label} ---")
        bfs = simulate_band_filter(feat, trades, bands, breadth_col=col)
        if bfs.empty:
            continue
        p(f"{'Arm':<6}{'Band':>12}{'Kept':>7}{'Skipped':>9}{'Net P&L':>12}"
          f"{'Delta':>12}{'Win rate':>10}{'Avg R':>9}")
        for arm in ARMS:
            sub = bfs[bfs["arm"] == arm]
            if sub.empty:
                continue
            for _, r in sub.iterrows():
                wr = f"{r['win_rate']*100:>9.1f}%" if pd.notna(r["win_rate"]) else f"{'n/a':>10}"
                ar = f"{r['avg_r']:>+9.3f}" if pd.notna(r["avg_r"]) else f"{'n/a':>9}"
                p(f"{arm:<6}{f'{r.lo*100:.0f}-{r.hi*100:.0f}%':>12}{int(r['kept']):>7}"
                  f"{int(r['skipped']):>9}{r['pnl']:>+12,.0f}{r['delta']:>+12,.0f}"
                  f"{wr}{ar}")

    # ---- breadth exit simulation ----
    p("\nBREADTH-DETERIORATION EXIT SIMULATION (premium path, loss-side only)")
    p("-" * 100)
    p("  Rule: after a 5-minute minimum hold, exit if aligned breadth falls")
    p("  N percentage points below its entry value while the option is not in profit.")
    exit_rows = []
    for drop in (0.08, 0.10, 0.12, 0.15, 0.20):
        sim = simulate_breadth_exit(feat, trades, tapes, drop)
        if sim.empty:
            continue
        for arm in ARMS:
            s = sim[sim["tag"] == arm]
            if s.empty:
                continue
            # baseline = actual P&L of the trades that have a recorded path
            actual = trades[(trades["tag"] == arm) &
                            (trades["trade_id"].isin(s["trade_id"]))]["net_pnl"].sum()
            base = float(actual)
            exit_rows.append({
                "drop": drop, "arm": arm,
                "triggered": int(s["triggered"].sum()), "n": len(s),
                "pnl": s["pnl"].sum(), "delta": s["pnl"].sum() - base,
                "base": base,
            })
    if exit_rows:
        p(f"{'Drop':>6}{'Arm':>6}{'Triggered':>11}{'Trades':>8}{'Net P&L':>13}{'Delta':>13}")
        for r in exit_rows:
            p(f"{r['drop']*100:>5.0f}%{r['arm']:>6}{r['triggered']:>11}{r['n']:>8}"
              f"{r['pnl']:>+13,.0f}{r['delta']:>+13,.0f}")

        # transparency: which trades the 20pp rule would have cut, and when
        detail = simulate_breadth_exit(feat, trades, tapes, 0.20)
        trig = detail[detail["triggered"]] if not detail.empty else pd.DataFrame()
        if not trig.empty:
            p("\n  Trades the 20pp rule would have exited early:")
            p(f"  {'Arm':<6}{'Signal':<24}{'Entry':<12}{'Sim exit':<10}"
              f"{'Actual P&L':>12}{'Rule P&L':>11}{'Delta':>11}  Actual exit")
            for _, t in trig.sort_values("signal_id").iterrows():
                meta = trades[(trades["tag"] == t["tag"]) &
                              (trades["signal_id"] == t["signal_id"])].iloc[0]
                et = pd.Timestamp(meta["entry_time"])
                st = pd.Timestamp(t["exit_ts"]) if "exit_ts" in t and pd.notna(t.get("exit_ts")) else None
                p(f"  {t['tag']:<6}{str(t['signal_id']):<24}{et:%d-%b %H:%M}  "
                  f"{(st.strftime('%H:%M') if st is not None else 'n/a'):<10}"
                  f"{meta['net_pnl']:>+12,.0f}{t['pnl']:>+11,.0f}{t['delta']:>+11,.0f}"
                  f"  {str(meta['exit_reason'])[:28]}")

    # ---- free-float-weighted breadth exit simulation ----
    p("\n  Free-float-weighted breadth exit (same loss-side rule):")
    ff_rows = []
    for drop in (0.10, 0.15, 0.20):
        sim = simulate_breadth_exit(feat, trades, tapes, drop,
                                    breadth_col="breadth_ff_aligned",
                                    tape_col="breadth_up_ff")
        if sim.empty:
            continue
        for arm in ARMS:
            s = sim[sim["tag"] == arm]
            if s.empty:
                continue
            actual = trades[(trades["tag"] == arm) &
                            (trades["trade_id"].isin(s["trade_id"]))]["net_pnl"].sum()
            ff_rows.append({
                "drop": drop, "arm": arm,
                "triggered": int(s["triggered"].sum()), "n": len(s),
                "pnl": s["pnl"].sum(), "delta": s["pnl"].sum() - float(actual),
            })
    if ff_rows:
        p(f"{'Drop':>6}{'Arm':>6}{'Triggered':>11}{'Trades':>8}{'Net P&L':>13}{'Delta':>13}")
        for r in ff_rows:
            p(f"{r['drop']*100:>5.0f}%{r['arm']:>6}{r['triggered']:>11}{r['n']:>8}"
              f"{r['pnl']:>+13,.0f}{r['delta']:>+13,.0f}")

    # ---- takeaways ----
    p("\nREAD-OUT")
    p("-" * 100)
    p("  * Entry breadth is NOT simply 'higher is better'. In this sample the")
    p("    strongest readings (>75-80% of constituents already moving your way)")
    p("    did worst: the move was late and mean-reverted. The middle band")
    p("    (roughly 50-70%) did best. Check the bucket table for the current split.")
    p("  * Heavyweight moves were almost identical for winners and losers, so the")
    p("    signal comes from breadth across constituents, not the index giants.")
    p("  * Losers gave back more breadth after entry than winners (see the")
    p("    give-back line). A breadth-deterioration exit cut several -1R stops to")
    p("    roughly -0.3R to -0.6R in the simulation; the effect grows as the")
    p("    threshold tightens, which is a classic overfitting warning sign.")
    p("  * Use the 15pp exit as the conservative candidate and the band filter as")
    p("    an entry overlay, then forward-test both in paper before changing the")
    p("    live unit. Do not hard-code the 8pp threshold from this sample.")
    p("  * Equal-weight vs free-float-weighted: the FF line shows whether the")
    p("    large index drivers lead or lag the broad tail. In this sample the")
    p("    FF-weighted middle-band filter was stronger (45-75% kept more edge),")
    p("    while the equal-weight line had the stronger entry correlation and")
    p("    breadth-deterioration exit signal (FF exit deltas were much weaker).")
    p("    So FF weights help the entry gate; equal-weight helps the exit.")
    p("  * Everything here is in-sample on ~30 signals from ~3 weeks. Treat it as")
    p("    a hypothesis to validate, not as a proven rule.")

    report = "\n".join(lines)
    print(report)
    if args.report_file:
        Path(args.report_file).write_text(report + "\n")
        print(f"\nSaved to {args.report_file}")


if __name__ == "__main__":
    main()
