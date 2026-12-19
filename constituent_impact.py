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

This is observational only: the live bot logs the lines on its 15-minute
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
from pathlib import Path
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / ".cache" / "constituents"
ENV_FILE = BASE_DIR / ".env"
TOKEN_FILE = BASE_DIR / "access_token.txt"
IST = ZoneInfo("Asia/Kolkata")

INDEX_WEIGHT_FILES = {
    "NIFTY": "ff_weights_nifty.csv",
    "BANKNIFTY": "ff_weights_banknifty.csv",
}

DEFAULT_TOP = 3
QUOTE_TIMEOUT_SECONDS = 10.0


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
                         top: int = DEFAULT_TOP) -> Optional[dict]:
    """Compute breadth and FF-weighted impact for one index."""
    if weights is None:
        weights = load_weights(index, weights_dir=weights_dir)
    if changes is None or changes.empty:
        return None
    merged = weights.merge(changes, on="symbol", how="inner")
    merged = merged.dropna(subset=["weight", "price", "prev_close", "chg_pct"])
    if merged.empty:
        return None
    merged["impact_pp"] = merged["weight"] * merged["chg_pct"]
    up = int((merged["chg_pct"] > 0).sum())
    n_valid = int(len(merged))
    total_w = float(weights["weight"].sum())
    covered_w = float(merged["weight"].sum())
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
        "breadth_pct": up / n_valid * 100.0,
        "n_up": up,
        "ff_move_pct": float(merged["impact_pp"].sum()),
        "top_pos": _pack(pos),
        "top_neg": _pack(neg),
        "asof": asof,
    }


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
        snap = compute_index_impact(idx, changes, weights=weights, top=top)
        if snap is not None:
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


if __name__ == "__main__":
    main()
