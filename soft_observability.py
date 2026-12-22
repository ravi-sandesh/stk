#!/usr/bin/env python3
"""Soft, log-only market observability helpers for expE.

Everything in this module is observational and fail-open: it never raises to
the caller (the live bot wraps each call) and never gates entries/exits.

Included practices (all soft):

  * Daily advance-decline line / McClellan oscillator / 52-week new highs and
    lows computed from the cached daily constituent closes.
  * Option positioning: put/call OI ratio (PCR) and a Black-Scholes gamma
    exposure proxy (VIX used as the IV proxy, since Kite quotes do not carry
    greeks or IV).
  * FII/DII daily net cash flows from the public NSE endpoint, cached to disk
    (Kite Connect has no FII/DII flow feed).
  * Expiry-day and semi-annual index-rebalance calendar context.
"""
from __future__ import annotations

import http.cookiejar
import json
import logging
import math
import time
import urllib.request
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FLOW_CACHE = BASE_DIR / ".cache" / "flows" / "fii_dii.json"
NSE_HOME_URL = "https://www.nseindia.com"
NSE_FII_DII_URL = "https://www.nseindia.com/api/fiidiiTradeReact"
FLOW_REFRESH_SECONDS = 6 * 3600


def now_ist() -> datetime:
    return datetime.now(IST).replace(tzinfo=None)


def _as_date(value) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        ts = __import__("pandas").to_datetime(value)
        if hasattr(ts, "date"):
            return ts.date()
    except Exception:
        pass
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except Exception:
        return None


def _parse_cr(value) -> Optional[float]:
    """Parse a numeric NSE field that may use commas or blanks."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    text = str(value).strip().replace(",", "")
    if not text or text in ("-", "--", "NA", "N/A", "null", "None"):
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _parse_nse_date(value) -> str:
    text = str(value or "").strip()
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d", "%d %b %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return text


def parse_fii_dii_payload(payload) -> dict:
    """Normalise the NSE fiidiiTradeReact payload into a compact snapshot."""
    rows = []
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            rows = data
    fii: dict = {}
    dii: dict = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        cat = str(row.get("category") or "").upper()
        entry = {
            "date": _parse_nse_date(row.get("date") or row.get("tradeDate")),
            "buy_cr": _parse_cr(row.get("buyValue")),
            "sell_cr": _parse_cr(row.get("sellValue")),
            "net_cr": _parse_cr(row.get("netValue")),
        }
        if entry["net_cr"] is None and entry["buy_cr"] is not None \
                and entry["sell_cr"] is not None:
            entry["net_cr"] = entry["buy_cr"] - entry["sell_cr"]
        if "FII" in cat or "FPI" in cat:
            fii = entry
        elif "DII" in cat:
            dii = entry
    if not fii and not dii:
        return {}
    dates = [e.get("date") for e in (fii, dii) if e.get("date")]
    fii_net = fii.get("net_cr")
    dii_net = dii.get("net_cr")
    total = None
    if fii_net is not None or dii_net is not None:
        total = (fii_net or 0.0) + (dii_net or 0.0)
    return {
        "date": max(dates) if dates else "",
        "fii_net_cr": fii_net,
        "dii_net_cr": dii_net,
        "fii_dii_net_cr": total,
        "fii_buy_cr": fii.get("buy_cr"),
        "fii_sell_cr": fii.get("sell_cr"),
        "dii_buy_cr": dii.get("buy_cr"),
        "dii_sell_cr": dii.get("sell_cr"),
        "source": "nse",
    }


def _read_flow_cache(cache_path: Path) -> dict:
    try:
        if Path(cache_path).exists():
            raw = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
    except Exception:
        pass
    return {}


def _http_get_json(url: str, timeout: float, referer: str,
                   opener=None):
    headers = {
        "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": referer,
    }
    req = urllib.request.Request(url, headers=headers)
    send = opener.open if opener is not None else urllib.request.urlopen
    with send(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return json.loads(body)


def fetch_fii_dii_flows(cache_path: Path = DEFAULT_FLOW_CACHE,
                        refresh_seconds: float = FLOW_REFRESH_SECONDS,
                        timeout: float = 3.0,
                        now: Optional[datetime] = None) -> dict:
    """Best-effort daily FII/DII net cash flow snapshot, disk-cached.

    Kite Connect has no FII/DII feed, so this pulls the public NSE endpoint at
    most once per refresh window. Any network/parse failure returns the last
    cached snapshot (if any) or an empty dict; it never raises.
    """
    cache_path = Path(cache_path)
    cached = _read_flow_cache(cache_path)
    result = cached.get("result") if isinstance(cached.get("result"), dict) else {}
    fetched_epoch = cached.get("fetched_epoch")
    now_dt = now or now_ist()
    now_epoch = now_dt.timestamp()
    if result and isinstance(fetched_epoch, (int, float)) \
            and (now_epoch - float(fetched_epoch)) < refresh_seconds:
        out = dict(result)
        out["cached"] = True
        return out
    # Also accept a same-day cached snapshot even if older than refresh_seconds.
    try:
        if result and result.get("date") == now_dt.date().isoformat():
            out = dict(result)
            out["cached"] = True
            return out
    except Exception:
        pass
    try:
        # NSE often requires a session cookie from the homepage; use a cookie
        # jar for the short home -> API handshake.
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(jar))
        try:
            req = urllib.request.Request(
                NSE_HOME_URL,
                headers={
                    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) "
                                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                                   "Chrome/120.0 Safari/537.36"),
                    "Accept": "text/html,application/xhtml+xml",
                })
            with opener.open(req, timeout=timeout):
                pass
        except Exception:
            pass
        payload = _http_get_json(NSE_FII_DII_URL, timeout,
                                 f"{NSE_HOME_URL}/", opener=opener)
        parsed = parse_fii_dii_payload(payload)
        if parsed:
            parsed["fetched_at"] = now_dt.isoformat(sep=" ")
            parsed["cached"] = False
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
                tmp.write_text(json.dumps(
                    {"fetched_epoch": now_epoch, "result": parsed},
                    indent=2, sort_keys=True), encoding="utf-8")
                tmp.replace(cache_path)
            except Exception as exc:
                logging.debug("Could not write FII/DII cache: %s", exc)
            return parsed
    except Exception as exc:
        logging.debug("FII/DII fetch failed (fail-open): %s: %s",
                      type(exc).__name__, exc)
    if result:
        out = dict(result)
        out["cached"] = True
        out["stale"] = True
        return out
    return {}


def format_flows(flow: dict) -> str:
    if not flow:
        return "[FLOWS] FII/DII unavailable"
    def _fmt(v):
        return f"{v:+,.0f}cr" if isinstance(v, (int, float)) and math.isfinite(v) else "n/a"
    return (
        f"[FLOWS] {flow.get('date', 'n/a')} | FII net {_fmt(flow.get('fii_net_cr'))} | "
        f"DII net {_fmt(flow.get('dii_net_cr'))} | "
        f"combined {_fmt(flow.get('fii_dii_net_cr'))}"
        + (" (cached)" if flow.get("cached") else "")
    )


def bs_gamma(spot: float, strike: float, t_years: float, sigma: float,
             r: float = 0.065) -> float:
    """Black-Scholes gamma for a European option (calls = puts)."""
    if spot <= 0 or strike <= 0 or t_years <= 0 or sigma <= 0:
        return 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) \
        / (sigma * sqrt_t)
    return math.exp(-0.5 * d1 * d1) / (math.sqrt(2.0 * math.pi) * spot
                                       * sigma * sqrt_t)


def _unwrap_quote(item):
    if isinstance(item, (list, tuple)):
        return item[0] if item else None
    return item


def compute_option_positioning(rows: Iterable[dict], quotes: dict,
                               spot: float,
                               vix_pct: Optional[float] = None,
                               now: Optional[datetime] = None) -> Optional[dict]:
    """Compute PCR(OI) and a naive Black-Scholes gamma-exposure proxy.

    `rows` are instrument-master rows for one index/expiry with keys
    `tradingsymbol`, `strike`, `instrument_type` (CE/PE), `lot_size`, `expiry`.
    `quotes` maps `NFO:<tradingsymbol>` to a Kite quote dict (uses `oi`).

    GEX proxy (Rs crore per 1% spot move):
        sum(gamma_BS * (call_OI - put_OI) * lot_size * spot^2 * 0.01) / 1e7
    using India VIX / 100 as the implied-vol proxy because Kite does not
    expose option greeks or IV. Positive = call-OI-heavy, negative =
    put-OI-heavy (naive dealer gamma convention; observational only).
    """
    if not isinstance(quotes, dict) or not quotes:
        return None
    if spot is None or not math.isfinite(float(spot)) or float(spot) <= 0:
        return None
    spot = float(spot)
    rows = [r for r in rows if isinstance(r, dict)]
    if not rows:
        return None
    now_dt = now or now_ist()
    expiry_raw = rows[0].get("expiry")
    expiry_date = _as_date(expiry_raw)
    if expiry_date is None:
        return None
    expiry_dt = datetime.combine(expiry_date, dtime(15, 30))
    t_seconds = max((expiry_dt - now_dt).total_seconds(), 3600.0)
    t_years = t_seconds / (365.0 * 86400.0)
    sigma = (float(vix_pct) / 100.0
             if vix_pct is not None and math.isfinite(float(vix_pct))
             and float(vix_pct) > 0 else 0.15)
    sigma = max(0.05, min(1.5, sigma))
    call_oi = 0.0
    put_oi = 0.0
    gex = 0.0
    n_quoted = 0
    for r in rows:
        sym = str(r.get("tradingsymbol") or "").strip()
        key = str(r.get("key") or f"NFO:{sym}")
        item = _unwrap_quote(quotes.get(key))
        if not isinstance(item, dict):
            item = _unwrap_quote(quotes.get(sym))
        if not isinstance(item, dict):
            continue
        oi = _parse_cr(item.get("oi"))
        if oi is None:
            oi = _parse_cr(item.get("open_interest"))
        if oi is None or oi <= 0:
            continue
        try:
            strike = float(r.get("strike"))
            lot = float(r.get("lot_size") or 1)
        except (TypeError, ValueError):
            continue
        typ = str(r.get("instrument_type") or "").upper()
        gamma = bs_gamma(spot, strike, t_years, sigma)
        contrib = gamma * oi * lot * spot * spot * 0.01
        if typ == "CE":
            call_oi += oi
            gex += contrib
        elif typ == "PE":
            put_oi += oi
            gex -= contrib
        else:
            continue
        n_quoted += 1
    if n_quoted == 0 or (call_oi <= 0 and put_oi <= 0):
        return None
    return {
        "pcr_oi": (put_oi / call_oi) if call_oi > 0 else None,
        "call_oi": call_oi,
        "put_oi": put_oi,
        "gex_proxy_cr": gex / 1e7,
        "n_contracts": n_quoted,
        "sigma_pct": sigma * 100.0,
        "expiry": expiry_date.isoformat(),
        "spot": spot,
        "asof": now_dt.isoformat(sep=" "),
    }


def format_option_positioning(index: str, pos: dict) -> str:
    if not pos:
        return f"[OPTIONS] {index} positioning unavailable"
    pcr = pos.get("pcr_oi")
    gex = pos.get("gex_proxy_cr")
    parts = [f"[OPTIONS] {index}",
             f"expiry {pos.get('expiry', 'n/a')}"]
    parts.append(f"PCR(OI) {pcr:.2f}" if pcr is not None else "PCR(OI) n/a")
    if pos.get("call_oi") is not None:
        parts.append(f"call OI {pos.get('call_oi', 0):,.0f} / "
                     f"put OI {pos.get('put_oi', 0):,.0f}")
    if isinstance(gex, (int, float)) and math.isfinite(gex):
        parts.append(f"GEX proxy {gex:+,.0f}cr/1%")
    else:
        parts.append("GEX proxy n/a")
    if pos.get("n_contracts"):
        parts.append(f"(IV proxy {pos.get('sigma_pct', 0):.1f}%, "
                     f"{pos.get('n_contracts', 0)} contracts)")
    return " | ".join(parts)


def _last_business_day(year: int, month: int) -> date:
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    d = nxt - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def rebalance_window(today: date) -> dict:
    """Nifty 50 semi-annual review windows (announcement Feb/Aug, effective Mar/Sep)."""
    events = []
    for ann_month, eff_month in ((2, 3), (8, 9)):
        ann = _last_business_day(today.year, ann_month)
        eff = _last_business_day(today.year, eff_month)
        events.append((ann, "announcement"))
        events.append((eff, "effective"))
    for anchor, phase in events:
        delta = (today - anchor).days
        if phase == "announcement":
            in_window = -7 <= delta <= 0
        else:
            in_window = -7 <= delta <= 3
        if in_window:
            return {
                "rebalance_window": True,
                "rebalance_phase": phase,
                "rebalance_days": abs(delta) if phase == "announcement" else delta,
                "rebalance_date": anchor.isoformat(),
            }
    return {
        "rebalance_window": False,
        "rebalance_phase": "",
        "rebalance_days": None,
        "rebalance_date": "",
    }


def expiry_calendar(expiries: Iterable, today: Optional[date] = None) -> dict:
    """Nearest expiry, DTE and whether it is the monthly expiry."""
    today = today or now_ist().date()
    parsed = sorted({d for d in (_as_date(e) for e in expiries)
                     if d is not None and d >= today})
    if not parsed:
        return {
            "nearest_expiry": "", "days_to_expiry": None,
            "is_expiry_day": False, "is_monthly_expiry": False,
            "days_to_monthly_expiry": None,
        }
    nearest = parsed[0]
    dte = (nearest - today).days
    same_month = [e for e in parsed
                  if e.year == nearest.year and e.month == nearest.month]
    is_monthly = nearest == max(same_month) if same_month else False
    months = sorted({(e.year, e.month) for e in parsed})
    month_expiries = []
    for y, m in months:
        in_month = [e for e in parsed if e.year == y and e.month == m]
        if in_month:
            month_expiries.append(max(in_month))
    next_monthly = next((e for e in sorted(month_expiries) if e >= today), None)
    return {
        "nearest_expiry": nearest.isoformat(),
        "days_to_expiry": dte,
        "is_expiry_day": dte == 0,
        "is_monthly_expiry": is_monthly,
        "days_to_monthly_expiry": ((next_monthly - today).days
                                   if next_monthly else None),
    }


def load_index_daily_closes(index: str,
                            cache_dir: Path = Path(".cache") / "breadth_2y"
                            ) -> Optional[pd.Series]:
    """Load daily closes for an index from cached hourly data.

    Reads the cached hourly index file (idx_NSEI_*.csv / idx_NSEBANK_*.csv),
    resamples to daily closes (last close of each trading day), and returns
    a date-indexed Series. Fail-open: returns None if cache missing or
    unparseable.
    """
    ticker_map = {"NIFTY": "NSEI", "BANKNIFTY": "NSEBANK"}
    ticker = ticker_map.get(index.upper())
    if ticker is None:
        return None
    path = Path(cache_dir) / f"idx_{ticker}_*.csv"
    matches = list(Path(cache_dir).glob(path.name))
    if not matches:
        return None
    try:
        df = pd.read_csv(matches[0], parse_dates=["Datetime"])
        if df.empty or "Close" not in df.columns:
            return None
        df = df.set_index("Datetime").sort_index()
        # Daily close = last close of each day
        daily = df["Close"].resample("D").last().dropna()
        return daily
    except Exception:
        return None


def compute_gap_from_prev_close(index: str,
                                cache_dir: Path = Path(".cache") / "breadth_2y",
                                daily: Optional[pd.Series] = None,
                                today_open: Optional[float] = None,
                                prev_close: Optional[float] = None
                                ) -> Optional[dict]:
    """Compute today's gap from previous close (log-only, soft).

    Returns a dict with:
      * prev_close - previous trading day's close
      * gap_pct - (today_close - prev_close) / prev_close * 100
      * gap_pts - today_close - prev_close
      * gap_dir - "up" / "down" / "flat"

    When *today_open* and *prev_close* are supplied (live mode), the gap is
    computed from those directly. Otherwise falls back to the cached daily
    closes (backtest mode). Fail-open: returns None on any error.
    """
    # Live mode: use supplied open / prev close directly.
    if today_open is not None and prev_close is not None:
        try:
            today_open = float(today_open)
            prev_close = float(prev_close)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(prev_close) and np.isfinite(today_open)):
            return None
        gap_pts = today_open - prev_close
        gap_pct = (gap_pts / prev_close * 100.0) if prev_close else 0.0
        gap_dir = ("up" if gap_pts > 0 else "down" if gap_pts < 0 else "flat")
        return {
            "prev_close": round(prev_close, 2),
            "today_close": round(today_open, 2),
            "gap_pts": round(gap_pts, 2),
            "gap_pct": round(gap_pct, 2),
            "gap_dir": gap_dir,
        }

    # Backtest mode: fall back to cached daily closes.
    if daily is None:
        daily = load_index_daily_closes(index, cache_dir=cache_dir)
    if daily is None or len(daily) < 2:
        return None
    prev_close = float(daily.iloc[-2])
    today_close = float(daily.iloc[-1])
    if not (np.isfinite(prev_close) and np.isfinite(today_close)):
        return None
    gap_pts = today_close - prev_close
    gap_pct = (gap_pts / prev_close * 100.0) if prev_close else 0.0
    gap_dir = ("up" if gap_pts > 0 else "down" if gap_pts < 0 else "flat")
    return {
        "prev_close": round(prev_close, 2),
        "today_close": round(today_close, 2),
        "gap_pts": round(gap_pts, 2),
        "gap_pct": round(gap_pct, 2),
        "gap_dir": gap_dir,
    }


def compute_index_correlation(idx1: str, idx2: str,
                              window: int = 20,
                              cache_dir: Path = Path(".cache") / "breadth_2y"
                              ) -> Optional[dict]:
    """Rolling correlation between two index daily returns (log-only, soft).

    Loads daily closes for both indices from cached hourly data, computes
    daily returns, and returns the rolling Pearson correlation over the
    specified window (default 20 sessions). Used to gauge whether NIFTY and
    BANKNIFTY are moving together or diverging. Fail-open: returns None on
    any error or insufficient data.
    """
    d1 = load_index_daily_closes(idx1, cache_dir=cache_dir)
    d2 = load_index_daily_closes(idx2, cache_dir=cache_dir)
    if d1 is None or d2 is None:
        return None
    # Align on common dates
    common = d1.index.intersection(d2.index)
    if len(common) < window + 1:
        return None
    d1_aligned = d1.loc[common]
    d2_aligned = d2.loc[common]
    r1 = d1_aligned.pct_change().dropna()
    r2 = d2_aligned.pct_change().reindex(r1.index).dropna()
    common_idx = r1.index.intersection(r2.index)
    if len(common_idx) < window + 1:
        return None
    r1 = r1.loc[common_idx]
    r2 = r2.loc[common_idx]
    corr = r1.rolling(window=window).corr(r2).iloc[-1]
    if pd.isna(corr):
        return None
    corr_val = float(corr)
    regime = ("aligned" if corr_val > 0.5 else
              "diverged" if corr_val < -0.5 else "neutral")
    return {
        "corr": round(corr_val, 3),
        "window": window,
        "regime": regime,
        "n_obs": int(len(common_idx)),
    }
