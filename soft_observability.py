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

# Log-only basket/index relative-value and hedge monitor defaults.
ARB_BASIS_THRESHOLD_PP = 0.25
ARB_MIN_WEIGHT_COVERAGE = 80.0
HEDGE_OTM_PCT = 5.0
HEDGE_HORIZON_DAYS = 7.0
HEDGE_BASIS_RISK_DISPERSION_PCT = 2.5
WHIPLASH_ELEVATED_SCORE = 30.0
WHIPLASH_HIGH_SCORE = 55.0
# "Major option movement" thresholds for the log-only basket-hedge review.
OPTION_MOVE_STRADDLE_PCT = 10.0
OPTION_MOVE_OI_PCT = 10.0
OPTION_MOVE_SPOT_PCT = 0.5
VOL_TIMING_RVI_FAVORABLE = 1.0
VOL_TIMING_RVI_HEADWIND = 0.5
VOL_TIMING_STRADDLE_MIN_PCT = 1.0


def _finite_float(value) -> Optional[float]:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(spot: float, strike: float, t_years: float, sigma: float,
             r: float = 0.065, is_call: bool = True) -> Optional[float]:
    """Black-Scholes European option price (fail-open: None on bad inputs)."""
    try:
        spot = float(spot)
        strike = float(strike)
        t_years = float(t_years)
        sigma = float(sigma)
    except (TypeError, ValueError):
        return None
    if (not all(math.isfinite(v) for v in (spot, strike, t_years, sigma))
            or spot <= 0 or strike <= 0 or sigma <= 0):
        return None
    if t_years <= 0:
        intrinsic = spot - strike if is_call else strike - spot
        return max(0.0, intrinsic)
    sqrt_t = math.sqrt(t_years)
    d1 = ((math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years)
          / (sigma * sqrt_t))
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-r * t_years)
    if is_call:
        price = spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2)
    else:
        price = strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
    return max(0.0, float(price))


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
    # Nearest listed strike to spot, used for the ATM straddle proxy.
    valid_strikes: list[float] = []
    for r in rows:
        try:
            s_val = float(r.get("strike"))
            if math.isfinite(s_val) and s_val > 0:
                valid_strikes.append(s_val)
        except (TypeError, ValueError):
            continue
    atm_strike = (min(valid_strikes, key=lambda s_val: abs(s_val - spot))
                  if valid_strikes else None)
    atm_ltp: dict[str, float] = {}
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
        typ = str(r.get("instrument_type") or "").upper()
        if typ not in ("CE", "PE"):
            continue
        try:
            strike = float(r.get("strike"))
            lot = float(r.get("lot_size") or 1)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(strike) or strike <= 0:
            continue
        if atm_strike is not None and abs(strike - atm_strike) < 1e-6:
            ltp = _parse_cr(item.get("last_price"))
            if ltp is None or ltp <= 0:
                bid = _parse_cr(item.get("bid"))
                ask = _parse_cr(item.get("ask"))
                if bid is not None and ask is not None and bid > 0 and ask > 0:
                    ltp = (bid + ask) / 2.0
            if ltp is not None and ltp > 0 and typ not in atm_ltp:
                atm_ltp[typ] = float(ltp)
        oi = _parse_cr(item.get("oi"))
        if oi is None:
            oi = _parse_cr(item.get("open_interest"))
        if oi is None or oi <= 0:
            continue
        gamma = bs_gamma(spot, strike, t_years, sigma)
        contrib = gamma * oi * lot * spot * spot * 0.01
        if typ == "CE":
            call_oi += oi
            gex += contrib
        elif typ == "PE":
            put_oi += oi
            gex -= contrib
        n_quoted += 1
    if n_quoted == 0 or (call_oi <= 0 and put_oi <= 0):
        return None
    atm_call = atm_ltp.get("CE")
    atm_put = atm_ltp.get("PE")
    straddle_pct = (None if atm_call is None or atm_put is None
                    else (atm_call + atm_put) / spot * 100.0)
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
        "dte_days": round(t_seconds / 86400.0, 3),
        "atm_strike": round(atm_strike, 2) if atm_strike is not None else None,
        "atm_call_ltp": round(atm_call, 2) if atm_call is not None else None,
        "atm_put_ltp": round(atm_put, 2) if atm_put is not None else None,
        "atm_straddle_pct": (round(straddle_pct, 3)
                             if straddle_pct is not None else None),
        "vix_daily_move_pct": round(sigma * 100.0 / math.sqrt(252.0), 3),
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
    straddle = _finite_float(pos.get("atm_straddle_pct"))
    if straddle is not None:
        parts.append(f"ATM straddle {straddle:.2f}%")
    if pos.get("option_move_major"):
        move_bits = []
        if _finite_float(pos.get("option_straddle_chg_pct")) is not None:
            move_bits.append(f"straddle {float(pos['option_straddle_chg_pct']):+.1f}%")
        if _finite_float(pos.get("option_oi_chg_pct")) is not None:
            move_bits.append(f"OI {float(pos['option_oi_chg_pct']):+.1f}%")
        if _finite_float(pos.get("option_spot_chg_pct")) is not None:
            move_bits.append(f"spot {float(pos['option_spot_chg_pct']):+.2f}%")
        parts.append("MAJOR option move (" + ", ".join(move_bits) + ")")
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


# --------------------------------------------------------------------------
# Main option vs constituents: relative-value / hedge / whiplash monitors
# --------------------------------------------------------------------------
def classify_option_flow(pos: Optional[dict]) -> str:
    """Coarse option-flow bias from PCR(OI), GEX proxy and OI build-up."""
    if not isinstance(pos, dict) or not pos:
        return "unknown"
    score = 0.0
    seen = False
    pcr = _finite_float(pos.get("pcr_oi"))
    if pcr is not None:
        seen = True
        if pcr <= 0.85:
            score += 1.0
        elif pcr <= 0.95:
            score += 0.4
        elif pcr >= 1.15:
            score -= 1.0
        elif pcr >= 1.05:
            score -= 0.4
    gex = _finite_float(pos.get("gex_proxy_cr"))
    if gex is not None:
        seen = True
        score += 0.3 if gex > 0 else (-0.3 if gex < 0 else 0.0)
    buildup = str(pos.get("oi_buildup") or "").strip().lower()
    buildup_score = {
        "long_build_up": 1.0,
        "short_covering": 0.5,
        "short_build_up": -1.0,
        "long_unwinding": -0.5,
    }
    if buildup in buildup_score:
        seen = True
        score += buildup_score[buildup]
    if not seen:
        return "unknown"
    if score >= 0.5:
        return "bullish"
    if score <= -0.5:
        return "bearish"
    return "neutral"


def compute_option_movement(pos: Optional[dict],
                            prev: Optional[dict] = None) -> dict:
    """Measure option-market movement between two positioning snapshots.

    Log-only and fail-open. Uses the ATM straddle premium proxy, OI build-up
    change, PCR/GEX shifts and spot change because Kite quotes do not expose
    historical IV/greeks. Marks `option_move_major` when the straddle changes
    >= 10%, total OI changes >= 10% or spot moves >= 0.5% between snapshots.
    """
    try:
        if not isinstance(pos, dict) or not pos:
            return {}
        pcr = _finite_float(pos.get("pcr_oi"))
        gex = _finite_float(pos.get("gex_proxy_cr"))
        straddle = _finite_float(pos.get("atm_straddle_pct"))
        spot = _finite_float(pos.get("spot"))
        oi_now = _finite_float(pos.get("call_oi"))
        put_now = _finite_float(pos.get("put_oi"))
        total_oi = ((oi_now or 0.0) + (put_now or 0.0)
                    if oi_now is not None or put_now is not None else None)

        straddle_chg = _finite_float(pos.get("option_straddle_chg_pct"))
        oi_chg = _finite_float(pos.get("option_oi_chg_pct"))
        if oi_chg is None:
            oi_chg = _finite_float(pos.get("oi_change_pct"))
        spot_chg = _finite_float(pos.get("option_spot_chg_pct"))
        if spot_chg is None:
            spot_chg = _finite_float(pos.get("spot_change_pct"))
        prev = prev if isinstance(prev, dict) else {}

        if straddle_chg is None and straddle is not None:
            prev_straddle = _finite_float(prev.get("atm_straddle_pct"))
            if prev_straddle and prev_straddle > 0:
                straddle_chg = (straddle - prev_straddle) / prev_straddle * 100.0
        if oi_chg is None and total_oi is not None:
            prev_call = _finite_float(prev.get("call_oi")) or 0.0
            prev_put = _finite_float(prev.get("put_oi")) or 0.0
            prev_total = prev_call + prev_put
            if prev_total > 0:
                oi_chg = (total_oi - prev_total) / prev_total * 100.0
        if spot_chg is None and spot is not None and spot > 0:
            prev_spot = _finite_float(prev.get("spot"))
            if prev_spot and prev_spot > 0:
                spot_chg = (spot - prev_spot) / prev_spot * 100.0

        prev_pcr = _finite_float(prev.get("pcr_oi"))
        prev_gex = _finite_float(prev.get("gex_proxy_cr"))
        pcr_chg = (pcr - prev_pcr) if pcr is not None and prev_pcr is not None else None
        gex_chg = (gex - prev_gex) if gex is not None and prev_gex is not None else None

        reasons: list[str] = []
        if straddle_chg is not None and abs(straddle_chg) >= OPTION_MOVE_STRADDLE_PCT:
            reasons.append(f"straddle_{'up' if straddle_chg > 0 else 'down'}")
        if oi_chg is not None and abs(oi_chg) >= OPTION_MOVE_OI_PCT:
            reasons.append(f"oi_{'up' if oi_chg > 0 else 'down'}")
        if spot_chg is not None and abs(spot_chg) >= OPTION_MOVE_SPOT_PCT:
            reasons.append(f"spot_{'up' if spot_chg > 0 else 'down'}")

        if straddle_chg is None:
            straddle_dir = "unknown"
        elif straddle_chg >= 2.0:
            straddle_dir = "expansion"
        elif straddle_chg <= -2.0:
            straddle_dir = "contraction"
        else:
            straddle_dir = "flat"
        return {
            "option_straddle_chg_pct": (round(straddle_chg, 3)
                                        if straddle_chg is not None else None),
            "option_oi_chg_pct": (round(oi_chg, 3)
                                  if oi_chg is not None else None),
            "option_spot_chg_pct": (round(spot_chg, 3)
                                    if spot_chg is not None else None),
            "option_pcr_chg": round(pcr_chg, 3) if pcr_chg is not None else None,
            "option_gex_chg_cr": round(gex_chg, 1) if gex_chg is not None else None,
            "option_straddle_direction": straddle_dir,
            "option_move_major": bool(reasons),
            "option_move_reasons": ",".join(reasons),
        }
    except Exception:
        return {}


def classify_gex_regime(gex_proxy_cr) -> str:
    """Sign-based GEX proxy regime (log-only).

    Returns "positive", "negative" or "neutral" (zero). Returns "" when the
    proxy is unavailable so missing data is never mistaken for a neutral book.
    """
    val = _finite_float(gex_proxy_cr)
    if val is None:
        return ""
    if val > 0:
        return "positive"
    if val < 0:
        return "negative"
    return "neutral"


def classify_vol_timing(*, realized_vs_implied=None,
                        option_straddle_pct=None) -> dict:
    """Log-only volatility-timing soft signal for long-premium trades.

    Both CE (LONG) and PE (SHORT) breakout trades buy option premium, so the
    volatility-timing read is direction-agnostic:

      * realized_vs_implied >= 1.0  -> +1 favorable (realized vol is paying
        for implied/theta)
      * realized_vs_implied < 0.5   -> -1 headwind (premium decay dominates)
      * option_straddle_pct >= 1.0% -> +1 favorable (IV not compressed)
      * option_straddle_pct < 1.0%  -> -1 headwind (low IV / theta drag)

    Returns vol_timing_signal (POSITIVE / NEGATIVE / NEUTRAL), score and
    reasons. Missing inputs contribute 0 and fail open to NEUTRAL. This is
    observational only: it is logged on every signal and never gates entries
    or exits until 20-30 live days validate its buckets.
    """
    score = 0
    reasons: list[str] = []

    rvi = _finite_float(realized_vs_implied)
    if rvi is not None:
        if rvi >= VOL_TIMING_RVI_FAVORABLE:
            score += 1
            reasons.append("realized_ge_implied(+favorable)")
        elif rvi < VOL_TIMING_RVI_HEADWIND:
            score -= 1
            reasons.append("realized_lt_implied(-headwind)")
        else:
            reasons.append("realized_between_0.5_and_1.0(neutral)")

    straddle = _finite_float(option_straddle_pct)
    if straddle is not None:
        if straddle >= VOL_TIMING_STRADDLE_MIN_PCT:
            score += 1
            reasons.append("straddle_iv_adequate(+favorable)")
        else:
            score -= 1
            reasons.append("straddle_iv_compressed(-headwind)")

    label = "NEUTRAL"
    if score >= 1:
        label = "POSITIVE"
    elif score <= -1:
        label = "NEGATIVE"

    return {
        "vol_timing_signal": label,
        "vol_timing_score": float(score),
        "vol_timing_reasons": ";".join(reasons) if reasons else "none",
    }


def compute_vix_change_pct(vix_pct=None, prev_close=None) -> Optional[float]:
    """India VIX percent change vs the previous session close (log-only)."""
    vix = _finite_float(vix_pct)
    prev = _finite_float(prev_close)
    if vix is None or prev is None or prev <= 0:
        return None
    pct = (vix - prev) / prev * 100.0
    return round(pct, 3) if math.isfinite(pct) else None


def compute_vix1d_proxy(vix_pct=None, straddle_pct=None,
                        dte_days=None) -> dict:
    """Daily expected-move proxy from ATM straddle or VIX / sqrt(252).

    Prefers the ATM straddle percentage (divided by sqrt(max(dte, 1)) so a
    multi-day expiry is scaled to a one-day move); falls back to
    India VIX / sqrt(252). Log-only and fail-open.
    """
    straddle = _finite_float(straddle_pct)
    if straddle is not None and straddle > 0:
        dte = _finite_float(dte_days)
        if dte is not None and dte > 1.0:
            value = straddle / math.sqrt(dte)
            source = "atm_straddle_daily_scaled"
        else:
            value = straddle
            source = "atm_straddle_daily"
        if math.isfinite(value) and value > 0:
            return {"vix1d_proxy": round(value, 3),
                    "vix1d_source": source}
    vix = _finite_float(vix_pct)
    if vix is not None and vix > 0:
        value = vix / math.sqrt(252.0)
        if math.isfinite(value) and value > 0:
            return {"vix1d_proxy": round(value, 3),
                    "vix1d_source": "vix_sqrt252"}
    return {"vix1d_proxy": None, "vix1d_source": ""}


def compute_vwap_proxy(intraday=None, spot=None) -> dict:
    """Session TWAP proxy from the bot's 15-minute index candles (log-only).

    Kite spot-index candles carry no volume, so this is a clearly labelled
    time-weighted average price (typical price = (H+L+C)/3 across today's
    bars), not a true volume-weighted futures VWAP. Returns the distance of
    `spot` from the proxy, the side label and the proxy value. Fail-open:
    missing/empty inputs return None/empty fields.
    """
    out = {"spot_vs_vwap_pct": None, "vwap_side": "", "vwap_proxy": "",
           "vwap_proxy_value": None}
    try:
        if intraday is None or getattr(intraday, "empty", True):
            return out
        if not {"high", "low", "close"}.issubset(set(intraday.columns)):
            return out
        idx = pd.to_datetime(intraday.index, errors="coerce")
        if len(idx) == 0 or pd.isna(idx[-1]):
            return out
        last_day = idx[-1].date()
        mask = np.array([not pd.isna(ts) and ts.date() == last_day
                         for ts in idx])
        day = intraday.iloc[np.flatnonzero(mask)]
        if day.empty:
            return out
        highs = pd.to_numeric(day["high"], errors="coerce")
        lows = pd.to_numeric(day["low"], errors="coerce")
        closes = pd.to_numeric(day["close"], errors="coerce")
        typical = ((highs + lows + closes) / 3.0).dropna()
        if typical.empty:
            return out
        twap = float(typical.mean())
        if not math.isfinite(twap) or twap <= 0:
            return out
        ref = _finite_float(spot)
        if ref is None or ref <= 0:
            valid_closes = closes.dropna()
            ref = (float(valid_closes.iloc[-1])
                   if not valid_closes.empty else None)
        if ref is None or ref <= 0:
            return out
        pct = (ref - twap) / twap * 100.0
        if not math.isfinite(pct):
            return out
        out.update({
            "spot_vs_vwap_pct": round(pct, 4),
            "vwap_side": ("above" if pct > 0
                          else "below" if pct < 0 else "at"),
            "vwap_proxy": "spot_twap_15m_session",
            "vwap_proxy_value": round(twap, 2),
        })
    except Exception:
        pass
    return out


def compute_wick_rejection_ratio(open_px, high, low, close,
                                 side: str) -> Optional[float]:
    """Adverse-wick share of the signal candle range (log-only).

    For LONG breakouts this is the upper shadow (high - body top) / range; for
    SHORT breakouts it is the lower shadow (body bottom - low) / range. A
    higher value means more of the candle was given back as a wick against the
    breakout direction. Fail-open: None on missing or zero-range candles.
    """
    o = _finite_float(open_px)
    h = _finite_float(high)
    l = _finite_float(low)
    c = _finite_float(close)
    if o is None or h is None or l is None or c is None:
        return None
    rng = h - l
    if rng <= 0:
        return None
    side_u = str(side or "").upper()
    if side_u == "LONG":
        wick = h - max(o, c)
    elif side_u == "SHORT":
        wick = min(o, c) - l
    else:
        return None
    ratio = max(0.0, min(1.0, wick / rng))
    return round(ratio, 4)


def compute_volume_ratio(bar_volume, avg_volume) -> Optional[float]:
    """Signal-bar volume divided by the prior-bar average (log-only)."""
    bar = _finite_float(bar_volume)
    avg = _finite_float(avg_volume)
    if bar is None or avg is None or avg <= 0:
        return None
    ratio = bar / avg
    return round(ratio, 4) if math.isfinite(ratio) else None


def compute_confirmation_flags(close_count=None,
                               retest_seen=None) -> dict:
    """Counterfactual entry-confirmation pass flags (log-only)."""
    second = None
    try:
        if close_count is not None and math.isfinite(float(close_count)):
            second = float(close_count) >= 2.0
    except (TypeError, ValueError):
        second = None
    retest = bool(retest_seen) if retest_seen is not None else None
    return {
        "would_pass_second_close": second,
        "would_pass_retest": retest,
    }


def compute_basis_arbitrage(
    index: str,
    snap: Optional[dict],
    pos: Optional[dict] = None,
    *,
    index_spot: Optional[float] = None,
    prev_close: Optional[float] = None,
    index_day_chg_pct: Optional[float] = None,
    vix_pct: Optional[float] = None,
    basis_threshold_pp: float = ARB_BASIS_THRESHOLD_PP,
) -> Optional[dict]:
    """Log-only index vs FF-weighted constituent basket relative-value review.

    Compares the live index day move with the free-float-weighted constituent
    basket move (`ff_move_pct` from the constituent snapshot), reports the
    basis divergence and checks whether option flow disagrees with the basket.
    This is an observational relative-value review, NOT an executable
    arbitrage: index creation/borrow, simultaneous execution and transaction
    costs are not modelled. Fail-open: returns None when inputs are unusable.
    """
    try:
        if not isinstance(snap, dict) or not snap:
            return None
        ff_move = _finite_float(snap.get("ff_move_pct"))
        if ff_move is None:
            return None
        spot = _finite_float(index_spot)
        prev = _finite_float(prev_close)
        day_chg = _finite_float(index_day_chg_pct)
        if day_chg is None and spot is not None and prev is not None and prev > 0:
            day_chg = (spot - prev) / prev * 100.0
        basis_pp = (day_chg - ff_move) if day_chg is not None else None
        coverage = _finite_float(snap.get("weight_coverage"))
        threshold = float(basis_threshold_pp)
        basis_alert = bool(
            basis_pp is not None and abs(basis_pp) >= threshold
            and (coverage is None or coverage >= ARB_MIN_WEIGHT_COVERAGE))
        if basis_pp is None:
            basis_direction = "unknown"
            opportunity = "none"
        elif basis_alert and basis_pp > 0:
            basis_direction = "index_rich"
            opportunity = "short_index_long_basket_review"
        elif basis_alert and basis_pp < 0:
            basis_direction = "index_cheap"
            opportunity = "long_index_short_basket_review"
        elif abs(basis_pp) >= threshold / 2.0:
            basis_direction = "index_rich" if basis_pp > 0 else "index_cheap"
            opportunity = "none"
        else:
            basis_direction = "aligned"
            opportunity = "none"

        flow = classify_option_flow(pos)
        breadth = _finite_float(snap.get("breadth_pct"))
        if flow == "bullish":
            if ff_move < 0 or (breadth is not None and breadth < 50.0):
                divergence = "option_bullish_basket_weak"
            else:
                divergence = "option_flow_basket_aligned"
        elif flow == "bearish":
            if ff_move > 0 or (breadth is not None and breadth > 50.0):
                divergence = "option_bearish_basket_strong"
            else:
                divergence = "option_flow_basket_aligned"
        else:
            divergence = "neutral" if flow == "neutral" else "unknown"

        vix = _finite_float(vix_pct)
        implied_daily = (vix / math.sqrt(252.0)
                         if vix is not None and vix > 0 else None)
        straddle = (_finite_float(pos.get("atm_straddle_pct"))
                    if isinstance(pos, dict) else None)
        realized_ratio = (abs(ff_move) / implied_daily
                          if implied_daily and implied_daily > 0 else None)
        basis_pts = (spot * basis_pp / 100.0
                     if spot is not None and basis_pp is not None else None)
        return {
            "index": index.upper(),
            "index_spot": round(spot, 2) if spot is not None else None,
            "index_day_chg_pct": (round(day_chg, 3)
                                  if day_chg is not None else None),
            "basket_ff_move_pct": round(ff_move, 3),
            "basis_pp": round(basis_pp, 3) if basis_pp is not None else None,
            "basis_pts": round(basis_pts, 2) if basis_pts is not None else None,
            "basis_threshold_pp": threshold,
            "basis_direction": basis_direction,
            "basis_alert": basis_alert,
            "arb_opportunity": opportunity,
            "weight_coverage_pct": (round(coverage, 1)
                                    if coverage is not None else None),
            "option_flow_bias": flow,
            "option_vs_basket_divergence": divergence,
            "option_straddle_pct": (round(straddle, 3)
                                    if straddle is not None else None),
            "option_implied_daily_pct": (round(implied_daily, 3)
                                         if implied_daily is not None else None),
            "realized_vs_implied_ratio": (round(realized_ratio, 3)
                                          if realized_ratio is not None else None),
            "dispersion_pct": (_finite_float(snap.get("dispersion_pct"))
                               if snap.get("dispersion_pct") is not None
                               else None),
            "breadth_pct": (round(breadth, 1)
                            if breadth is not None else None),
            "asof": snap.get("asof", ""),
        }
    except Exception:
        return None


def estimate_hedge_cost(
    index: str,
    spot: Optional[float],
    vix_pct: Optional[float],
    *,
    side: str = "long",
    otm_pct: float = HEDGE_OTM_PCT,
    horizon_days: float = HEDGE_HORIZON_DAYS,
) -> dict:
    """Black-Scholes insurance cost proxy for a protective index option.

    Uses India VIX / 100 as the flat IV proxy because Kite quotes do not carry
    option greeks/IV. For a long constituent basket a protective put is
    estimated; for a short basket a protective call. This is an observational
    cost proxy only, not a tradeable quote.
    """
    try:
        spot_f = _finite_float(spot)
        vix_f = _finite_float(vix_pct)
        if spot_f is None or spot_f <= 0 or vix_f is None or vix_f <= 0:
            return {}
        sigma = max(0.05, min(1.5, vix_f / 100.0))
        t_years = max(float(horizon_days), 1.0) / 365.0
        side_norm = "long" if str(side).lower().startswith("long") else "short"
        is_call = side_norm == "short"
        shift = float(otm_pct) / 100.0
        strike = spot_f * (1.0 + shift if is_call else 1.0 - shift)
        premium = bs_price(spot_f, strike, t_years, sigma, is_call=is_call)
        atm_premium = bs_price(spot_f, spot_f, t_years, sigma,
                               is_call=is_call)
        if premium is None or atm_premium is None:
            return {}
        cost_pct = premium / spot_f * 100.0
        atm_cost_pct = atm_premium / spot_f * 100.0
        expected_move_pct = sigma * math.sqrt(t_years) * 100.0
        cost_vs_expected = (cost_pct / expected_move_pct
                            if expected_move_pct > 0 else None)
        return {
            "hedge_side": side_norm,
            "hedge_instrument": "index_call" if is_call else "index_put",
            "hedge_option_type": "CE" if is_call else "PE",
            "hedge_strike": round(strike, 2),
            "hedge_premium_proxy": round(premium, 2),
            "hedge_cost_pct": round(cost_pct, 3),
            "atm_hedge_premium_proxy": round(atm_premium, 2),
            "atm_hedge_cost_pct": round(atm_cost_pct, 3),
            "hedge_expected_move_pct": round(expected_move_pct, 2),
            "hedge_cost_vs_expected": (round(cost_vs_expected, 3)
                                       if cost_vs_expected is not None else None),
            "hedge_horizon_days": round(float(horizon_days), 2),
            "hedge_otm_pct": round(float(otm_pct), 2),
        }
    except Exception:
        return {}


def evaluate_basket_hedge(
    index: str,
    snap: Optional[dict],
    pos: Optional[dict] = None,
    arb: Optional[dict] = None,
    *,
    spot: Optional[float] = None,
    vix_pct: Optional[float] = None,
    horizon_days: float = HEDGE_HORIZON_DAYS,
    otm_pct: float = HEDGE_OTM_PCT,
    option_movement: Optional[dict] = None,
) -> Optional[dict]:
    """Does a constituent basket + main index option hedge make sense?

    Log-only assessment. A long constituent basket is considered only when
    option flow is bullish AND both breadth and FF-weighted basket move agree;
    the protective instrument is a main index put (call for shorts). Verdict
    also weighs estimated insurance premium against expected move and flags
    high constituent dispersion as basis risk. Never gates trades.
    """
    try:
        if not isinstance(snap, dict) and not isinstance(arb, dict):
            return None
        snap = snap if isinstance(snap, dict) else {}
        arb = arb if isinstance(arb, dict) else {}
        flow = arb.get("option_flow_bias") or classify_option_flow(pos)
        breadth = _finite_float(snap.get("breadth_pct"))
        ff_move = _finite_float(snap.get("ff_move_pct"))
        dispersion = _finite_float(snap.get("dispersion_pct"))
        spot_f = _finite_float(spot)
        if spot_f is None:
            spot_f = _finite_float(arb.get("index_spot"))
        vix_f = _finite_float(vix_pct)
        pos_d = pos if isinstance(pos, dict) else {}
        move = option_movement if isinstance(option_movement, dict) else {}
        if not move:
            move = {k: pos_d.get(k) for k in (
                "option_move_major", "option_move_reasons",
                "option_straddle_chg_pct", "option_oi_chg_pct",
                "option_spot_chg_pct", "option_straddle_direction")
                if k in pos_d}
        move_major = bool(move.get("option_move_major"))
        move_reasons = str(move.get("option_move_reasons") or "")
        straddle_chg = _finite_float(move.get("option_straddle_chg_pct"))
        oi_chg = _finite_float(move.get("option_oi_chg_pct"))
        straddle_dir = str(move.get("option_straddle_direction") or "unknown")

        if flow == "bullish":
            option_direction = "long"
        elif flow == "bearish":
            option_direction = "short"
        else:
            option_direction = "none"

        breadth_confirms = False
        move_confirms = False
        if option_direction == "long":
            breadth_confirms = breadth is not None and breadth >= 50.0
            move_confirms = ff_move is not None and ff_move > 0.0
        elif option_direction == "short":
            breadth_confirms = breadth is not None and breadth <= 50.0
            move_confirms = ff_move is not None and ff_move < 0.0

        if option_direction == "none":
            basket_signal = "none"
        elif breadth_confirms and move_confirms:
            basket_signal = ("long_constituents" if option_direction == "long"
                             else "short_constituents")
        elif breadth_confirms or move_confirms:
            basket_signal = ("long_constituents_partial_confirm"
                             if option_direction == "long"
                             else "short_constituents_partial_confirm")
        else:
            basket_signal = ("long_constituents_wait_confirmation"
                             if option_direction == "long"
                             else "short_constituents_wait_confirmation")

        actionable = basket_signal in ("long_constituents", "short_constituents")
        hedge_instrument = ("index_put" if option_direction == "long" else
                            "index_call" if option_direction == "short" else
                            "none")
        hedge_side = option_direction if option_direction != "none" else None

        put_cost = estimate_hedge_cost(index, spot_f, vix_f, side="long",
                                       otm_pct=otm_pct,
                                       horizon_days=horizon_days)
        call_cost = estimate_hedge_cost(index, spot_f, vix_f, side="short",
                                        otm_pct=otm_pct,
                                        horizon_days=horizon_days)
        selected_cost = (put_cost if hedge_side == "long" else
                         call_cost if hedge_side == "short" else {})
        cost_pct = selected_cost.get("hedge_cost_pct")
        cost_vs_expected = selected_cost.get("hedge_cost_vs_expected")

        if dispersion is None:
            basis_risk = "unknown"
        elif dispersion >= HEDGE_BASIS_RISK_DISPERSION_PCT:
            basis_risk = "high"
        elif dispersion >= 1.5:
            basis_risk = "moderate"
        else:
            basis_risk = "low"

        if not actionable:
            verdict = ("major_option_move_wait_basket_confirmation"
                       if move_major else "no_actionable_basket_signal")
            makes_sense = False
        elif cost_pct is None:
            verdict = "candidate_cost_unavailable"
            makes_sense = False
        elif basis_risk == "high":
            verdict = "hedge_basis_risk_high"
            makes_sense = False
        elif cost_pct > 1.5:
            verdict = "hedge_expensive_wait"
            makes_sense = False
        elif cost_pct <= 0.75 and (cost_vs_expected is None
                                   or cost_vs_expected <= 1.0):
            verdict = ("hedged_basket_makes_sense_on_option_move_proxy"
                       if move_major else "hedged_basket_makes_sense_proxy")
            makes_sense = True
        else:
            verdict = "hedged_basket_marginal"
            makes_sense = True

        if actionable:
            cost_txt = (f"{cost_pct:.2f}%" if cost_pct is not None
                        else "n/a")
            move_txt = (f" [option move: {move_reasons or 'major'}]"
                        if move_major else "")
            plan = (f"{basket_signal} + {hedge_instrument} "
                    f"({otm_pct:.0f}% OTM, ~{horizon_days:.0f}d) "
                    f"cost proxy {cost_txt} of notional; "
                    f"ratio 1.0x index-equivalent{move_txt}")
        else:
            plan = ("major option move but no confirmed constituent-basket "
                    "signal; monitor only" if move_major else
                    "no actionable constituent-basket signal; monitor only")

        return {
            "index": index.upper(),
            "option_flow_bias": flow,
            "option_direction": option_direction,
            "breadth_confirms": bool(breadth_confirms),
            "move_confirms": bool(move_confirms),
            "basket_signal": basket_signal,
            "hedge_instrument": hedge_instrument,
            "hedge_ratio_proxy": 1.0,
            "hedge_cost_pct": cost_pct,
            "hedge_cost_vs_expected": cost_vs_expected,
            "put_hedge_cost_pct": put_cost.get("hedge_cost_pct"),
            "put_hedge_strike": put_cost.get("hedge_strike"),
            "call_hedge_cost_pct": call_cost.get("hedge_cost_pct"),
            "call_hedge_strike": call_cost.get("hedge_strike"),
            "hedge_expected_move_pct": selected_cost.get(
                "hedge_expected_move_pct"),
            "hedge_horizon_days": round(float(horizon_days), 2),
            "hedge_otm_pct": round(float(otm_pct), 2),
            "hedge_verdict": verdict,
            "hedged_basket_makes_sense": bool(makes_sense),
            "option_move_major": bool(move_major),
            "option_move_reasons": move_reasons,
            "option_straddle_chg_pct": straddle_chg,
            "option_oi_chg_pct": oi_chg,
            "option_straddle_direction": straddle_dir,
            "basis_risk": basis_risk,
            "basis_risk_dispersion_pct": (round(dispersion, 3)
                                          if dispersion is not None else None),
            "hedge_plan": plan,
        }
    except Exception:
        return None


def compute_whiplash_risk(
    index: str,
    *,
    snap: Optional[dict] = None,
    pos: Optional[dict] = None,
    arb: Optional[dict] = None,
    gap: Optional[dict] = None,
    global_bias: str = "NEUTRAL",
    vix_pct: Optional[float] = None,
    expiry: Optional[dict] = None,
    idx_corr: Optional[dict] = None,
    hedge: Optional[dict] = None,
) -> Optional[dict]:
    """Log-only whiplash-risk score and hedge/insurance suggestions.

    Combines breadth/price divergence, EW-vs-FF breadth, index-vs-basket
    basis, constituent dispersion, gap-fade behaviour, option-flow conflict,
    global-bias conflict, VIX stress, expiry pin risk and index correlation
    breakdown. Never blocks entries or exits.
    """
    try:
        snap = snap if isinstance(snap, dict) else {}
        arb = arb if isinstance(arb, dict) else {}
        gap = gap if isinstance(gap, dict) else {}
        expiry = expiry if isinstance(expiry, dict) else {}
        score = 0.0
        factors: list[str] = []

        def add(points: float, label: str) -> None:
            nonlocal score
            score += float(points)
            factors.append(f"{label}+{points:g}")

        index_chg = _finite_float(arb.get("index_day_chg_pct"))
        breadth = _finite_float(snap.get("breadth_pct"))
        if index_chg is not None and breadth is not None:
            if (index_chg > 0 and breadth < 50.0) or (
                    index_chg < 0 and breadth > 50.0):
                add(25.0, "breadth_divergence")
        breadth_gap = _finite_float(snap.get("breadth_gap_pct"))
        if breadth_gap is not None and abs(breadth_gap) >= 10.0:
            add(10.0, "ew_ff_breadth_divergence")
        basis_pp = _finite_float(arb.get("basis_pp"))
        if basis_pp is not None and abs(basis_pp) >= ARB_BASIS_THRESHOLD_PP:
            add(10.0, "index_basket_basis_stretch")
        dispersion = _finite_float(snap.get("dispersion_pct"))
        if dispersion is not None and dispersion >= HEDGE_BASIS_RISK_DISPERSION_PCT:
            add(10.0, "high_constituent_dispersion")

        gap_pct = _finite_float(gap.get("gap_pct"))
        gap_dir = str(gap.get("gap_dir") or "").lower()
        if gap_pct is not None:
            if abs(gap_pct) >= 1.0:
                add(10.0, "large_gap")
            if index_chg is not None and (
                    (gap_dir == "up" and index_chg < 0) or
                    (gap_dir == "down" and index_chg > 0)):
                add(15.0, "gap_fade")

        flow = arb.get("option_flow_bias") or classify_option_flow(pos)
        option_conflict = False
        if index_chg is not None:
            if flow == "bearish" and index_chg > 0:
                option_conflict = True
            elif flow == "bullish" and index_chg < 0:
                option_conflict = True
        if option_conflict:
            add(15.0, "option_flow_conflict")

        gb = str(global_bias or "NEUTRAL").upper()
        global_conflict = False
        if index_chg is not None:
            if (gb == "BULLISH" and index_chg < 0) or (
                    gb == "BEARISH" and index_chg > 0):
                global_conflict = True
        if global_conflict:
            add(10.0, "global_conflict")

        vix = _finite_float(vix_pct)
        if vix is not None:
            if vix >= 25.0:
                add(20.0, "vix_stress")
            elif vix >= 20.0:
                add(15.0, "vix_elevated")
            elif vix < 10.0:
                add(5.0, "vix_very_low")

        if expiry.get("is_expiry_day"):
            add(10.0, "expiry_day_pin_risk")
        elif expiry.get("is_monthly_expiry"):
            add(5.0, "monthly_expiry_pin_risk")
        if isinstance(idx_corr, dict) and idx_corr.get("regime") == "diverged":
            add(10.0, "index_correlation_breakdown")
        pos_d = pos if isinstance(pos, dict) else {}
        if pos_d.get("option_move_major"):
            add(5.0, "major_option_move")

        hedge_d = hedge if isinstance(hedge, dict) else {}
        insurance_cost = _finite_float(hedge_d.get("hedge_cost_pct"))
        put_insurance = _finite_float(hedge_d.get("put_hedge_cost_pct"))
        call_insurance = _finite_float(hedge_d.get("call_hedge_cost_pct"))

        score = max(0.0, min(100.0, score))
        if score >= WHIPLASH_HIGH_SCORE:
            level = "HIGH"
        elif score >= WHIPLASH_ELEVATED_SCORE:
            level = "ELEVATED"
        else:
            level = "LOW"

        actions: list[str] = []
        factor_names = {f.rsplit("+", 1)[0] for f in factors}
        if level == "HIGH":
            actions.extend(["reduce_size_50pct", "protective_index_option",
                            "collar_or_stand_aside", "avoid_chasing_breakout"])
        elif level == "ELEVATED":
            actions.extend(["half_size", "wait_for_breadth_confirmation",
                            "protect_with_index_option", "use_time_stop"])
        else:
            actions.append("standard_stop")
        if "gap_fade" in factor_names:
            actions.append("avoid_gap_chase")
        if "large_gap" in factor_names:
            actions.append("wait_for_gap_stabilisation")
        if expiry.get("is_expiry_day") or expiry.get("is_monthly_expiry"):
            actions.append("avoid_expiry_pin")
        if "high_constituent_dispersion" in factor_names:
            actions.append("index_option_preferred_over_single_names")
        if option_conflict:
            actions.append("avoid_fighting_option_flow")
        if "breadth_divergence" in factor_names:
            actions.append("demand_breadth_confirmation")
        if global_conflict:
            actions.append("respect_global_bias_conflict")
        if "vix_stress" in factor_names:
            actions.append("reduce_risk_into_high_vol")
        if "major_option_move" in factor_names:
            actions.append("avoid_chasing_option_led_move")
        actions = list(dict.fromkeys(actions))

        cost_txt = (f" Insurance cost proxy {insurance_cost:.2f}%."
                    if insurance_cost is not None else "")
        if level == "HIGH":
            hedge_tier = "protective_index_option_or_collar_or_stand_aside"
            summary = (f"HIGH whiplash risk ({score:.0f}/100): prefer protective "
                       f"index option/collar or stand aside; avoid fresh breakout "
                       f"chases.{cost_txt}")
        elif level == "ELEVATED":
            hedge_tier = "half_size_plus_protective_index_option"
            summary = (f"ELEVATED whiplash risk ({score:.0f}/100): half size, "
                       f"protect with index option, wait for breadth "
                       f"confirmation.{cost_txt}")
        else:
            hedge_tier = "standard_stop_no_extra_hedge"
            summary = (f"LOW whiplash risk ({score:.0f}/100): standard stop, "
                       f"no extra insurance required.{cost_txt}")
        return {
            "index": index.upper(),
            "whiplash_score": round(score, 1),
            "whiplash_level": level,
            "whiplash_factors": factors,
            "whiplash_actions": actions,
            "hedge_tier": hedge_tier,
            "insurance_summary": summary,
            "insurance_cost_pct": insurance_cost,
            "put_insurance_cost_pct": put_insurance,
            "call_insurance_cost_pct": call_insurance,
            "option_flow_bias": flow,
            "asof": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception:
        return None


def _fmt_opt(value, fmt: str, suffix: str = "") -> str:
    val = _finite_float(value)
    return "n/a" if val is None else f"{val:{fmt}}{suffix}"


def format_basis_arbitrage(index: str, arb: Optional[dict]) -> str:
    if not isinstance(arb, dict) or not arb:
        return f"[ARB] {index} relative-value review unavailable"
    return (
        f"[ARB] {index} | index {_fmt_opt(arb.get('index_day_chg_pct'), '+.2f', '%')} "
        f"vs FF basket {_fmt_opt(arb.get('basket_ff_move_pct'), '+.2f', '%')} | "
        f"basis {_fmt_opt(arb.get('basis_pp'), '+.2f', 'pp')} "
        f"({arb.get('basis_direction', 'n/a')}) | "
        f"review {arb.get('arb_opportunity', 'none')} | "
        f"flow {arb.get('option_flow_bias', 'unknown')} | "
        f"option-vs-basket {arb.get('option_vs_basket_divergence', 'n/a')} | "
        f"straddle {_fmt_opt(arb.get('option_straddle_pct'), '.2f', '%')} | "
        f"realized/implied {_fmt_opt(arb.get('realized_vs_implied_ratio'), '.2f', 'x')} | "
        f"dispersion {_fmt_opt(arb.get('dispersion_pct'), '.2f', '%')}"
    )


def format_basket_hedge(index: str, hedge: Optional[dict]) -> str:
    if not isinstance(hedge, dict) or not hedge:
        return f"[HEDGE] {index} basket/insurance review unavailable"
    move = ("major(" + (hedge.get("option_move_reasons") or "move") + ")"
            if hedge.get("option_move_major") else "normal")
    return (
        f"[HEDGE] {index} | flow {hedge.get('option_flow_bias', 'unknown')} | "
        f"option move {move} | "
        f"basket {hedge.get('basket_signal', 'none')} | "
        f"hedge {hedge.get('hedge_instrument', 'none')} "
        f"cost {_fmt_opt(hedge.get('hedge_cost_pct'), '.3f', '%')} "
        f"({_fmt_opt(hedge.get('hedge_cost_vs_expected'), '.3f', 'x exp move')}) | "
        f"verdict {hedge.get('hedge_verdict', 'n/a')} | "
        f"basis risk {hedge.get('basis_risk', 'n/a')} "
        f"(disp {_fmt_opt(hedge.get('basis_risk_dispersion_pct'), '.2f', '%')}) | "
        f"ratio {_fmt_opt(hedge.get('hedge_ratio_proxy'), '.1f', 'x')}"
    )


def format_whiplash(index: str, whip: Optional[dict]) -> str:
    if not isinstance(whip, dict) or not whip:
        return f"[WHIPLASH] {index} risk monitor unavailable"
    factors = ",".join(whip.get("whiplash_factors") or []) or "none"
    actions = ",".join(whip.get("whiplash_actions") or []) or "none"
    cost = whip.get("insurance_cost_pct")
    cost_txt = f" | insurance cost {float(cost):.3f}%" if cost is not None else ""
    return (
        f"[WHIPLASH] {index} | score {whip.get('whiplash_score', 0):.0f}/100 "
        f"{whip.get('whiplash_level', 'LOW')} | factors={factors} | "
        f"actions={actions}{cost_txt}"
    )


# --------------------------------------------------------------------------
# Paper-only shadow hedge accounting for the soft monitor
# --------------------------------------------------------------------------
SHADOW_HEDGE_DEFAULT_NOTIONAL_PCT = 100.0
SHADOW_HEDGE_MIN_OPEN_MINUTES = 15.0


def _parse_shadow_ts(value) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).replace(tzinfo=None)
    except Exception:
        return None


def open_shadow_hedge(
    index: str,
    hedge: Optional[dict],
    *,
    spot: Optional[float],
    vix_pct: Optional[float],
    notional_rupees: float,
    now: Optional[datetime] = None,
    horizon_days: float = HEDGE_HORIZON_DAYS,
    otm_pct: float = HEDGE_OTM_PCT,
) -> Optional[dict]:
    """Open a paper-only shadow hedge for a candidate basket hedge.

    The soft monitor does not send orders and does not touch the expE ledger.
    This records what the protective index option would have cost and lets
    the monitor mark it to market so cost, benefit and hypothetical total
    P&L impact can be logged. Fail-open: returns None when not actionable or
    when a usable cost proxy is unavailable.
    """
    try:
        if not isinstance(hedge, dict) or not hedge:
            return None
        if not hedge.get("hedged_basket_makes_sense"):
            return None
        instrument = hedge.get("hedge_instrument")
        if instrument not in ("index_put", "index_call"):
            return None
        spot_f = _finite_float(spot)
        vix_f = _finite_float(vix_pct)
        notional_f = _finite_float(notional_rupees)
        if (spot_f is None or spot_f <= 0 or vix_f is None or vix_f <= 0
                or notional_f is None or notional_f <= 0):
            return None
        side = "long" if instrument == "index_put" else "short"
        cost = estimate_hedge_cost(
            index, spot_f, vix_f, side=side, otm_pct=otm_pct,
            horizon_days=horizon_days)
        premium = _finite_float(cost.get("hedge_premium_proxy"))
        strike = _finite_float(cost.get("hedge_strike"))
        cost_pct = _finite_float(cost.get("hedge_cost_pct"))
        if premium is None or strike is None or cost_pct is None:
            return None
        ts = now or now_ist()
        expiry_ts = ts + timedelta(days=max(float(horizon_days), 1.0 / 24.0))
        units = notional_f / spot_f
        is_call = instrument == "index_call"
        return {
            "index": index.upper(),
            "status": "ACTIVE",
            "option_type": "CE" if is_call else "PE",
            "side": "long_call" if is_call else "long_put",
            "hedge_instrument": instrument,
            "basket_signal": hedge.get("basket_signal"),
            "entry_verdict": hedge.get("hedge_verdict"),
            "entry_basis_risk": hedge.get("basis_risk"),
            "entry_option_move_major": bool(hedge.get("option_move_major")),
            "entry_time": ts.isoformat(sep=" "),
            "entry_epoch": ts.timestamp(),
            "expiry_time": expiry_ts.isoformat(sep=" "),
            "entry_spot": round(spot_f, 2),
            "entry_vix": round(vix_f, 2),
            "strike": round(strike, 2),
            "otm_pct": round(float(otm_pct), 2),
            "horizon_days": round(float(horizon_days), 2),
            "notional_rupees": round(notional_f, 2),
            "units": round(units, 6),
            "entry_premium_pts": round(premium, 4),
            "entry_premium_rupees": round(units * premium, 2),
            "entry_cost_pct": round(cost_pct, 4),
            "entry_cost_vs_expected": cost.get("hedge_cost_vs_expected"),
            "breakeven_adverse_move_pct": round(premium / spot_f * 100.0, 4),
        }
    except Exception:
        return None


def mark_shadow_hedge(
    position: Optional[dict],
    *,
    spot: Optional[float],
    vix_pct: Optional[float] = None,
    now: Optional[datetime] = None,
) -> Optional[dict]:
    """Mark a paper shadow hedge to market (Black-Scholes VIX/spot proxy)."""
    try:
        if not isinstance(position, dict) or not position:
            return None
        spot_f = _finite_float(spot)
        if spot_f is None or spot_f <= 0:
            return None
        ts = now or now_ist()
        expiry = _parse_shadow_ts(position.get("expiry_time"))
        if expiry is None:
            return None
        remaining_days = max(0.0, (expiry - ts).total_seconds() / 86400.0)
        vix_f = _finite_float(vix_pct)
        if vix_f is None or vix_f <= 0:
            vix_f = _finite_float(position.get("entry_vix")) or 15.0
        sigma = max(0.05, min(1.5, vix_f / 100.0))
        strike = _finite_float(position.get("strike"))
        units = _finite_float(position.get("units"))
        cost_rupees = _finite_float(position.get("entry_premium_rupees"))
        notional = _finite_float(position.get("notional_rupees"))
        entry_spot = _finite_float(position.get("entry_spot"))
        if (strike is None or units is None or cost_rupees is None
                or notional is None or notional <= 0 or entry_spot is None
                or entry_spot <= 0):
            return None
        is_call = str(position.get("option_type") or "PE").upper() == "CE"
        t_years = remaining_days / 365.0
        current_premium = bs_price(spot_f, strike, t_years, sigma,
                                   is_call=is_call)
        if current_premium is None:
            return None
        intrinsic = max(0.0, spot_f - strike) if is_call else max(0.0, strike - spot_f)
        market_value = units * current_premium
        intrinsic_value = units * intrinsic
        pnl = market_value - cost_rupees
        move_pct = (spot_f - entry_spot) / entry_spot * 100.0
        adverse_pct = move_pct if is_call else -move_pct
        out = dict(position)
        out.update({
            "status": "ACTIVE",
            "mark_time": ts.isoformat(sep=" "),
            "mark_epoch": ts.timestamp(),
            "mark_spot": round(spot_f, 2),
            "mark_vix": round(vix_f, 2),
            "remaining_days": round(remaining_days, 3),
            "current_premium_pts": round(current_premium, 4),
            "intrinsic_pts": round(intrinsic, 4),
            "market_value_rupees": round(market_value, 2),
            "hedge_cost_rupees": round(cost_rupees, 2),
            "hedge_benefit_rupees": round(intrinsic_value, 2),
            "hedge_net_pnl_rupees": round(pnl, 2),
            "hedge_pnl_rupees": round(pnl, 2),
            "hedge_pnl_pct_notional": round(pnl / notional * 100.0, 4),
            "hedge_net_benefit_rupees": round(intrinsic_value - cost_rupees, 2),
            "underlying_move_pct": round(move_pct, 3),
            "adverse_move_pct": round(adverse_pct, 3),
            "expired": bool(remaining_days <= 0.0),
        })
        return out
    except Exception:
        return None


def close_shadow_hedge(
    position: Optional[dict],
    *,
    spot: Optional[float],
    vix_pct: Optional[float] = None,
    now: Optional[datetime] = None,
    reason: str = "close",
) -> Optional[dict]:
    """Close a paper shadow hedge and freeze its cost/benefit P&L."""
    try:
        marked = mark_shadow_hedge(position, spot=spot, vix_pct=vix_pct, now=now)
        if marked is None:
            return None
        ts = now or now_ist()
        out = dict(marked)
        out.update({
            "status": "CLOSED",
            "close_time": ts.isoformat(sep=" "),
            "close_reason": reason,
            "close_spot": marked.get("mark_spot"),
            "close_vix": marked.get("mark_vix"),
            "exit_premium_pts": marked.get("current_premium_pts"),
            "exit_value_rupees": marked.get("market_value_rupees"),
            "realized_pnl_rupees": marked.get("hedge_pnl_rupees"),
            "realized_pnl_pct_notional": marked.get("hedge_pnl_pct_notional"),
            "realized_benefit_rupees": marked.get("hedge_benefit_rupees"),
            "realized_net_benefit_rupees": marked.get(
                "hedge_net_benefit_rupees"),
            "hedge_pnl_rupees": marked.get("hedge_pnl_rupees"),
        })
        return out
    except Exception:
        return None


def compute_hedge_overlay_impact(
    active_positions: Optional[Iterable[dict]] = None,
    closed_today: Optional[Iterable[dict]] = None,
    *,
    actual_day_pnl: float = 0.0,
    actual_total_pnl: float = 0.0,
    day_start_capital: Optional[float] = None,
) -> dict:
    """Aggregate paper shadow hedge cost, benefit and P&L impact.

    The result is a counterfactual overlay: expE's actual ledger is never
    changed. 'Benefit' is the gross intrinsic protection value currently
    available (or realized at close); net P&L subtracts the premium cost.
    """
    try:
        actives = [p for p in (active_positions or []) if isinstance(p, dict)]
        closed = [p for p in (closed_today or []) if isinstance(p, dict)]
        cost = 0.0
        benefit = 0.0
        net_pnl = 0.0
        for p in actives:
            if str(p.get("status", "ACTIVE")).upper() != "ACTIVE":
                continue
            cost += _finite_float(p.get("entry_premium_rupees")) or 0.0
            benefit += _finite_float(p.get("hedge_benefit_rupees")) or 0.0
            net_pnl += _finite_float(p.get("hedge_pnl_rupees")) or 0.0
        for p in closed:
            cost += _finite_float(p.get("entry_premium_rupees")) or 0.0
            benefit += (_finite_float(p.get("realized_benefit_rupees"))
                        or _finite_float(p.get("hedge_benefit_rupees"))
                        or 0.0)
            realized = _finite_float(p.get("realized_pnl_rupees"))
            if realized is None:
                realized = _finite_float(p.get("hedge_pnl_rupees")) or 0.0
            net_pnl += realized
        cap = _finite_float(day_start_capital) or 0.0
        day_pnl = _finite_float(actual_day_pnl) or 0.0
        total_pnl = _finite_float(actual_total_pnl) or 0.0
        impact_pct = (net_pnl / cap * 100.0) if cap > 0 else None
        cost_pct_cap = (cost / cap * 100.0) if cap > 0 else None
        benefit_pct_cap = (benefit / cap * 100.0) if cap > 0 else None
        benefit_cost_ratio = (benefit / cost) if cost > 0 else None
        return {
            "shadow_hedge_active_count": len(actives),
            "shadow_hedge_closed_count": len(closed),
            "shadow_hedge_cost_rupees": round(cost, 2),
            "shadow_hedge_cost_pct_capital": (round(cost_pct_cap, 4)
                                              if cost_pct_cap is not None
                                              else None),
            "shadow_hedge_benefit_rupees": round(benefit, 2),
            "shadow_hedge_benefit_pct_capital": (round(benefit_pct_cap, 4)
                                                 if benefit_pct_cap is not None
                                                 else None),
            "shadow_hedge_net_benefit_rupees": round(benefit - cost, 2),
            "shadow_hedge_benefit_cost_ratio": (round(benefit_cost_ratio, 4)
                                                if benefit_cost_ratio is not None
                                                else None),
            "shadow_hedge_net_pnl_rupees": round(net_pnl, 2),
            "shadow_hedge_net_pnl_pct_capital": (round(impact_pct, 4)
                                                 if impact_pct is not None
                                                 else None),
            "shadow_hedge_day_pnl_unhedged_rupees": round(day_pnl, 2),
            "shadow_hedge_day_pnl_with_hedge_rupees": round(day_pnl + net_pnl, 2),
            "shadow_hedge_total_pnl_unhedged_rupees": round(total_pnl, 2),
            "shadow_hedge_total_pnl_with_hedge_rupees": round(total_pnl + net_pnl, 2),
            "shadow_hedge_total_pnl_impact_rupees": round(net_pnl, 2),
        }
    except Exception:
        return {}


def format_shadow_hedge(index: str, shadow: Optional[dict],
                        impact: Optional[dict] = None) -> str:
    """Human-readable paper shadow hedge cost/benefit/P&L line."""
    if not isinstance(shadow, dict) or not shadow:
        return f"[HEDGE-PNL] {index} shadow hedge unavailable"
    status = str(shadow.get("status", "ACTIVE")).upper()
    pnl = (shadow.get("realized_pnl_rupees") if status == "CLOSED"
           else shadow.get("hedge_pnl_rupees"))
    value = (shadow.get("exit_value_rupees") if status == "CLOSED"
             else shadow.get("market_value_rupees"))
    benefit = (shadow.get("realized_benefit_rupees") if status == "CLOSED"
               else shadow.get("hedge_benefit_rupees"))
    text = (
        f"[HEDGE-PNL] {index} {status} {shadow.get('option_type', '?')} "
        f"{_fmt_opt(shadow.get('strike'), '.2f')} "
        f"({_fmt_opt(shadow.get('otm_pct'), '.1f', '% OTM')}) | "
        f"notional Rs.{_fmt_opt(shadow.get('notional_rupees'), ',.2f')} | "
        f"cost Rs.{_fmt_opt(shadow.get('entry_premium_rupees'), ',.2f')} "
        f"({_fmt_opt(shadow.get('entry_cost_pct'), '.3f', '%')}) | "
        f"value Rs.{_fmt_opt(value, ',.2f')} | "
        f"benefit Rs.{_fmt_opt(benefit, ',.2f')} | "
        f"net P&L Rs.{_fmt_opt(pnl, ',.2f')} "
        f"({_fmt_opt(shadow.get('hedge_pnl_pct_notional'), '+.3f', '% notional')}) | "
        f"spot {_fmt_opt(shadow.get('mark_spot'), '.2f')} "
        f"({_fmt_opt(shadow.get('underlying_move_pct'), '+.2f', '%')})"
    )
    if isinstance(impact, dict) and impact:
        text += (
            f" | account impact Rs.{_fmt_opt(impact.get('shadow_hedge_net_pnl_rupees'), ',.2f')} "
            f"({_fmt_opt(impact.get('shadow_hedge_net_pnl_pct_capital'), '+.3f', '% cap')}) "
            f"| day Rs.{_fmt_opt(impact.get('shadow_hedge_day_pnl_unhedged_rupees'), ',.2f')}"
            f"->{_fmt_opt(impact.get('shadow_hedge_day_pnl_with_hedge_rupees'), ',.2f')}"
        )
    if status == "CLOSED" and shadow.get("close_reason"):
        text += f" | close={shadow.get('close_reason')}"
    return text
