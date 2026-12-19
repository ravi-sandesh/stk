#!/usr/bin/env python3
"""
Daily strategy report for Mother Candle paper trading experiments (expB, expC, expD).

Reads the trade ledgers, signal logs and daily summaries, computes industry-standard
performance and risk metrics per experiment, and checks them against clear
acceptance criteria.

Usage:
    python daily_report.py                          # today's date (IST)
    python daily_report.py --date 2026-12-18        # specific date
    python daily_report.py --all                    # all available dates
    python daily_report.py --capital 500000         # override starting capital
    python daily_report.py --report-file /tmp/report.txt

Acceptance criteria (editable in ACCEPTANCE below).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
IST = ZoneInfo("Asia/Kolkata")

EXPERIMENTS = ["expB", "expC", "expD"]

# ---------------------------------------------------------------------------
# Acceptance criteria (tune these as you gather more paper data)
# ---------------------------------------------------------------------------
ACCEPTANCE = {
    # Performance
    "min_win_rate": 0.35,                 # >= 35% of trades profitable
    "min_profit_factor": 1.10,            # gross profit / gross loss
    "min_expectancy_r": 0.05,             # average net R per trade
    "max_daily_loss_pct": 0.035,          # daily loss limit (3.5% of capital)
    "max_drawdown_pct": 0.05,             # max intraday DD (5% of capital)
    "max_single_loss_r": -2.0,            # no single trade worse than -2R
    "min_trades_per_day": 1,              # at least one trade to evaluate
    # Execution / filters
    "max_volume_skip_rate": 0.60,         # < 60% of signals skipped by volume filter
    "max_body_skip_rate": 0.60,           # < 60% skipped by body filter
    # Risk
    "max_consecutive_losses": 5,          # circuit breaker
}

CAPITAL = 500000.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def now_ist() -> datetime:
    return datetime.now(IST)


def load_trades(tag: str) -> pd.DataFrame:
    path = BASE_DIR / f"live_paper_trade_log_{tag}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    for c in ["entry_time", "exit_time", "signal_time", "entry_ts", "stop_hit_time"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ["net_pnl", "gross_pnl", "net_r", "gross_r", "planned_risk",
              "entry_premium", "exit_premium", "max_favorable", "max_adverse",
              "hold_duration_s"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.copy()
    df["_day"] = df["exit_time"].dt.date
    return df


def load_signals(tag: str) -> pd.DataFrame:
    path = BASE_DIR / f"live_paper_trade_log_{tag}_signals.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    df["signal_time"] = pd.to_datetime(df["signal_time"], errors="coerce")
    df["_day"] = df["signal_time"].dt.date
    return df


def load_daily(tag: str) -> pd.DataFrame:
    path = BASE_DIR / f"live_paper_trade_log_{tag}_daily.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.date
    return df


def compute_orb_metrics(tag: str, target_day: date) -> dict:
    """Compute Opening Range Breakout (ORB) metrics from OHLC + trade data.

    Opening range = first 15-min candle (09:15-09:30) high/low for each index.
    Metrics: range width (pts, %), breakout success rate, false breakout rate.
    """
    result = {}
    for index in ["NIFTY", "BANKNIFTY"]:
        ohlc_path = BASE_DIR / f"live_paper_trade_log_{tag}_ohlc.csv"
        if not ohlc_path.exists():
            continue
        ohlc = pd.read_csv(ohlc_path)
        if ohlc.empty:
            continue
        ohlc["bar_start"] = pd.to_datetime(ohlc["bar_start"], errors="coerce")
        ohlc["_day"] = ohlc["bar_start"].dt.date

        day_ohlc = ohlc[(ohlc["_day"] == target_day) & (ohlc["index"] == index)]
        if day_ohlc.empty:
            continue

        # Opening range: first candle of the day (09:15 bucket)
        opening = day_ohlc.sort_values("bar_start").iloc[0]
        orb_high = float(opening["high"])
        orb_low = float(opening["low"])
        orb_width = orb_high - orb_low
        orb_width_pct = (orb_width / orb_low * 100.0) if orb_low > 0 else 0.0

        # Full-day range for context
        day_high = float(day_ohlc["high"].max())
        day_low = float(day_ohlc["low"].min())
        day_range = day_high - day_low

        result[index] = {
            "orb_high": orb_high,
            "orb_low": orb_low,
            "orb_width": orb_width,
            "orb_width_pct": orb_width_pct,
            "day_high": day_high,
            "day_low": day_low,
            "day_range": day_range,
        }

    # Breakout / false breakout rates from trades
    trades_path = BASE_DIR / f"live_paper_trade_log_{tag}.csv"
    if trades_path.exists():
        trades = pd.read_csv(trades_path)
        if not trades.empty and "exit_time" in trades.columns:
            trades["exit_time"] = pd.to_datetime(trades["exit_time"], errors="coerce")
            trades["_day"] = trades["exit_time"].dt.date
            day_trades = trades[trades["_day"] == target_day]
            if not day_trades.empty:
                total = len(day_trades)
                target_hits = int(day_trades["exit_reason"].astype(str).str.contains("target", case=False, na=False).sum())
                stop_hits = int(day_trades["exit_reason"].astype(str).str.contains("stop", case=False, na=False).sum())
                result["breakout_success_rate"] = target_hits / total if total > 0 else 0.0
                result["false_breakout_rate"] = stop_hits / total if total > 0 else 0.0
                result["total_trades"] = total
                result["target_hits"] = target_hits
                result["stop_hits"] = stop_hits

    return result


def get_global_index_snapshot(tag: str, target_day: date) -> dict:
    """Extract global index prices and % changes from the daily CSV for a given date."""
    daily_path = BASE_DIR / f"live_paper_trade_log_{tag}_daily.csv"
    if not daily_path.exists():
        return {}
    daily = pd.read_csv(daily_path)
    if daily.empty:
        return {}
    daily["day"] = pd.to_datetime(daily["day"], errors="coerce").dt.date
    day_row = daily[daily["day"] == target_day]
    if day_row.empty:
        return {}

    row = day_row.iloc[0]
    snap = {}
    # Map of friendly name -> (price col, change pct col, trend col)
    index_map = {
        "Nifty 50 (IN)": ("gi_nifty_50_price", "gi_nifty_50_chg_pct", "gi_nifty_50_trend"),
        "Bank Nifty (IN)": ("gi_bank_nifty_price", "gi_bank_nifty_chg_pct", "gi_bank_nifty_trend"),
        "S&P 500 (US)": ("gi_sp_500_price", "gi_sp_500_chg_pct", "gi_sp_500_trend"),
        "Nasdaq (US)": ("gi_nasdaq_price", "gi_nasdaq_chg_pct", "gi_nasdaq_trend"),
        "Dow Jones (US)": ("gi_dow_jones_price", "gi_dow_jones_chg_pct", "gi_dow_jones_trend"),
        "Nikkei 225 (ASIA)": ("gi_nikkei_225_price", "gi_nikkei_225_chg_pct", "gi_nikkei_225_trend"),
        "Hang Seng (ASIA)": ("gi_hang_seng_price", "gi_hang_seng_chg_pct", "gi_hang_seng_trend"),
        "FTSE 100 (EUR)": ("gi_ftse_100_price", "gi_ftse_100_chg_pct", "gi_ftse_100_trend"),
        "DAX (EUR)": ("gi_dax_price", "gi_dax_chg_pct", "gi_dax_trend"),
        "Crude Oil": ("gi_crude_oil_price", "gi_crude_oil_chg_pct", "gi_crude_oil_trend"),
        "USD/INR": ("gi_usd_inr_price", "gi_usd_inr_chg_pct", "gi_usd_inr_trend"),
    }
    for name, (pcol, ccol, tcol) in index_map.items():
        if pcol in row.index and pd.notna(row[pcol]):
            snap[name] = {
                "price": float(row[pcol]),
                "chg_pct": float(row[ccol]) if ccol in row.index and pd.notna(row[ccol]) else 0.0,
                "trend": str(row[tcol]) if tcol in row.index and pd.notna(row[tcol]) else "n/a",
            }
    # Weighted move and Nifty probability
    if "gi_weighted_move_pct" in row.index and pd.notna(row["gi_weighted_move_pct"]):
        snap["_weighted_move"] = float(row["gi_weighted_move_pct"])
    if "gi_nifty_up_prob_pct" in row.index and pd.notna(row["gi_nifty_up_prob_pct"]):
        snap["_nifty_up_prob"] = float(row["gi_nifty_up_prob_pct"])
    if "gi_nifty_bias" in row.index and pd.notna(row["gi_nifty_bias"]):
        snap["_nifty_bias"] = str(row["gi_nifty_bias"])
    return snap


def safe_div(a, b, default=0.0):
    try:
        if b is None or b == 0 or np.isnan(b):
            return default
        return a / b
    except Exception:
        return default


def r_multiple(net_pnl: float, planned_risk: float) -> float:
    if planned_risk is None or np.isnan(planned_risk) or planned_risk <= 0:
        return np.nan
    return net_pnl / planned_risk


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------
def compute_metrics(df: pd.DataFrame, sig_df: pd.DataFrame, daily_df: pd.DataFrame,
                    capital: float, tag: str) -> dict:
    """Compute all industry-standard metrics for one experiment."""
    m: dict = {"tag": tag}

    if df is None or df.empty:
        m.update({
            "n_trades": 0, "net_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
            "profit_factor": 0.0, "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
            "largest_win": 0.0, "largest_loss": 0.0,
            "expectancy_r": 0.0, "max_drawdown_pct": 0.0, "max_drawdown_rs": 0.0,
            "avg_hold_min": 0.0, "consecutive_losses": 0,
            "win_trades": 0, "loss_trades": 0, "breakeven_trades": 0,
            "stop_exits": 0, "target_exits": 0, "mc_exits": 0, "stagnation_exits": 0,
            "eod_exits": 0, "other_exits": 0, "scaled_trades": 0,
            "volume_skip_rate": 0.0, "body_skip_rate": 0.0,
            "signals_total": 0, "signals_traded": 0, "signals_skipped": 0,
        })
        return m

    df = df.copy()
    df["net_r_calc"] = df.apply(
        lambda r: r_multiple(r["net_pnl"], r.get("planned_risk")), axis=1)

    wins = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] < 0]
    breakeven = df[df["net_pnl"] == 0]

    gross_profit = float(wins["net_pnl"].sum()) if len(wins) else 0.0
    gross_loss = float(losses["net_pnl"].sum()) if len(losses) else 0.0
    net_pnl = float(df["net_pnl"].sum())

    m["n_trades"] = int(len(df))
    m["net_pnl"] = round(net_pnl, 2)
    m["gross_profit"] = round(gross_profit, 2)
    m["gross_loss"] = round(gross_loss, 2)
    m["profit_factor"] = round(safe_div(gross_profit, -gross_loss if gross_loss < 0 else 1.0), 3)
    m["win_rate"] = round(len(wins) / len(df), 4) if len(df) else 0.0
    m["avg_win"] = round(float(wins["net_pnl"].mean()), 2) if len(wins) else 0.0
    m["avg_loss"] = round(float(losses["net_pnl"].mean()), 2) if len(losses) else 0.0
    m["largest_win"] = round(float(wins["net_pnl"].max()), 2) if len(wins) else 0.0
    m["largest_loss"] = round(float(losses["net_pnl"].min()), 2) if len(losses) else 0.0
    m["win_trades"] = int(len(wins))
    m["loss_trades"] = int(len(losses))
    m["breakeven_trades"] = int(len(breakeven))

    # Expectancy in R
    if len(df) and "planned_risk" in df.columns and df["planned_risk"].notna().any():
        m["expectancy_r"] = round(float(df["net_r_calc"].mean()), 3)
    else:
        m["expectancy_r"] = 0.0

    # Drawdown on closed-trade equity curve
    equity = capital
    peak = capital
    max_dd = 0.0
    max_dd_rs = 0.0
    for pnl in df["net_pnl"].values:
        equity += float(pnl)
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd
            max_dd_rs = dd
    m["max_drawdown_rs"] = round(max_dd_rs, 2)
    m["max_drawdown_pct"] = round(max_dd_rs / capital, 4) if capital > 0 else 0.0

    # Hold duration
    if "hold_duration_s" in df.columns and df["hold_duration_s"].notna().any():
        m["avg_hold_min"] = round(float(df["hold_duration_s"].dropna().mean()) / 60.0, 1)
    else:
        m["avg_hold_min"] = 0.0

    # Consecutive losses
    consecutive = 0
    max_consecutive = 0
    for pnl in df["net_pnl"].values:
        if pnl < 0:
            consecutive += 1
            max_consecutive = max(max_consecutive, consecutive)
        else:
            consecutive = 0
    m["consecutive_losses"] = int(max_consecutive)

    # Exit reasons
    reasons = df["exit_reason"].astype(str) if "exit_reason" in df.columns else pd.Series([""] * len(df))
    m["stop_exits"] = int(reasons.str.contains("stop", case=False, na=False).sum())
    m["target_exits"] = int(reasons.str.contains("target", case=False, na=False).sum())
    m["mc_exits"] = int(reasons.str.contains("mother", case=False, na=False).sum())
    m["stagnation_exits"] = int(reasons.str.contains("stagnation", case=False, na=False).sum())
    m["eod_exits"] = int(reasons.str.contains("square-off|session|eod", case=False, na=False).sum())
    m["other_exits"] = int(len(df) - m["stop_exits"] - m["target_exits"] - m["mc_exits"]
                           - m["stagnation_exits"] - m["eod_exits"])
    m["scaled_trades"] = int(df["scaled"].sum()) if "scaled" in df.columns else 0

    # Signal stats
    if sig_df is not None and not sig_df.empty:
        day_sigs = sig_df
        total_sigs = len(day_sigs)
        traded = int((day_sigs["decision"] == "TRADED").sum()) if "decision" in day_sigs.columns else 0
        skipped = total_sigs - traded
        vol_skips = int((day_sigs.get("skip_reason", "") == "volume_filter").sum()) if "skip_reason" in day_sigs.columns else 0
        body_skips = int((day_sigs.get("skip_reason", "") == "body_filter").sum()) if "skip_reason" in day_sigs.columns else 0
        m["signals_total"] = int(total_sigs)
        m["signals_traded"] = int(traded)
        m["signals_skipped"] = int(skipped)
        m["volume_skip_rate"] = round(vol_skips / total_sigs, 3) if total_sigs else 0.0
        m["body_skip_rate"] = round(body_skips / total_sigs, 3) if total_sigs else 0.0
    else:
        m.update({"signals_total": 0, "signals_traded": 0, "signals_skipped": 0,
                  "volume_skip_rate": 0.0, "body_skip_rate": 0.0})

    return m


def check_acceptance(m: dict, capital: float) -> list[tuple[str, str, str, str]]:
    """Return list of (metric, status, actual, threshold)."""
    checks = []

    win_rate = m.get("win_rate", 0)
    checks.append(("Win rate", "PASS" if win_rate >= ACCEPTANCE["min_win_rate"] else "FAIL",
                   f"{win_rate*100:.1f}%", f">= {ACCEPTANCE['min_win_rate']*100:.0f}%"))

    pf = m.get("profit_factor", 0)
    checks.append(("Profit factor", "PASS" if pf >= ACCEPTANCE["min_profit_factor"] else "FAIL",
                   f"{pf:.2f}", f">= {ACCEPTANCE['min_profit_factor']:.2f}"))

    exp_r = m.get("expectancy_r", 0)
    checks.append(("Expectancy (R)", "PASS" if exp_r >= ACCEPTANCE["min_expectancy_r"] else "FAIL",
                   f"{exp_r:.3f}R", f">= {ACCEPTANCE['min_expectancy_r']:.2f}R"))

    dd_pct = m.get("max_drawdown_pct", 0)
    checks.append(("Max drawdown", "PASS" if dd_pct <= ACCEPTANCE["max_drawdown_pct"] else "FAIL",
                   f"{dd_pct*100:.1f}%", f"<= {ACCEPTANCE['max_drawdown_pct']*100:.0f}%"))

    single_loss = m.get("largest_loss", 0)
    planned_risk_per_trade = 9100.0  # BANKNIFTY default; approximate
    loss_r = safe_div(single_loss, planned_risk_per_trade, -999)
    checks.append(("Largest loss (R)", "PASS" if loss_r >= ACCEPTANCE["max_single_loss_r"] else "FAIL",
                   f"{loss_r:.2f}R", f">= {ACCEPTANCE['max_single_loss_r']:.1f}R"))

    consec = m.get("consecutive_losses", 0)
    checks.append(("Max consecutive losses", "PASS" if consec <= ACCEPTANCE["max_consecutive_losses"] else "FAIL",
                   f"{consec}", f"<= {ACCEPTANCE['max_consecutive_losses']}"))

    vol_skip = m.get("volume_skip_rate", 0)
    checks.append(("Volume skip rate", "PASS" if vol_skip <= ACCEPTANCE["max_volume_skip_rate"] else "FAIL",
                   f"{vol_skip*100:.0f}%", f"<= {ACCEPTANCE['max_volume_skip_rate']*100:.0f}%"))

    body_skip = m.get("body_skip_rate", 0)
    checks.append(("Body skip rate", "PASS" if body_skip <= ACCEPTANCE["max_body_skip_rate"] else "FAIL",
                   f"{body_skip*100:.0f}%", f"<= {ACCEPTANCE['max_body_skip_rate']*100:.0f}%"))

    return checks


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------
def fmt_pnl(x: float) -> str:
    return f"{x:+,.0f}"


def build_report(target_day: date, capital: float, all_dates: bool = False) -> str:
    lines = []
    header = "MOTHER CANDLE DAILY STRATEGY REPORT"
    if all_dates:
        header += " (ALL AVAILABLE DATES)"
    else:
        header += f" — {target_day.strftime('%d-%b-%Y')} IST"
    lines.append("=" * 88)
    lines.append(header)
    lines.append("=" * 88)
    lines.append(f"Generated : {now_ist().strftime('%d-%b-%Y %H:%M:%S %Z')}")
    lines.append(f"Capital   : Rs.{capital:,.0f}")
    lines.append("")

    per_exp = {}
    for tag in EXPERIMENTS:
        df = load_trades(tag)
        sig_df = load_signals(tag)
        daily_df = load_daily(tag)

        if not all_dates and not df.empty:
            df = df[df["_day"] == target_day]
        if not all_dates and not sig_df.empty:
            sig_df = sig_df[sig_df["_day"] == target_day]

        m = compute_metrics(df, sig_df, daily_df, capital, tag)
        per_exp[tag] = m

    # Combined
    combined_df = pd.concat([load_trades(t) for t in EXPERIMENTS if not load_trades(t).empty], ignore_index=True)
    if not all_dates and not combined_df.empty:
        combined_df = combined_df[combined_df["_day"] == target_day]
    combined_sig = pd.concat([load_signals(t) for t in EXPERIMENTS if not load_signals(t).empty], ignore_index=True)
    if not all_dates and not combined_sig.empty:
        combined_sig = combined_sig[combined_sig["_day"] == target_day]
    combined_metrics = compute_metrics(combined_df, combined_sig, None, capital, "COMBINED")
    per_exp["COMBINED"] = combined_metrics

    # Parameters monitored (read from systemd unit if available)
    lines.append("PARAMETERS MONITORED (expD systemd unit)")
    lines.append("-" * 88)
    try:
        import subprocess
        result = subprocess.run(
            ["cat", "/etc/systemd/system/mothercandle-expD.service"],
            capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "ExecStart" in line or "body-min" in line or "sl-pct" in line or \
                   "target-pct" in line or "volume-confirm" in line or "mc-reentry" in line or \
                   "stagnation" in line or "adx-heavy" in line:
                    lines.append(f"  {line.strip()}")
    except Exception:
        lines.append("  (could not read systemd unit)")
    lines.append("")

    # Metrics table
    lines.append("INDUSTRY-STANDARD METRICS")
    lines.append("-" * 88)
    col_headers = ["Metric", "expB", "expC", "expD", "COMBINED"]
    rows = [
        ("Trades (n)", lambda m: str(m["n_trades"])),
        ("Net P&L (Rs.)", lambda m: fmt_pnl(m["net_pnl"])),
        ("Gross profit (Rs.)", lambda m: f"{m['gross_profit']:+,.0f}"),
        ("Gross loss (Rs.)", lambda m: f"{m['gross_loss']:+,.0f}"),
        ("Profit factor", lambda m: f"{m['profit_factor']:.2f}"),
        ("Win rate (%)", lambda m: f"{m['win_rate']*100:.1f}"),
        ("Avg win (Rs.)", lambda m: f"{m['avg_win']:+,.0f}"),
        ("Avg loss (Rs.)", lambda m: f"{m['avg_loss']:+,.0f}"),
        ("Largest win (Rs.)", lambda m: f"{m['largest_win']:+,.0f}"),
        ("Largest loss (Rs.)", lambda m: f"{m['largest_loss']:+,.0f}"),
        ("Expectancy (R)", lambda m: f"{m['expectancy_r']:+.3f}R"),
        ("Max drawdown (%)", lambda m: f"{m['max_drawdown_pct']*100:.1f}%"),
        ("Max drawdown (Rs.)", lambda m: f"{m['max_drawdown_rs']:+,.0f}"),
        ("Avg hold (min)", lambda m: f"{m['avg_hold_min']:.1f}"),
        ("Max consecutive losses", lambda m: str(m["consecutive_losses"])),
        ("Stop exits", lambda m: str(m["stop_exits"])),
        ("Target exits", lambda m: str(m["target_exits"])),
        ("MC re-entry exits", lambda m: str(m["mc_exits"])),
        ("Stagnation exits", lambda m: str(m["stagnation_exits"])),
        ("EOD exits", lambda m: str(m["eod_exits"])),
        ("Scaled trades", lambda m: str(m["scaled_trades"])),
        ("Volume skip rate (%)", lambda m: f"{m['volume_skip_rate']*100:.0f}"),
        ("Body skip rate (%)", lambda m: f"{m['body_skip_rate']*100:.0f}"),
    ]

    # Column widths
    widths = [26, 10, 10, 10, 12]
    header_row = "".join(h.ljust(w) for h, w in zip(col_headers, widths))
    lines.append(header_row)
    lines.append("-" * 88)
    for label, fn in rows:
        vals = [fn(per_exp[t]) for t in ["expB", "expC", "expD", "COMBINED"]]
        line = label.ljust(widths[0]) + "".join(v.ljust(w) for v, w in zip(vals, widths[1:]))
        lines.append(line)
    lines.append("")

    # Acceptance criteria
    lines.append("ACCEPTANCE CRITERIA (per experiment)")
    lines.append("-" * 88)
    acc_header = ["Check", "Threshold", "expB", "expC", "expD"]
    acc_widths = [30, 18, 12, 12, 12]
    lines.append("".join(h.ljust(w) for h, w in zip(acc_header, acc_widths)))
    lines.append("-" * 88)

    all_pass = True
    check_names = [c[0] for c in check_acceptance(per_exp["expB"], capital)]
    threshold_map = {c[0]: c[3] for c in check_acceptance(per_exp["expB"], capital)}
    for cname in check_names:
        row = cname.ljust(acc_widths[0]) + threshold_map.get(cname, "").ljust(acc_widths[1])
        for tag in ["expB", "expC", "expD"]:
            checks = check_acceptance(per_exp[tag], capital)
            match = [c for c in checks if c[0] == cname]
            if match:
                _, status, actual, _ = match[0]
                cell = f"[{status}] {actual}"
                if status == "FAIL":
                    all_pass = False
            else:
                cell = "n/a"
            row += cell.ljust(12)
        lines.append(row)
    lines.append("")
    lines.append(f"OVERALL: {'ALL PASS' if all_pass else 'SOME FAILURES - REVIEW BEFORE SCALING'}")
    lines.append("")

    # Daily detail (if not all dates)
    if not all_dates and not combined_df.empty:
        lines.append("TRADE-LEVEL DETAIL — ENTRY / EXIT / STOP-LOSS PARAMETERS (today)")
        lines.append("-" * 130)
        detail = combined_df.sort_values("exit_time")

        # Header row (wide table)
        det_header = [
            ("Exit Time", 15), ("Exp", 5), ("Index", 9), ("Type", 4),
            ("Entry Prem", 9), ("Stop Loss", 9), ("Target", 9), ("Scale Trig", 9),
            ("Exit Prem", 9), ("Net P&L", 11), ("R", 7), ("Max Fav", 9), ("Max Adv", 9),
            ("Body", 6), ("Prem/ATR", 8), ("ADX", 6), ("Scaled", 7), ("Exit Reason", 26)
        ]
        det_widths = [w for _, w in det_header]
        header_cells = [h for h, _ in det_header]
        lines.append("".join(h.ljust(w) for h, w in zip(header_cells, det_widths)))
        lines.append("-" * 130)

        for _, r in detail.iterrows():
            t = str(r["exit_time"])[11:19] if pd.notna(r["exit_time"]) else "n/a"
            reason = str(r.get("exit_reason", ""))[:25]
            net_r = r.get("net_r", np.nan)
            net_r_str = f"{net_r:+.2f}R" if pd.notna(net_r) else "n/a"

            entry_prem = r.get("entry_premium", np.nan)
            stop_loss = r.get("stop_initial", r.get("stop_loss", np.nan))
            target = r.get("target_price", np.nan)
            scale_trig = r.get("scale_trigger_price", np.nan)
            exit_prem = r.get("exit_premium", np.nan)
            net_pnl = r.get("net_pnl", np.nan)
            max_fav = r.get("max_favorable", np.nan)
            max_adv = r.get("max_adverse", np.nan)
            body_ratio = r.get("body_ratio", np.nan)
            prem_atr = r.get("premium_atr", np.nan)
            adx_val = r.get("adx", np.nan)
            scaled = "YES" if r.get("scaled", False) else "no"

            def fmt(x, dec=0, sign=False):
                if pd.isna(x):
                    return "n/a"
                if dec > 0:
                    return f"{x:>{dec}.{dec}f}"
                return f"{x:+,.0f}" if sign else f"{x:>,.0f}"

            line = (f"{t:<15} {str(r['tag'])[:4]:<5} {str(r['index'])[:8]:<9} "
                    f"{str(r['option_type'])[:3]:<4} "
                    f"{fmt(entry_prem):>9} {fmt(stop_loss):>9} {fmt(target):>9} {fmt(scale_trig):>9} "
                    f"{fmt(exit_prem):>9} {fmt(net_pnl, sign=True):>11} {net_r_str:<7} "
                    f"{fmt(max_fav):>9} {fmt(max_adv):>9} "
                    f"{fmt(body_ratio, 2):>6} {fmt(prem_atr, 2):>8} {fmt(adx_val, 1):>6} "
                    f"{scaled:<7} {reason}")
            lines.append(line)
        lines.append("")

        # Column legend
        lines.append("  Columns: Entry Prem = entry premium | Stop Loss = initial stop | Target = target price |")
        lines.append("  Scale Trig = scale-in trigger (+20%) | Exit Prem = fill price at exit | Max Fav/Adv =")
        lines.append("  maximum favorable / adverse premium during trade | Body = breakout body ratio |")
        lines.append("  Prem/ATR = premium divided by ATR(14) | ADX = ADX(14) at signal | Scaled = did +20% scale-in fill")
        lines.append("")

    # --- ORB Metrics (Opening Range Breakout) ---
    if not all_dates:
        orb = {}
        for tag in EXPERIMENTS:
            o = compute_orb_metrics(tag, target_day)
            if o:
                orb[tag] = o
        if orb:
            lines.append("ORB METRICS — OPENING RANGE BREAKOUT (09:15-09:30 first candle)")
            lines.append("-" * 100)
            orb_header = ["Index", "ORB High", "ORB Low", "Width (pts)", "Width (%)", "Day Range (pts)"]
            orb_widths = [12, 12, 12, 12, 12, 16]
            lines.append("".join(h.ljust(w) for h, w in zip(orb_header, orb_widths)))
            lines.append("-" * 100)
            for index in ["NIFTY", "BANKNIFTY"]:
                row_cells = [index]
                for tag in ["expB", "expC", "expD"]:
                    if tag in orb and index in orb[tag]:
                        d = orb[tag][index]
                        row_cells.append(
                            f"{d['orb_high']:>11,.1f} {d['orb_low']:>11,.1f} "
                            f"{d['orb_width']:>11,.1f} {d['orb_width_pct']:>10.2f}% "
                            f"{d['day_range']:>14,.1f}"
                        )
                    else:
                        row_cells.append(" " * 62)
                line = row_cells[0].ljust(orb_widths[0])
                for i, cell in enumerate(row_cells[1:], start=1):
                    line += cell.ljust(orb_widths[i])
                lines.append(line)
            lines.append("")

            # Breakout success / false breakout rates
            lines.append("BREAKOUT QUALITY (from trades taken today)")
            lines.append("-" * 100)
            bh_header = ["Exp", "Total Trades", "Target Hits", "Stop Hits", "Success Rate", "False Breakout Rate"]
            bh_widths = [8, 14, 13, 11, 16, 22]
            lines.append("".join(h.ljust(w) for h, w in zip(bh_header, bh_widths)))
            lines.append("-" * 100)
            for tag in ["expB", "expC", "expD"]:
                if tag in orb:
                    d = orb[tag]
                    lines.append(
                        f"{tag:<8} {d.get('total_trades',0):>13} {d.get('target_hits',0):>12} "
                        f"{d.get('stop_hits',0):>10} {d.get('breakout_success_rate',0)*100:>14.1f}% "
                        f"{d.get('false_breakout_rate',0)*100:>20.1f}%"
                    )
                else:
                    lines.append(f"{tag:<8} {'n/a':>13} {'n/a':>12} {'n/a':>10} {'n/a':>16} {'n/a':>22}")
            lines.append("")

    # --- Global Index Correlation ---
    if not all_dates:
        gi_snap = {}
        for tag in EXPERIMENTS:
            s = get_global_index_snapshot(tag, target_day)
            if s:
                gi_snap[tag] = s
        if gi_snap:
            lines.append("GLOBAL INDEX CORRELATION — ASIAN / EUR / US MARKETS")
            lines.append("-" * 100)
            gi_header = ["Index", "Region", "Price", "Chg %", "Trend"]
            gi_widths = [22, 10, 14, 10, 10]
            lines.append("".join(h.ljust(w) for h, w in zip(gi_header, gi_widths)))
            lines.append("-" * 100)

            # Use expD snapshot as primary (has all indices), fall back to any
            primary_tag = "expD" if "expD" in gi_snap else list(gi_snap.keys())[0]
            snap = gi_snap[primary_tag]

            region_map = {
                "Nifty 50 (IN)": "IN",
                "Bank Nifty (IN)": "IN",
                "S&P 500 (US)": "US",
                "Nasdaq (US)": "US",
                "Dow Jones (US)": "US",
                "Nikkei 225 (ASIA)": "ASIA",
                "Hang Seng (ASIA)": "ASIA",
                "FTSE 100 (EUR)": "EUR",
                "DAX (EUR)": "EUR",
                "Crude Oil": "COMM",
                "USD/INR": "FX",
            }
            for name in ["Nifty 50 (IN)", "Bank Nifty (IN)", "Nikkei 225 (ASIA)",
                         "Hang Seng (ASIA)", "FTSE 100 (EUR)", "DAX (EUR)",
                         "S&P 500 (US)", "Nasdaq (US)", "Dow Jones (US)",
                         "Crude Oil", "USD/INR"]:
                if name in snap:
                    d = snap[name]
                    lines.append(
                        f"{name:<22} {region_map.get(name,'?'):<10} "
                        f"{d['price']:>13,.2f} {d['chg_pct']:>+9.2f}% {d['trend']:<10}"
                    )
            lines.append("")

            # Weighted move and Nifty probability
            if "_weighted_move" in snap:
                lines.append(f"  Weighted global move: {snap['_weighted_move']:+.2f}% | "
                             f"Nifty up-probability: {snap.get('_nifty_up_prob','n/a')}% | "
                             f"Bias: {snap.get('_nifty_bias','n/a')}")
            lines.append("")

            # Correlation note
            lines.append("  Note: Compare index % changes with trade outcomes. If US/Asian indices")
            lines.append("  are strongly positive/negative and your breakouts fail, consider regime")
            lines.append("  filtering (reduce size or skip trades when global bias conflicts with setup).")
            lines.append("")

    # Signals skipped today
    if not all_dates and not combined_sig.empty:
        lines.append("SIGNAL SKIP REASONS (today)")
        lines.append("-" * 88)
        skip_counts = combined_sig["skip_reason"].value_counts() if "skip_reason" in combined_sig.columns else {}
        for reason, count in skip_counts.items():
            lines.append(f"  {reason}: {count}")
        lines.append("")

    # Recommendation
    lines.append("RECOMMENDATION")
    lines.append("-" * 88)
    combined = per_exp["COMBINED"]
    all_pass_checks = all(
        c[1] == "PASS" for tag in ["expB", "expC", "expD"] for c in check_acceptance(per_exp[tag], capital)
    )
    if all_dates:
        lines.append("  Cumulative view across all logged dates.")
        if combined["net_pnl"] > 0 and combined["profit_factor"] >= 1.10 and combined["win_rate"] >= 0.35:
            lines.append("  -> Cumulative metrics are acceptable. Consider forward-validation in paper before live capital.")
        else:
            lines.append("  -> Cumulative metrics NOT acceptable. Do not scale. Review entry filters and exit rules.")
    else:
        if all_pass_checks and combined["net_pnl"] > 0:
            lines.append("  -> All acceptance criteria PASS for today. Safe to continue at current size.")
        elif combined["net_pnl"] > -capital * 0.035:
            lines.append("  -> Today within daily loss limit but some criteria FAIL. Do not increase size; review failures.")
        else:
            lines.append("  -> Daily loss limit breached or criteria FAIL. STOP trading for the day; review before next session.")
    lines.append("")
    lines.append("  Review the trade-level detail above: check that stop losses were hit at the")
    lines.append("  intended levels, MC re-entry exits fired before stops on failed breakouts,")
    lines.append("  and stagnation stops closed non-moving trades before theta decay.")
    lines.append("")
    lines.append("=" * 88)
    lines.append("END OF REPORT")
    lines.append("=" * 88)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Daily Mother Candle strategy report")
    parser.add_argument("--date", type=str, default=None,
                        help="Date YYYY-MM-DD (IST). Default: today.")
    parser.add_argument("--all", action="store_true",
                        help="Report across all available dates (cumulative).")
    parser.add_argument("--capital", type=float, default=CAPITAL,
                        help=f"Starting capital (default: {CAPITAL:,.0f})")
    parser.add_argument("--report-file", type=str, default=None,
                        help="Also write report to this file.")
    args = parser.parse_args()

    target_day = None
    if args.date:
        target_day = datetime.strptime(args.date, "%Y-%m-%d").date()

    report = build_report(target_day, args.capital, all_dates=args.all)
    print(report)

    if args.report_file:
        with open(args.report_file, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")
        print(f"\nReport also written to: {args.report_file}")


if __name__ == "__main__":
    main()
