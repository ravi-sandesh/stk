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
