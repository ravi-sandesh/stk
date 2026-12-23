#!/usr/bin/env python3
"""Daily report summary for expC/expD/expE paper trading.

Reads trade logs, signal logs (with soft observability columns), and daily
summaries for all three experiments, then writes a text report with:
  * Per-experiment P&L, win rate, trade count
  * Soft-signal vs outcome analysis (expE only - richest soft fields)
  * Cross-experiment comparison
  * Insights and next steps for future analysis

Usage:
    python daily_report.py                    # today's report
    python daily_report.py --date 2026-12-21  # specific date
    python daily_report.py --out report.txt   # custom output file

All file paths are relative to $HOME/stock. Missing files are handled
gracefully (section marked N/A).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

STOCK_DIR = Path(os.environ.get("STOCK_DIR", Path.home() / "stock"))
BASE = STOCK_DIR

EXPERIMENTS = ["expC", "expD", "expE"]


def _read_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        return df
    except Exception as exc:
        print(f"WARNING: could not read {path}: {exc}", file=sys.stderr)
        return None


def _safe_num(val, default=0.0):
    try:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _pct(n: float, d: float) -> str:
    if pd.isna(d) or d == 0:
        return "n/a"
    return f"{n / d * 100:.1f}%"


def arm_daily(trade_csv: Path, signal_csv: Path, daily_csv: Path, tag: str,
              target_date: date) -> dict:
    """Aggregate one experiment's daily stats for a specific date."""
    result = {
        "tag": tag,
        "trades": 0,
        "wins": 0,
        "losses": 0,
        "net_pnl": 0.0,
        "gross_pnl": 0.0,
        "fees": 0.0,
        "avg_r": None,
        "pf": None,
        "win_rate": None,
        "avg_win": None,
        "avg_loss": None,
        "max_win": None,
        "max_loss": None,
        "exit_reasons": {},
        "signals": 0,
        "traded": 0,
        "skipped": 0,
        "aborted": 0,
        "skip_reasons": {},
        "day_start_capital": None,
        "day_end_capital": None,
        "day_pnl": None,
        "halted": False,
    }

    trades = _read_csv(trade_csv)
    if trades is not None and not trades.empty:
        t = trades.copy()
        if "entry_time" in t.columns:
            t["entry_time"] = pd.to_datetime(t["entry_time"], errors="coerce")
            t = t.dropna(subset=["entry_time"])
            t = t[t["entry_time"].dt.date == target_date]
        result["trades"] = len(t)
        if len(t) > 0:
            if "net_pnl" in t.columns:
                t["net_pnl"] = pd.to_numeric(t["net_pnl"], errors="coerce")
                result["net_pnl"] = float(t["net_pnl"].sum())
            if "gross_pnl" in t.columns:
                t["gross_pnl"] = pd.to_numeric(t["gross_pnl"], errors="coerce")
                result["gross_pnl"] = float(t["gross_pnl"].sum())
            if "fees" in t.columns:
                t["fees"] = pd.to_numeric(t["fees"], errors="coerce")
                result["fees"] = float(t["fees"].sum())
            if "net_r" in t.columns:
                t["net_r"] = pd.to_numeric(t["net_r"], errors="coerce")
                result["avg_r"] = float(t["net_r"].mean())
                wins = t[t["net_r"] > 0]
                losses = t[t["net_r"] < 0]
                result["wins"] = int(len(wins))
                result["losses"] = int(len(losses))
                if len(wins):
                    result["avg_win"] = float(wins["net_r"].mean())
                    result["max_win"] = float(wins["net_r"].max())
                if len(losses):
                    result["avg_loss"] = float(losses["net_r"].mean())
                    result["max_loss"] = float(losses["net_r"].min())
                gw = float(wins["net_r"].sum()) if len(wins) else 0.0
                gl = float(abs(losses["net_r"].sum())) if len(losses) else 0.0
                result["pf"] = gw / gl if gl else (float("inf") if gw else None)
                result["win_rate"] = len(wins) / len(t) * 100
        if "exit_reason" in t.columns and len(t) > 0:
            result["exit_reasons"] = t["exit_reason"].value_counts().to_dict()

    signals = _read_csv(signal_csv)
    if signals is not None and not signals.empty:
        s = signals.copy()
        if "signal_time" in s.columns:
            s["signal_time"] = pd.to_datetime(s["signal_time"], errors="coerce")
            s = s[s["signal_time"].dt.date == target_date]
        result["signals"] = len(s)
        if len(s) > 0 and "decision" in s.columns:
            dec = s["decision"].value_counts().to_dict()
            result["traded"] = int(dec.get("TRADED", 0))
            result["skipped"] = int(dec.get("SKIPPED", 0))
            result["aborted"] = int(dec.get("ABORTED", 0))
        if len(s) > 0 and "skip_reason" in s.columns:
            result["skip_reasons"] = s["skip_reason"].value_counts().to_dict()

    daily = _read_csv(daily_csv)
    if daily is not None and not daily.empty:
        row = daily.iloc[-1]
        result["day_start_capital"] = _safe_num(row.get("balance"))
        result["day_end_capital"] = _safe_num(row.get("end_capital"))
        result["day_pnl"] = _safe_num(row.get("day_pnl"))
        result["halted"] = bool(row.get("halted", False))

    return result


def expE_soft_analysis(signal_csv: Path, trade_csv: Path,
                       target_date: date) -> dict:
    """Analyze soft signals vs trade outcome for expE."""
    result = {
        "signals_with_soft": 0,
        "trades_with_soft": 0,
        "soft_features": {},
        "signal_outcome_correlation": {},
        "global_bias_vs_outcome": {},
        "gap_vs_outcome": {},
        "oi_buildup_vs_outcome": {},
        "const_breakout_vs_outcome": {},
        "basis_vs_outcome": {},
        "arb_opportunity_vs_outcome": {},
        "option_flow_vs_outcome": {},
        "hedge_verdict_vs_outcome": {},
        "whiplash_vs_outcome": {},
        "option_move_vs_outcome": {},
    }

    sig = _read_csv(signal_csv)
    trd = _read_csv(trade_csv)

    if sig is None or sig.empty:
        return result

    # Filter signals to target date
    if "signal_time" in sig.columns:
        sig["signal_time"] = pd.to_datetime(sig["signal_time"], errors="coerce")
        sig = sig[sig["signal_time"].dt.date == target_date]

    # Identify which columns exist
    cols = set(sig.columns)
    soft_cols = [
        "gap_pct", "gap_dir", "idx_corr", "idx_corr_regime",
        "oi_buildup", "oi_change_pct", "spot_change_pct",
        "const_breakout_long_count", "const_breakout_short_count",
        "global_bias", "global_prob", "breadth_pct",
        "ff_breadth_pct", "breadth_gap_pct",
        "breadth_ex_top5_pct", "global_asia_bias",
        "india_vix", "adx", "body_ratio",
        "constituent_dispersion_pct", "option_straddle_pct",
        "option_straddle_chg_pct", "option_oi_chg_pct",
        "option_spot_chg_pct", "option_move_major",
        "arb_basis_pp", "arb_basis_direction", "arb_basis_alert",
        "arb_opportunity", "option_flow_bias",
        "option_vs_basket_divergence", "basket_signal",
        "hedge_instrument", "hedge_cost_pct", "hedge_verdict",
        "hedged_basket_makes_sense", "hedge_basis_risk",
        "whiplash_score", "whiplash_level", "hedge_tier",
        "insurance_cost_pct",
    ]
    present = [c for c in soft_cols if c in cols]
    result["signals_with_soft"] = len(sig)
    result["soft_features"] = {c: int(sig[c].notna().sum()) for c in present}

    # Join signals with trades on signal_id if possible
    merge_cols = ["signal_id", "net_r"]
    if "decision" in trd.columns:
        merge_cols.append("decision")
    if trd is not None and not trd.empty and "signal_id" in sig.columns and "signal_id" in trd.columns:
        # Filter trades to target date
        if "entry_time" in trd.columns:
            trd["entry_time"] = pd.to_datetime(trd["entry_time"], errors="coerce")
            trd = trd[trd["entry_time"].dt.date == target_date]
        merged = sig.merge(trd[merge_cols], on="signal_id", how="inner", suffixes=("", "_trade"))
        result["trades_with_soft"] = len(merged)

        if not merged.empty and "net_r" in merged.columns:
            merged["net_r"] = pd.to_numeric(merged["net_r"], errors="coerce")

            # Global bias vs outcome
            if "global_bias" in merged.columns:
                gb = merged.groupby("global_bias")["net_r"].agg(["count", "mean", "sum"])
                result["global_bias_vs_outcome"] = gb.to_dict()

            # Gap dir vs outcome
            if "gap_dir" in merged.columns:
                gd = merged.groupby("gap_dir")["net_r"].agg(["count", "mean", "sum"])
                result["gap_vs_outcome"] = gd.to_dict()

            # OI buildup vs outcome
            if "oi_buildup" in merged.columns:
                ob = merged.groupby("oi_buildup")["net_r"].agg(["count", "mean", "sum"])
                result["oi_buildup_vs_outcome"] = ob.to_dict()

            # Constituent breakout count vs outcome
            if "const_breakout_long_count" in merged.columns and "const_breakout_short_count" in merged.columns:
                merged["net_breakout"] = merged["const_breakout_long_count"] - merged["const_breakout_short_count"]
                merged["net_r_num"] = pd.to_numeric(merged["net_r"], errors="coerce")
                cb = merged.groupby("net_breakout")["net_r_num"].agg(["count", "mean", "sum"])
                result["const_breakout_vs_outcome"] = cb.to_dict()

            def _group_vs_outcome(col: str) -> dict:
                if col not in merged.columns:
                    return {}
                g = merged.dropna(subset=[col]).groupby(col)["net_r"].agg(
                    ["count", "mean", "sum"])
                return g.to_dict() if not g.empty else {}

            # New log-only relative-value / basket-hedge / whiplash features.
            result["basis_vs_outcome"] = _group_vs_outcome("arb_basis_direction")
            result["arb_opportunity_vs_outcome"] = _group_vs_outcome(
                "arb_opportunity")
            result["option_flow_vs_outcome"] = _group_vs_outcome(
                "option_flow_bias")
            result["hedge_verdict_vs_outcome"] = _group_vs_outcome(
                "hedge_verdict")
            result["whiplash_vs_outcome"] = _group_vs_outcome(
                "whiplash_level")
            result["option_move_vs_outcome"] = _group_vs_outcome(
                "option_move_major")

    return result


def _print_group_vs_outcome(line, title: str, table: dict) -> None:
    if not table or "count" not in table:
        return
    line(f"  {title}:")
    for key in table.get("count", {}):
        n = table["count"][key]
        mean_r = table["mean"].get(key)
        sum_r = table["sum"].get(key)
        mean_txt = "n/a" if mean_r is None or pd.isna(mean_r) else f"{mean_r:+.2f}"
        sum_txt = "n/a" if sum_r is None or pd.isna(sum_r) else f"{sum_r:+.2f}"
        line(f"    {key}: n={n}, avg R={mean_txt}, sum R={sum_txt}")
    line("")


def _daily_soft_snapshot(target_date: date) -> Optional[pd.Series]:
    """Latest expE daily.csv row for target_date, or None."""
    path = BASE / "live_paper_trade_log_expE_daily.csv"
    daily = _read_csv(path)
    if daily is None or daily.empty or "day" not in daily.columns:
        return None
    day_str = target_date.isoformat()
    rows = daily[daily["day"].astype(str) == day_str]
    if rows.empty:
        return None
    return rows.iloc[-1]


def fmt_money(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    return f"{x:+,.2f}"


def fmt_r(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    return f"{x:+.2f}R"


def build_report(target_date: date) -> str:
    lines = []
    line = lines.append

    line("=" * 72)
    line(f"MOTHER CANDLE PAPER TRADING - DAILY REPORT")
    line(f"Date: {target_date.isoformat()} ({target_date.strftime('%A')})")
    line(f"Experiments: expC, expD, expE")
    line("=" * 72)
    line("")

    # ---- Per-experiment summary ----
    line("-" * 72)
    line("1. PER-EXPERIMENT SUMMARY")
    line("-" * 72)

    results = {}
    for tag in EXPERIMENTS:
        r = arm_daily(
            BASE / f"live_paper_trade_log_{tag}.csv",
            BASE / f"live_paper_trade_log_{tag}_signals.csv",
            BASE / f"live_paper_trade_log_{tag}_daily.csv",
            tag,
            target_date,
        )
        results[tag] = r

        line(f"  {tag}:")
        line(f"    Trades: {r['trades']}  |  Wins: {r['wins']}  Losses: {r['losses']}")
        line(f"    Net P&L: {fmt_money(r['net_pnl'])}  |  Gross: {fmt_money(r['gross_pnl'])}  |  Fees: {fmt_money(r['fees'])}")
        pf_val = r["pf"]
        if pf_val is None:
            pf_str = "n/a"
        elif pf_val == float("inf"):
            pf_str = "inf"
        else:
            pf_str = f"{pf_val:.2f}"
        line(f"    Win rate: {_pct(r['wins'], r['trades']) if r['trades'] else 'n/a'}  |  Avg R: {fmt_r(r['avg_r'])}  |  PF: {pf_str}")
        if r["avg_win"] is not None:
            line(f"    Avg win: {fmt_r(r['avg_win'])}  |  Avg loss: {fmt_r(r['avg_loss'])}  |  Max win: {fmt_r(r['max_win'])}  |  Max loss: {fmt_r(r['max_loss'])}")
        if r["exit_reasons"]:
            line(f"    Exit reasons: {dict(sorted(r['exit_reasons'].items(), key=lambda x: -x[1]))}")
        if r["signals"]:
            line(f"    Signals: {r['signals']} (traded {r['traded']}, skipped {r['skipped']}, aborted {r['aborted']})")
            if r["skip_reasons"]:
                line(f"      Skip reasons: {r['skip_reasons']}")
        if r["day_pnl"] is not None:
            line(f"    Day P&L (daily.csv): {fmt_money(r['day_pnl'])}  |  End capital: {fmt_money(r['day_end_capital'])}  |  Halted: {r['halted']}")
        line("")

    # ---- Cross-experiment comparison ----
    line("-" * 72)
    line("2. CROSS-EXPERIMENT COMPARISON")
    line("-" * 72)

    trades = {tag: results[tag]["trades"] for tag in EXPERIMENTS}
    net_pnl = {tag: results[tag]["net_pnl"] for tag in EXPERIMENTS}
    wr = {tag: results[tag]["win_rate"] for tag in EXPERIMENTS}
    avg_r = {tag: results[tag]["avg_r"] for tag in EXPERIMENTS}

    line(f"  Trades:     " + "  |  ".join(f"{tag}={trades[tag]}" for tag in EXPERIMENTS))
    line(f"  Net P&L:    " + "  |  ".join(f"{tag}={fmt_money(net_pnl[tag])}" for tag in EXPERIMENTS))
    wr_parts = []
    for tag in EXPERIMENTS:
        if results[tag]["trades"]:
            wr_parts.append(f"{tag}={results[tag]['win_rate']:.1f}%")
        else:
            wr_parts.append(f"{tag}=n/a")
    line(f"  Win rate:   " + "  |  ".join(wr_parts))
    line(f"  Avg R:      " + "  |  ".join(f"{tag}={fmt_r(avg_r[tag])}" for tag in EXPERIMENTS))
    line("")

    best_pnl = max(EXPERIMENTS, key=lambda t: net_pnl[t])
    worst_pnl = min(EXPERIMENTS, key=lambda t: net_pnl[t])
    line(f"  Best P&L:   {best_pnl} ({fmt_money(net_pnl[best_pnl])})")
    line(f"  Worst P&L:  {worst_pnl} ({fmt_money(net_pnl[worst_pnl])})")
    line("")

    # ---- expE soft signal analysis ----
    line("-" * 72)
    line("3. EXPE SOFT SIGNAL ANALYSIS (log-only observability)")
    line("-" * 72)

    soft = expE_soft_analysis(
        BASE / "live_paper_trade_log_expE_signals.csv",
        BASE / "live_paper_trade_log_expE.csv",
        target_date,
    )

    line(f"  Signals with soft fields: {soft['signals_with_soft']}")
    line(f"  Trades matched to soft fields: {soft['trades_with_soft']}")
    if soft["soft_features"]:
        line("  Soft feature coverage (non-null count):")
        for feat, cnt in sorted(soft["soft_features"].items()):
            line(f"    {feat}: {cnt}")
    line("")

    if soft["global_bias_vs_outcome"]:
        line("  Global bias vs trade outcome:")
        gb = soft["global_bias_vs_outcome"]
        for bias in gb.get("count", {}):
            n = gb["count"][bias]
            mean_r = gb["mean"][bias]
            sum_r = gb["sum"][bias]
            line(f"    {bias}: n={n}, avg R={mean_r:+.2f}, sum R={sum_r:+.2f}")
    line("")

    if soft["gap_vs_outcome"]:
        line("  Gap direction vs trade outcome:")
        gd = soft["gap_vs_outcome"]
        for direction in gd.get("count", {}):
            n = gd["count"][direction]
            mean_r = gd["mean"][direction]
            sum_r = gd["sum"][direction]
            line(f"    {direction}: n={n}, avg R={mean_r:+.2f}, sum R={sum_r:+.2f}")
    line("")

    if soft["oi_buildup_vs_outcome"]:
        line("  OI build-up type vs trade outcome:")
        ob = soft["oi_buildup_vs_outcome"]
        for bu in ob.get("count", {}):
            n = ob["count"][bu]
            mean_r = ob["mean"][bu]
            sum_r = ob["sum"][bu]
            line(f"    {bu}: n={n}, avg R={mean_r:+.2f}, sum R={sum_r:+.2f}")
    line("")

    if soft["const_breakout_vs_outcome"]:
        line("  Net constituent breakout count vs trade outcome:")
        cb = soft["const_breakout_vs_outcome"]
        for nb in cb.get("count", {}):
            n = cb["count"][nb]
            mean_r = cb["mean"][nb]
            sum_r = cb["sum"][nb]
            line(f"    net_breakout={nb}: n={n}, avg R={mean_r:+.2f}, sum R={sum_r:+.2f}")
    line("")

    _print_group_vs_outcome(line, "Index-vs-basket basis direction vs outcome",
                            soft["basis_vs_outcome"])
    _print_group_vs_outcome(line, "Arbitrage/basis review label vs outcome",
                            soft["arb_opportunity_vs_outcome"])
    _print_group_vs_outcome(line, "Option-flow bias vs outcome",
                            soft["option_flow_vs_outcome"])
    _print_group_vs_outcome(line, "Basket + main-option hedge verdict vs outcome",
                            soft["hedge_verdict_vs_outcome"])
    _print_group_vs_outcome(line, "Major option movement flag vs outcome",
                            soft["option_move_vs_outcome"])
    _print_group_vs_outcome(line, "Whiplash risk level vs outcome",
                            soft["whiplash_vs_outcome"])

    # Daily snapshot of the log-only relative-value / hedge / whiplash monitor.
    daily_soft = _daily_soft_snapshot(target_date)
    if daily_soft is not None:
        snapshot_lines = []
        for idx_key in ("nifty", "banknifty"):
            prefix = f"soft_{idx_key}_"
            cols = [c for c in daily_soft.index
                    if c.startswith(prefix) and any(
                        c.endswith(ship) for ship in (
                            "_basis_pp", "_basis_direction", "_basis_alert",
                            "_arb_opportunity", "_option_flow_bias",
                            "_option_vs_basket_divergence", "_option_move_major",
                            "_option_straddle_pct", "_option_straddle_chg_pct",
                            "_option_oi_chg_pct", "_basket_signal",
                            "_hedge_instrument", "_hedge_verdict",
                            "_hedge_cost_pct", "_hedged_basket_makes_sense",
                            "_hedge_basis_risk", "_whiplash_level",
                            "_whiplash_score", "_hedge_tier",
                            "_insurance_cost_pct", "_dispersion_pct"))]
            # Keep only the most informative subset (avoid duplicate suffixes
            # such as dispersion_pct matching both _dispersion_pct and
            # _basis_risk_dispersion_pct).
            seen_suffix = set()
            filtered = []
            for c in cols:
                suffix = c[len(prefix):]
                if suffix not in seen_suffix:
                    seen_suffix.add(suffix)
                    filtered.append(c)
            cols = filtered

            def _fmt_val(v):
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    return "n/a"
                if isinstance(v, float):
                    return f"{v:.3f}".rstrip("0").rstrip(".")
                return str(v)

            if cols:
                snapshot_lines.append(
                    f"    {idx_key.upper()}: " + ", ".join(
                        f"{c[len(prefix):]}={_fmt_val(daily_soft[c])}"
                        for c in cols))
        if snapshot_lines:
            line("  Daily soft snapshot (expE_daily.csv):")
            for row_line in snapshot_lines:
                line(row_line)
            line("")

    # ---- Insights ----
    line("-" * 72)
    line("4. INSIGHTS")
    line("-" * 72)

    insights = []

    # P&L comparison
    if results["expE"]["net_pnl"] < results["expC"]["net_pnl"]:
        insights.append(
            f"- expE underperformed expC today ({fmt_money(results['expE']['net_pnl'])} vs "
            f"{fmt_money(results['expC']['net_pnl'])}). expE's tighter -8% stop vs expC's -10% "
            f"stop may have caused premature exits on noise."
        )
    elif results["expE"]["net_pnl"] > results["expC"]["net_pnl"]:
        insights.append(
            f"- expE outperformed expC today ({fmt_money(results['expE']['net_pnl'])} vs "
            f"{fmt_money(results['expC']['net_pnl'])})."
        )
    else:
        insights.append("- expE and expC had identical P&L today.")

    if results["expD"]["net_pnl"] < results["expE"]["net_pnl"]:
        insights.append(
            f"- expD's stagnation stop preserved capital vs expE's hard stop "
            f"({fmt_money(results['expD']['net_pnl'])} vs {fmt_money(results['expE']['net_pnl'])}). "
            f"Consider whether expE's exit rule is too tight in choppy regimes."
        )

    # Global bias conflict
    if soft["global_bias_vs_outcome"]:
        gb = soft["global_bias_vs_outcome"]
        if "BULLISH" in gb.get("count", {}):
            # Check if BULLISH bias trades lost money
            bullish_mean = gb["mean"].get("BULLISH")
            if bullish_mean is not None and bullish_mean < 0:
                insights.append(
                    f"- Global BULLISH bias trades averaged {bullish_mean:+.2f}R (negative). "
                    f"The global-index signage conflict correctly flagged risk on SHORT trades "
                    f"during a BULLISH global regime."
                )

    # Gap analysis
    if soft["gap_vs_outcome"]:
        for direction, mean_r in soft["gap_vs_outcome"].get("mean", {}).items():
            if mean_r is not None and mean_r < 0:
                insights.append(
                    f"- Gap {direction} trades averaged {mean_r:+.2f}R. Trading into the gap "
                    f"direction may be detrimental."
                )

    # OI buildup
    if soft["oi_buildup_vs_outcome"]:
        ob = soft["oi_buildup_vs_outcome"]
        for bu, mean_r in ob.get("mean", {}).items():
            if mean_r is not None:
                insights.append(
                    f"- {bu} trades averaged {mean_r:+.2f}R ({ob['count'][bu]} trades)."
                )

    # Constituent breakout
    if soft["const_breakout_vs_outcome"]:
        cb = soft["const_breakout_vs_outcome"]
        # Check if positive net breakout (more LONG than SHORT breakouts) correlates with better outcomes
        nb_means = cb.get("mean", {})
        if nb_means:
            sorted_nb = sorted(nb_means.items())
            if len(sorted_nb) >= 2:
                first_mean = sorted_nb[0][1]
                last_mean = sorted_nb[-1][1]
                if first_mean is not None and last_mean is not None and last_mean > first_mean:
                    insights.append(
                        "- Higher net constituent breakout count (more LONG than SHORT breakouts "
                        "among top FF weights) correlated with better trade outcomes. Constituent "
                        "confirmation appears to add signal."
                    )

    # New soft relative-value / hedge / whiplash monitors.
    for title, table in (
            ("Basis", soft["basis_vs_outcome"]),
            ("Hedge verdict", soft["hedge_verdict_vs_outcome"]),
            ("Whiplash level", soft["whiplash_vs_outcome"]),
            ("Major option move", soft["option_move_vs_outcome"])):
        for key, mean_r in (table.get("mean", {}) if table else {}).items():
            if mean_r is not None and not pd.isna(mean_r):
                insights.append(
                    f"- {title} {key}: {table['count'][key]} trade(s), "
                    f"avg {mean_r:+.2f}R (log-only monitor; sample building)."
                )

    if not insights:
        insights.append("- No statistically meaningful patterns detected today (sample too small).")

    for insight in insights:
        line(f"  {insight}")
    line("")

    # ---- Next steps ----
    line("-" * 72)
    line("5. NEXT STEPS FOR FUTURE ANALYSIS")
    line("-" * 72)
    line("  1. Run this report daily after 15:40 IST to build a time series of soft-signal vs outcome.")
    line("  2. After 20-30 trading days, compute correlation between each soft feature and trade R to")
    line("     identify which soft signals have predictive value before promoting to hard filters.")
    line("  3. Compare expE (soft filters, -8% stop) vs expC (no soft filters, -10% stop) vs expD")
    line("     (-8% stop, stagnation exit) to isolate which rule changes drive P&L differences.")
    line("  4. If global_bias conflict or gap_dir shows consistent negative R, consider testing")
    line("     entry_filter_mode='hard' for those specific conditions in a shadow arm.")
    line("  5. Track constituent breakout alignment over time: does net_breakout > 0 predict wins?")
    line("  6. Collect historical FII/DII and option OI/PCR/GEX to backfill P7 soft practices that")
    line("     are currently unavailable for backtesting.")
    line("  7. Add friction (slippage ~0.03R/trade) to the backtest proxy so live exits can be")
    line("     validated against simulated results.")
    line("  8. Track the new log-only arbitrage/basis, basket+option-hedge and whiplash/insurance")
    line("     fields across 20-30 trading days; keep them log-only until statistically validated.")
    line("  9. Compare option-expiry/major-move days with basket-hedge verdicts to decide whether")
    line("     constituent baskets plus index-option hedges deserve a paper-only shadow arm.")
    line("")

    line("=" * 72)
    line("Report generated by daily_report.py")
    line("=" * 72)

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Daily report for expC/expD/expE paper trading")
    ap.add_argument("--date", type=str, default=None,
                    help="Target date YYYY-MM-DD (default: today)")
    ap.add_argument("--out", type=str, default=None,
                    help="Output file path (default: print to stdout)")
    args = ap.parse_args()

    if args.date:
        target_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    else:
        target_date = date.today()

    report = build_report(target_date)

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(report, encoding="utf-8")
        print(f"Report written to {out_path}")
    else:
        print(report)

    return 0


if __name__ == "__main__":
    sys.exit(main())
