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
from datetime import date, datetime, timedelta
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
        d = daily.copy()
        if "day" in d.columns:
            d = d[d["day"].astype(str) == target_date.isoformat()]
        if not d.empty:
            row = d.iloc[-1]
            result["day_end_capital"] = _safe_num(row.get("end_capital"))
            result["day_pnl"] = _safe_num(row.get("day_pnl"))
            # Daily logs store end_capital/day_pnl, not a balance column. Derive
            # starting capital from them; keep an explicit balance when present.
            balance = row.get("balance") if "balance" in d.columns else None
            if balance is not None and not (
                    isinstance(balance, float) and pd.isna(balance)):
                result["day_start_capital"] = _safe_num(balance)
            else:
                result["day_start_capital"] = (
                    result["day_end_capital"] - result["day_pnl"]
                    if result["day_end_capital"] is not None
                    and result["day_pnl"] is not None else None)
            result["halted"] = bool(row.get("halted", False))

    return result


def fg_shadow_daily(signals_csv: Path, trades_csv: Path,
                    target_date: date) -> dict:
    """Aggregate the failed-gap shadow arm for a specific date.

    Reads the expD virtual signal and trade CSVs (live_paper_trade_log_expD_
    fg_signals.csv / _fg.csv, or the _fgd_* long ledger) and returns per-date
    stats. Missing files are handled gracefully. The spot proxy stats are
    kept alongside the option-premium simulation fields (gross/net P&L, fees,
    slippage, option stop) so old ledgers keep working.
    """
    def _blank_bucket() -> dict:
        return {
            "signals": 0,
            "entries": 0,
            "stops": 0,
            "eod_exits": 0,
            "premium_stops": 0,
            "option_entries": 0,
            "option_wins": 0,
            "option_losses": 0,
            "option_net_pnl": 0.0,
            "option_gross_pnl": 0.0,
            "option_fees": 0.0,
            "option_slippage_cost": 0.0,
            "option_net_r": None,
            "net_r": None,
            "net_pts": 0.0,
            "wins": 0,
            "losses": 0,
        }

    def _apply_option_stats(dst: dict, frame) -> None:
        if frame is None or len(frame) == 0:
            return
        if "option_status" in frame.columns:
            ok = frame["option_status"].astype(str) == "ok"
            dst["option_entries"] += int(ok.sum())
        if "net_pnl" in frame.columns:
            net = pd.to_numeric(frame["net_pnl"], errors="coerce").dropna()
            if len(net) > 0:
                dst["option_net_pnl"] += float(net.sum())
                dst["option_wins"] += int((net > 0).sum())
                dst["option_losses"] += int((net < 0).sum())
        for key, col in (("option_gross_pnl", "gross_pnl"),
                         ("option_fees", "fees"),
                         ("option_slippage_cost", "slippage_cost")):
            if col in frame.columns:
                vals = pd.to_numeric(frame[col], errors="coerce").dropna()
                if len(vals) > 0:
                    dst[key] += float(vals.sum())
        if "option_net_r" in frame.columns:
            rv = pd.to_numeric(frame["option_net_r"],
                               errors="coerce").dropna()
            if len(rv) > 0:
                dst["option_net_r"] = (dst["option_net_r"] or 0.0) + float(
                    rv.sum())

    result = _blank_bucket()
    result["by_index"] = {}

    sig = _read_csv(signals_csv)
    if sig is not None and not sig.empty and "signal_time" in sig.columns:
        s = sig.copy()
        s["signal_time"] = pd.to_datetime(s["signal_time"], errors="coerce")
        s = s[s["signal_time"].dt.date == target_date]
        result["signals"] = int(len(s))
        if len(s) > 0 and "index" in s.columns:
            for idx in s["index"].unique():
                result["by_index"].setdefault(str(idx), _blank_bucket())
                result["by_index"][str(idx)]["signals"] += int(
                    (s["index"] == idx).sum())

    trd = _read_csv(trades_csv)
    if trd is not None and not trd.empty and "entry_time" in trd.columns:
        t = trd.copy()
        t["entry_time"] = pd.to_datetime(t["entry_time"], errors="coerce")
        t = t[t["entry_time"].dt.date == target_date]
        result["entries"] = int(len(t))
        if len(t) > 0 and "index" in t.columns:
            for idx in t["index"].unique():
                result["by_index"].setdefault(str(idx), _blank_bucket())
                result["by_index"][str(idx)]["entries"] += int(
                    (t["index"] == idx).sum())
        if len(t) > 0 and "exit_reason" in t.columns:
            ex = t.dropna(subset=["exit_reason"])
            ex_reason = ex["exit_reason"].astype(str)
            ex_reason = ex_reason[ex_reason != ""]
            result["stops"] = int((ex_reason == "STOP").sum())
            result["eod_exits"] = int((ex_reason == "EOD").sum())
            result["premium_stops"] = int(
                (ex_reason == "PREMIUM_STOP").sum())
        _apply_option_stats(result, t)
        if len(t) > 0 and "r_multiple" in t.columns:
            t["r_multiple"] = pd.to_numeric(t["r_multiple"], errors="coerce")
            valid = t["r_multiple"].dropna()
            if len(valid) > 0:
                result["net_r"] = float(valid.sum())
                result["net_pts"] = float(
                    pd.to_numeric(t.get("move_pts", 0), errors="coerce")
                    .fillna(0.0).sum())
                result["wins"] = int((valid > 0).sum())
                result["losses"] = int((valid < 0).sum())
        # Per-index exit-reason and option stats must not depend on r_multiple
        # being present or valid: old ledgers and open (unfilled) rows still
        # carry exit_reason / option_status / net_pnl. Gate only net_r on the
        # per-index r_multiple validity.
        for idx in t["index"].unique():
            sub = t[t["index"] == idx]
            bi = result["by_index"].setdefault(str(idx), _blank_bucket())
            if "exit_reason" in sub.columns:
                sub_ex = sub.dropna(subset=["exit_reason"])
                sub_ex = sub_ex[sub_ex["exit_reason"].astype(str) != ""]
                sub_reason = sub_ex["exit_reason"].astype(str)
                bi["stops"] = int((sub_reason == "STOP").sum())
                bi["eod_exits"] = int((sub_reason == "EOD").sum())
                bi["premium_stops"] = int(
                    (sub_reason == "PREMIUM_STOP").sum())
            _apply_option_stats(bi, sub)
            if "r_multiple" in sub.columns:
                sub_valid = sub["r_multiple"].dropna()
                if len(sub_valid) > 0:
                    bi["net_r"] = float(sub_valid.sum())
                    bi["net_pts"] = float(
                        pd.to_numeric(sub.get("move_pts", 0),
                                      errors="coerce").fillna(0.0).sum())
                    bi["wins"] = int((sub_valid > 0).sum())
                    bi["losses"] = int((sub_valid < 0).sum())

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
        "option_pcr_chg", "option_gex_chg_cr", "gex_regime",
        "spot_vs_vwap_pct", "vwap_side", "vix1d_proxy", "vix1d_source",
        "vix_change_pct", "would_pass_second_close", "would_pass_retest",
        "wick_rejection_ratio", "volume_ratio",
        "arb_basis_pp", "arb_basis_direction", "arb_basis_alert",
        "arb_opportunity", "option_flow_bias",
        "option_vs_basket_divergence", "basket_signal",
        "hedge_instrument", "hedge_cost_pct", "hedge_verdict",
        "hedged_basket_makes_sense", "hedge_basis_risk",
        "whiplash_score", "whiplash_level", "hedge_tier",
        "insurance_cost_pct",
        "shadow_hedge_status", "shadow_hedge_instrument",
        "shadow_hedge_option_type", "shadow_hedge_strike",
        "shadow_hedge_notional_rupees", "shadow_hedge_cost_rupees",
        "shadow_hedge_cost_pct", "shadow_hedge_value_rupees",
        "shadow_hedge_benefit_rupees", "shadow_hedge_position_pnl_rupees",
        "shadow_hedge_position_pnl_pct_notional",
        "shadow_hedge_entry_verdict", "shadow_hedge_close_reason",
        "shadow_hedge_cost_total_rupees", "shadow_hedge_benefit_total_rupees",
        "shadow_hedge_net_pnl_rupees", "shadow_hedge_net_pnl_pct_capital",
        "shadow_hedge_day_pnl_with_hedge_rupees",
        "shadow_hedge_total_pnl_with_hedge_rupees",
        "vol_timing_signal", "vol_timing_score", "vol_timing_reasons",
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


def expE_shadow_hedge_summary(target_date: date) -> dict:
    """Paper-only shadow hedge cost/benefit/P&L summary from expE_daily.csv.

    The monitor is log-only: it never changes expE's ledger or sends orders.
    All figures below are a counterfactual overlay using the Black-Scholes
    VIX/spot proxy (5% OTM, ~7-day horizon, equal notional share per index).
    """
    path = BASE / "live_paper_trade_log_expE_daily.csv"
    daily = _read_csv(path)
    if daily is None or daily.empty or "day" not in daily.columns:
        return {}
    daily = daily.copy()
    daily["_day"] = daily["day"].astype(str).str[:10]
    daily = daily.drop_duplicates(subset=["_day"], keep="last")

    def row_has_shadow(row) -> bool:
        for c in ("soft_shadow_hedge_cost_rupees",
                  "soft_shadow_hedge_active_count",
                  "soft_nifty_shadow_hedge_status",
                  "soft_banknifty_shadow_hedge_status"):
            if c in row.index and pd.notna(row.get(c)):
                return True
        return False

    target_rows = daily[daily["_day"] == target_date.isoformat()]
    target_row = target_rows.iloc[-1] if not target_rows.empty else None
    live = daily[daily["_day"] <= target_date.isoformat()]
    live_shadow = live[live.apply(row_has_shadow, axis=1)] if not live.empty else live

    def _num(row, col):
        if row is None or col not in row.index:
            return None
        val = row.get(col)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _extract(row) -> dict:
        if row is None:
            return {}
        shadow_cols = (
            "soft_shadow_hedge_cost_rupees",
            "soft_shadow_hedge_active_count",
            "soft_shadow_hedge_net_pnl_rupees",
            "soft_nifty_shadow_hedge_status",
            "soft_banknifty_shadow_hedge_status",
        )
        if not any(c in row.index and pd.notna(row.get(c))
                   for c in shadow_cols):
            return {}
        return {
            "active_count": _num(row, "soft_shadow_hedge_active_count"),
            "closed_count": _num(row, "soft_shadow_hedge_closed_count"),
            "cost": _num(row, "soft_shadow_hedge_cost_rupees"),
            "cost_pct_capital": _num(row, "soft_shadow_hedge_cost_pct_capital"),
            "benefit": _num(row, "soft_shadow_hedge_benefit_rupees"),
            "benefit_pct_capital": _num(
                row, "soft_shadow_hedge_benefit_pct_capital"),
            "net_benefit": _num(row, "soft_shadow_hedge_net_benefit_rupees"),
            "benefit_cost_ratio": _num(
                row, "soft_shadow_hedge_benefit_cost_ratio"),
            "net_pnl": _num(row, "soft_shadow_hedge_net_pnl_rupees"),
            "net_pnl_pct_capital": _num(
                row, "soft_shadow_hedge_net_pnl_pct_capital"),
            "day_pnl_unhedged": (
                _num(row, "soft_shadow_hedge_day_pnl_unhedged_rupees")
                if _num(row, "soft_shadow_hedge_day_pnl_unhedged_rupees")
                is not None else _num(row, "day_pnl")),
            "day_pnl_with_hedge": _num(
                row, "soft_shadow_hedge_day_pnl_with_hedge_rupees"),
            "total_pnl_unhedged": _num(
                row, "soft_shadow_hedge_total_pnl_unhedged_rupees"),
            "total_pnl_with_hedge": _num(
                row, "soft_shadow_hedge_total_pnl_with_hedge_rupees"),
        }

    target_info = _extract(target_row)
    cum_cost = cum_benefit = cum_net = cum_actual_day = 0.0
    activity_days = 0
    for _, r in live_shadow.iterrows():
        info = _extract(r)
        cost = info.get("cost") or 0.0
        benefit = info.get("benefit") or 0.0
        net = info.get("net_pnl") or 0.0
        day_actual = (info.get("day_pnl_unhedged")
                      if info.get("day_pnl_unhedged") is not None
                      else (_safe_num(r.get("day_pnl"))))
        cum_cost += cost
        cum_benefit += benefit
        cum_net += net
        cum_actual_day += day_actual
        if (cost != 0.0 or benefit != 0.0 or net != 0.0
                or (info.get("active_count") or 0) > 0
                or (info.get("closed_count") or 0) > 0):
            activity_days += 1
    cumulative = {
        "live_days": int(len(live_shadow)),
        "activity_days": int(activity_days),
        "cost": cum_cost,
        "benefit": cum_benefit,
        "net_benefit": cum_benefit - cum_cost,
        "benefit_cost_ratio": ((cum_benefit / cum_cost)
                               if cum_cost > 0 else None),
        "net_pnl": cum_net,
        "day_pnl_unhedged": cum_actual_day,
        "day_pnl_with_hedge": cum_actual_day + cum_net,
    }
    return {
        "has_shadow_data": bool(len(live_shadow) > 0),
        "target": target_info,
        "cumulative": cumulative,
    }


def _classify_trade_direction(outcome: Optional[str] = None,
                              net_r=None, net_pnl=None) -> Optional[str]:
    """Classify trade result direction for signal scoring.

    Prefer the sign of the realized R/P&L because outcome labels such as
    TRAIL, SCALED_SL, HALT_EXIT and EOD_EXIT can be either profitable or
    unprofitable. Fall back to the outcome label only when no numeric result
    is available.
    """
    for val in (net_r, net_pnl):
        if val is None:
            continue
        try:
            if pd.isna(val):
                continue
            f = float(val)
        except (TypeError, ValueError):
            continue
        if f != f:  # NaN
            continue
        if f > 0:
            return "UP"
        if f < 0:
            return "DOWN"
        return "FLAT"
    if outcome is None:
        return None
    o = str(outcome).strip().upper()
    if not o or o == "NAN":
        return None
    if any(k in o for k in ("WIN", "TARGET", "SCALED_WIN")):
        return "UP"
    if any(k in o for k in ("LOSS", "STOP", "SCALED_SL")):
        return "DOWN"
    if any(k in o for k in ("STAGNATION", "EOD", "SQUARE-OFF", "TRAIL")):
        return "FLAT"
    return None


# Human-readable comments for each scored signal / hard filter.
_SIGNAL_COMMENTS = {
    "option_straddle_pct": "Low IV (<1%) = theta headwind for long premium",
    "pcr_oi": "PCR > 1.0 = put skew, bearish for longs",
    "realized_vs_implied_ratio": "Realized << implied = premium decay environment",
    "gex_regime": "Negative gamma = dealers hedge into moves, dampens breakouts",
    "arb_basis_direction": "Index-rich basis = arbitrage distortion vs futures basket",
    "whiplash_level": "ELEVATED/HIGH = choppy, no-trend regime",
    "option_move_major": "Unstable OI/straddle = avoid breakout chase",
    "soft_alerts": "Breadth divergence alerts = narrow participation",
    "option_flow_bias": "Bearish option flow = headwind for longs",
}

_HARD_FILTER_COMMENTS = {
    "body_filter": "Breakout body vs avg8; expD adaptive 0.2-1.4x by regime, expC 0.6x/expE 1.0x static",
    "premium_atr": "Premium must be >= 2.5x ATR(14)",
    "volume_filter": "Bar volume must be >= 1.0x avg20",
    "late_entry": "No entries at/after 14:00 IST",
    "paper_mode": "Paper-mode gate (legacy expD)",
    "position_open": "One position per index at a time",
    "daily_loss": "Rule 1: 3.5% daily loss line halt",
    "window": "Time-bucket / session window filter",
}

def _signal_is_bearish(row: pd.Series, signal_name: str) -> Optional[bool]:
    """Return True if the soft signal is bearish for a LONG trade, False if bullish, None if neutral."""
    val = row.get(signal_name)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None

    if signal_name == "gex_regime":
        s = str(val).lower()
        if s == "negative":
            return True
        if s == "positive":
            return False
        return None

    if signal_name == "pcr_oi":
        try:
            f = float(val)
            if f > 1.0:
                return True
            if f < 0.8:
                return False
        except (TypeError, ValueError):
            pass
        return None

    if signal_name == "realized_vs_implied_ratio":
        try:
            return float(val) < 1.0
        except (TypeError, ValueError):
            return None

    if signal_name == "whiplash_level":
        s = str(val).upper()
        if s in ("ELEVATED", "HIGH"):
            return True
        if s == "LOW":
            return None
        return None

    if signal_name == "option_straddle_pct":
        try:
            return float(val) < 1.0
        except (TypeError, ValueError):
            return None

    if signal_name == "option_move_major":
        try:
            f = float(val)
            if f > 0:
                return True
            if f == 0:
                return None
        except (TypeError, ValueError):
            s = str(val).lower()
            if s == "true":
                return True
            if s == "false":
                return None
        return None

    if signal_name == "soft_alerts":
        s = str(val)
        if "ew_ff_breadth_divergence" in s or "index_up_breadth_weak" in s:
            return True
        return None

    if signal_name == "arb_basis_direction":
        if str(val) == "index_rich":
            return True
        return None

    if signal_name == "option_flow_bias":
        s = str(val).lower()
        if s == "bearish":
            return True
        if s == "bullish":
            return False
        return None

    return None


def score_soft_signals_daily(target_date: date) -> dict:
    """Score each soft signal's directional call vs trade result for all experiments.

    Reads are expressed for a LONG trade and inverted for SHORT trades:
    a bearish-for-trade read on a DOWN/FLAT result = correct; a bullish-for-trade
    read on an UP result = correct. Neutral reads are not counted.
    Score = correct - incorrect.

    Virtual impact: if the soft signal had been a hard filter blocking all trades
    where the signal was bearish-for-trade, what P&L would have been saved
    (losers avoided) vs missed (winners skipped)? Reported as rupee impact per
    signal. Direction and impact use signed realized results, not outcome labels.
    """
    scoring = {}
    signal_cols = [
        "gex_regime", "pcr_oi", "realized_vs_implied_ratio", "whiplash_level",
        "option_straddle_pct", "option_move_major", "soft_alerts",
        "arb_basis_direction", "option_flow_bias",
    ]

    # Pooled virtual-impact accumulators across all experiments.
    vir_saved = {c: 0.0 for c in signal_cols}   # P&L avoided on losers/flat
    vir_missed = {c: 0.0 for c in signal_cols}   # P&L forgone on winners
    vir_n_losers = {c: 0 for c in signal_cols}
    vir_n_winners = {c: 0 for c in signal_cols}

    for tag in EXPERIMENTS:
        sig_path = BASE / f"live_paper_trade_log_{tag}_signals.csv"
        trd_path = BASE / f"live_paper_trade_log_{tag}.csv"
        sig = _read_csv(sig_path)
        trd = _read_csv(trd_path)
        if sig is None or sig.empty or trd is None or trd.empty:
            continue

        sig = sig.copy()
        trd = trd.copy()
        if "signal_time" in sig.columns:
            sig["signal_time"] = pd.to_datetime(sig["signal_time"], errors="coerce")
            sig = sig[sig["signal_time"].dt.date == target_date]
        if "entry_time" in trd.columns:
            trd["entry_time"] = pd.to_datetime(trd["entry_time"], errors="coerce")
            trd = trd[trd["entry_time"].dt.date == target_date]

        if "signal_id" not in sig.columns or "signal_id" not in trd.columns:
            continue

        merged = sig.merge(
            trd[["signal_id", "net_r", "outcome", "net_pnl"]],
            on="signal_id", how="inner", suffixes=("", "_trade")
        )
        if merged.empty:
            continue

        merged["_direction"] = merged.apply(
            lambda r: _classify_trade_direction(
                r.get("outcome"), net_r=r.get("net_r"),
                net_pnl=r.get("net_pnl")),
            axis=1,
        )
        merged["_net_pnl"] = pd.to_numeric(merged["net_pnl"], errors="coerce")

        for col in signal_cols:
            if col not in merged.columns:
                continue
            key = f"soft:{col}"
            if key not in scoring:
                scoring[key] = {"type": "soft", "signal": col, "calls": 0,
                                "correct": 0, "incorrect": 0, "neutral": 0,
                                "blocked": 0}

            for _, row in merged.iterrows():
                bearish_long = _signal_is_bearish(row, col)
                if bearish_long is None:
                    scoring[key]["neutral"] += 1
                    continue
                direction = row["_direction"]
                if direction is None or pd.isna(direction):
                    # Unresolvable outcome: do not count a call.
                    continue
                side = str(row.get("side", "")).strip().upper()
                bearish = (not bearish_long) if side == "SHORT" else bool(bearish_long)
                scoring[key]["calls"] += 1
                pnl = row["_net_pnl"]
                pnl_val = float(pnl) if pd.notna(pnl) else None
                if direction == "DOWN":
                    scoring[key]["correct" if bearish else "incorrect"] += 1
                elif direction == "FLAT":
                    scoring[key]["correct" if bearish else "incorrect"] += 1
                elif direction == "UP":
                    scoring[key]["incorrect" if bearish else "correct"] += 1
                if bearish and pnl_val is not None:
                    if pnl_val < 0:
                        vir_saved[col] += abs(pnl_val)
                        vir_n_losers[col] += 1
                    elif pnl_val > 0:
                        vir_missed[col] += pnl_val
                        vir_n_winners[col] += 1

    # Attach pooled virtual impact to scoring entries after all arms are read.
    for col in signal_cols:
        key = f"soft:{col}"
        if key not in scoring:
            continue
        saved = vir_saved[col]
        missed = vir_missed[col]
        net = saved - missed
        n_l = vir_n_losers[col]
        n_w = vir_n_winners[col]
        if n_l or n_w:
            impact_str = (
                f"Virtual: would have saved Rs.{saved:,.0f} on {n_l} loser(s), "
                f"missed Rs.{missed:,.0f} on {n_w} winner(s), net Rs.{net:+,.0f}"
            )
        else:
            impact_str = "Virtual: no bearish-signalled trades taken"
        scoring[key]["impact"] = impact_str
        scoring[key]["impact_value"] = net
        scoring[key]["comments"] = _SIGNAL_COMMENTS.get(col, "")

    for key, v in scoring.items():
        if v["type"] != "soft":
            continue
        total = v["correct"] + v["incorrect"]
        v["accuracy"] = (v["correct"] / total * 100) if total else None
        v["score"] = v["correct"] - v["incorrect"]
        if "impact" not in v:
            v["impact"] = "Virtual: no traded signals"
            v["impact_value"] = 0.0
            v["comments"] = _SIGNAL_COMMENTS.get(v["signal"], "")

    return scoring


def score_hard_signals_daily(target_date: date) -> dict:
    """Score hard entry filters vs trade outcomes.

    Hard filters are AND-gated entry gates, not directional signals.
    * Blocked trades: counterfactual P&L unknown unless the same signal
      was taken in another experiment — then we know the real outcome
      and can attribute real P&L saved/lost to the hard filter.
    * Traded trades: all passed every hard filter, so no single filter
      can be credited or blamed for the outcome.

    All entries tagged type="hard".
    """
    scoring = {}
    hard_filters = ["body_filter", "premium_atr", "volume_filter", "late_entry",
                    "paper_mode", "position_open", "daily_loss", "window"]

    # ------------------------------------------------------------------
    # Step 1: Collect all TRADED trades across experiments for this date,
    # keyed by signal_id with per-arm P&L so parallel arms do not overwrite
    # each other and outcomes can be compared without tag collisions.
    # ------------------------------------------------------------------
    traded_lookup: dict[str, dict[str, float]] = {}  # signal_id -> {tag: net_pnl}
    for tag in EXPERIMENTS:
        sig_path = BASE / f"live_paper_trade_log_{tag}_signals.csv"
        trd_path = BASE / f"live_paper_trade_log_{tag}.csv"
        sig = _read_csv(sig_path)
        trd = _read_csv(trd_path)
        if sig is None or sig.empty or trd is None or trd.empty:
            continue
        sig = sig.copy()
        trd = trd.copy()
        if "signal_time" in sig.columns:
            sig["signal_time"] = pd.to_datetime(sig["signal_time"], errors="coerce")
            sig = sig[sig["signal_time"].dt.date == target_date]
        if "entry_time" in trd.columns:
            trd["entry_time"] = pd.to_datetime(trd["entry_time"], errors="coerce")
            trd = trd[trd["entry_time"].dt.date == target_date]
        if "signal_id" not in sig.columns or "signal_id" not in trd.columns:
            continue
        if "decision" not in sig.columns:
            continue
        traded = sig[sig["decision"] == "TRADED"]
        if traded.empty:
            continue
        merged = traded.merge(
            trd[["signal_id", "net_pnl"]], on="signal_id", how="inner",
            suffixes=("", "_trade")
        )
        for _, row in merged.iterrows():
            sid = row.get("signal_id")
            if pd.isna(sid) or str(sid).strip() == "":
                continue
            pnl = row.get("net_pnl")
            try:
                pnl = float(pnl) if pd.notna(pnl) else 0.0
            except (TypeError, ValueError):
                pnl = 0.0
            traded_lookup.setdefault(str(sid), {})[tag] = pnl

    # ------------------------------------------------------------------
    # Step 2: For each blocked trade, check if the same signal was taken
    # in another experiment — if so, the hard filter's real impact is the
    # P&L that was avoided (or missed) by not taking it. Count each unique
    # blocked signal once per filter so parallel arms cannot double-count
    # the same source trade.
    # ------------------------------------------------------------------
    seen_attr_signals: dict[str, set] = {}
    for tag in EXPERIMENTS:
        sig_path = BASE / f"live_paper_trade_log_{tag}_signals.csv"
        sig = _read_csv(sig_path)
        if sig is None or sig.empty:
            continue
        sig = sig.copy()
        if "signal_time" in sig.columns:
            sig["signal_time"] = pd.to_datetime(sig["signal_time"], errors="coerce")
            sig = sig[sig["signal_time"].dt.date == target_date]
        if "decision" not in sig.columns:
            continue

        skipped = sig[sig["decision"].isin(["SKIPPED", "ABORTED"])]
        for _, row in skipped.iterrows():
            reason = row.get("skip_reason")
            if pd.isna(reason) or reason not in hard_filters:
                continue
            key = f"hard:{reason}"
            if key not in scoring:
                scoring[key] = {
                    "type": "hard", "signal": reason, "calls": 0,
                    "correct": 0, "incorrect": 0, "neutral": 0,
                    "blocked": 0, "real_saved": 0.0, "real_missed": 0.0,
                    "n_real_losers": 0, "n_real_winners": 0,
                }
            scoring[key]["blocked"] += 1

            # Cross-experiment lookup by signal_id, excluding the blocking arm.
            sid = row.get("signal_id")
            if pd.isna(sid) or str(sid).strip() == "":
                continue
            sid = str(sid)
            by_tag = traded_lookup.get(sid) or {}
            other_pnls = [p for t, p in by_tag.items() if t != tag]
            if not other_pnls:
                continue
            seen = seen_attr_signals.setdefault(reason, set())
            if sid in seen:
                continue
            seen.add(sid)
            other_pnl = sum(other_pnls) / len(other_pnls)
            if other_pnl < 0:
                # Blocked a losing trade — hard filter saved money
                scoring[key]["real_saved"] += abs(other_pnl)
                scoring[key]["n_real_losers"] += 1
            elif other_pnl > 0:
                # Blocked a winning trade — hard filter missed profit
                scoring[key]["real_missed"] += other_pnl
                scoring[key]["n_real_winners"] += 1

    # ------------------------------------------------------------------
    # Step 3: Finalize scoring entries.
    # ------------------------------------------------------------------
    for key, v in scoring.items():
        v["accuracy"] = None
        v["score"] = 0
        saved = v["real_saved"]
        missed = v["real_missed"]
        net = saved - missed
        n_l = v["n_real_losers"]
        n_w = v["n_real_winners"]
        if n_l or n_w:
            impact_str = (
                f"Real: blocked {v['blocked']} trade(s); cross-experiment "
                f"outcome: saved Rs.{saved:,.0f} on {n_l} loser(s), "
                f"missed Rs.{missed:,.0f} on {n_w} winner(s), net Rs.{net:+,.0f}"
            )
        else:
            impact_str = (
                f"Real: blocked {v['blocked']} trade(s); no cross-experiment "
                f"trade taken — counterfactual P&L unknown"
            )
        v["impact"] = impact_str
        v["impact_value"] = net
        v["comments"] = _HARD_FILTER_COMMENTS.get(v["signal"], "")

    return scoring


def _print_signal_scoring(scoring: dict, line) -> None:
    if not scoring:
        line("  No signal vs outcome data available for scoring today.")
        line("")
        return

    line("  Type   Signal              Calls  Correct Incorrect Neutral Blocked Accuracy Score   Impact")
    line("  -----  --------------------  -----  ------- --------- ------- ------- -------- -----  ------")
    line("  Comments:")
    # Sort: soft first by score desc, then hard by blocked count desc
    soft_items = [(k, v) for k, v in scoring.items() if v["type"] == "soft"]
    hard_items = [(k, v) for k, v in scoring.items() if v["type"] == "hard"]
    soft_items.sort(key=lambda x: -x[1]["score"])
    hard_items.sort(key=lambda x: -x[1]["blocked"])
    ordered = soft_items + hard_items

    for key, v in ordered:
        acc = f"{v['accuracy']:.0f}%" if v["accuracy"] is not None else "n/a"
        blocked = v.get("blocked", 0)
        sig = v["signal"]
        impact = v.get("impact", "")
        line(f"  {v['type']:<5} {sig:<20} {v['calls']:>5}  {v['correct']:>7}  {v['incorrect']:>9}  {v['neutral']:>7}  {blocked:>7}  {acc:>8}  {v['score']:>6}  {impact}")
        line(f"          {v.get('comments', '')}")
    line("")
    line("  Scoring rules (SHORT trades invert the LONG-side soft read):")
    line("  * Soft signals: bearish-for-trade read on DOWN/FLAT result = correct; bullish-for-trade read on UP = correct;")
    line("    neutral reads are not counted. Score = correct - incorrect.")
    line("    Virtual impact = P&L that would have been saved/missed if the signal had blocked entry.")
    line("  * Hard filters: entry gates (AND-gated). 'Blocked' = trades skipped/aborted by this filter.")
    line("    Real impact = cross-experiment P&L avoided/missed when the same signal was taken")
    line("    in another experiment (e.g. expC took a BANKNIFTY trade expD blocked on body_filter).")
    line("  Single-day sample, not statistically validated.")
    line("")


QUALITY_EVAL_WINDOW_DAYS = 30
QUALITY_EVAL_MIN_LIVE_DAYS = 20
QUALITY_BUCKETS = ("POSITIVE", "NEGATIVE", "NEUTRAL")


def _quality_bucket_stats(merged: pd.DataFrame, label_col: str) -> dict:
    """Outcome R summary for POSITIVE/NEGATIVE/NEUTRAL label buckets.

    `merged` must contain `label_col` plus `_net_r`/`_net_pnl` columns left
    joined from the trade ledger (NaN for signals that were not traded).
    """
    out = {}
    has_r = "_net_r" in merged.columns
    has_pnl = "_net_pnl" in merged.columns
    for bucket in QUALITY_BUCKETS:
        sub = merged[merged[label_col] == bucket]
        n = int(len(sub))
        if has_r:
            r_vals = pd.to_numeric(sub["_net_r"], errors="coerce")
            traded = sub[r_vals.notna()]
            r_valid = r_vals.dropna()
            nt = int(len(traded))
            avg_r = float(r_valid.mean()) if nt else None
            total_r = float(r_valid.sum()) if nt else None
            win_rate = (float((r_valid > 0).sum()) / nt * 100.0) if nt else None
            total_pnl = None
            if has_pnl and nt:
                pnl_valid = pd.to_numeric(traded["_net_pnl"], errors="coerce").dropna()
                total_pnl = float(pnl_valid.sum()) if len(pnl_valid) else None
        else:
            nt = 0
            avg_r = total_r = win_rate = total_pnl = None
        out[bucket] = {
            "signals": n,
            "traded": nt,
            "avg_r": avg_r,
            "total_r": total_r,
            "win_rate": win_rate,
            "total_pnl": total_pnl,
        }
    return out


_POOLED_TAG_PRIORITY = ("expE", "expD", "expC")


def _dedupe_pooled_signal_frames(frames: list, label_col: str) -> pd.DataFrame:
    """Collapse per-arm rows to one row per underlying signal_id.

    The same market signal is logged by expC/expD/expE. Pooling raw rows
    multiplies one signal by the number of arms. Keep one label per signal_id
    (richest arm first) and average any available trade outcomes across arms so
    each signal contributes once.
    """
    cols = ["signal_id", label_col, "_net_r", "_net_pnl"]
    if not frames:
        return pd.DataFrame(columns=cols)
    framed = pd.concat(frames, ignore_index=True)
    if framed.empty or "signal_id" not in framed.columns:
        return framed.reindex(columns=cols)
    prio = {tag: idx for idx, tag in enumerate(_POOLED_TAG_PRIORITY)}
    framed = framed.copy()
    if "_tag" in framed.columns:
        framed["_prio"] = framed["_tag"].astype(str).map(
            lambda t: prio.get(t, len(prio)))
    else:
        framed["_prio"] = len(prio)
    framed = framed.sort_values("_prio", kind="stable")
    rows = []
    for sid, grp in framed.groupby("signal_id", sort=False):
        label = None
        for val in grp[label_col].tolist():
            if pd.notna(val) and str(val).strip() != "":
                label = val
                break
        if label is None:
            continue
        r_vals = pd.to_numeric(grp["_net_r"], errors="coerce").dropna()
        p_vals = pd.to_numeric(grp["_net_pnl"], errors="coerce").dropna()
        rows.append({
            "signal_id": sid,
            label_col: label,
            "_net_r": float(r_vals.mean()) if len(r_vals) else float("nan"),
            "_net_pnl": float(p_vals.mean()) if len(p_vals) else float("nan"),
        })
    return pd.DataFrame(rows, columns=cols)


def signal_quality_outcome_eval(target_date: date,
                                window_days: int = QUALITY_EVAL_WINDOW_DAYS) -> dict:
    """Compare trade outcome R by signal_quality and vol_timing buckets.

    Log-only evaluation: joins each signal row to its trade ledger outcome
    over the trailing window ending `target_date`. Also reports how many live
    days with labels have been observed (promotion needs 20-30 live days).
    """
    window_start = target_date - timedelta(days=window_days - 1)
    res = {
        "window_days": window_days,
        "window_start": window_start,
        "min_live_days": QUALITY_EVAL_MIN_LIVE_DAYS,
        "live_days": {},
        "bucket_stats": {"signal_quality": {"per_tag": {}, "pooled": {}},
                         "vol_timing_signal": {"per_tag": {}, "pooled": {}}},
        "per_tag_signal_quality": {},
        "pooled_signal_quality": {},
        "per_tag_vol_timing": {},
        "pooled_vol_timing": {},
    }
    pooled_frames = {"signal_quality": [], "vol_timing_signal": []}
    pooled_dates = {"signal_quality": set(), "vol_timing_signal": set()}
    for tag in EXPERIMENTS:
        sig = _read_csv(BASE / f"live_paper_trade_log_{tag}_signals.csv")
        if sig is None or sig.empty or "signal_id" not in sig.columns:
            continue
        trd = _read_csv(BASE / f"live_paper_trade_log_{tag}.csv")
        sig = sig.copy()
        if "signal_time" not in sig.columns:
            continue
        sig["signal_time"] = pd.to_datetime(sig["signal_time"], errors="coerce")
        hist = sig[sig["signal_time"].notna()
                   & (sig["signal_time"].dt.date <= target_date)]
        if hist.empty:
            continue

        # Live-day counts across all history up to target_date.
        for col in ("signal_quality", "vol_timing_signal"):
            if col not in hist.columns:
                continue
            valid = hist[hist[col].notna()
                         & (hist[col].astype(str).str.strip() != "")]
            dates = set(valid["signal_time"].dt.date)
            res["live_days"][f"{tag}:{col}"] = len(dates)
            pooled_dates[col].update(dates)

        win = hist[hist["signal_time"].dt.date >= window_start].copy()
        if win.empty:
            continue

        # Attach trade outcomes (left join; skipped signals stay NaN).
        if (trd is not None and not trd.empty
                and "signal_id" in trd.columns):
            tcols = [c for c in ("signal_id", "net_r", "net_pnl") if c in trd.columns]
            tsub = trd[tcols].copy()
            rename = {}
            if "net_r" in tsub.columns:
                tsub["net_r"] = pd.to_numeric(tsub["net_r"], errors="coerce")
                rename["net_r"] = "_net_r"
            if "net_pnl" in tsub.columns:
                tsub["net_pnl"] = pd.to_numeric(tsub["net_pnl"], errors="coerce")
                rename["net_pnl"] = "_net_pnl"
            tsub = tsub.rename(columns=rename)
            merged = win.merge(tsub, on="signal_id", how="left")
        else:
            merged = win.copy()
        if "_net_r" not in merged.columns:
            merged["_net_r"] = float("nan")
        if "_net_pnl" not in merged.columns:
            merged["_net_pnl"] = float("nan")

        for col in ("signal_quality", "vol_timing_signal"):
            if col not in merged.columns:
                continue
            valid = merged[merged[col].notna()
                           & (merged[col].astype(str).str.strip() != "")]
            if valid.empty:
                continue
            stats = _quality_bucket_stats(valid, col)
            res["bucket_stats"][col]["per_tag"][tag] = stats
            part = valid[["signal_id", col, "_net_r", "_net_pnl"]].copy()
            part["_tag"] = tag
            pooled_frames[col].append(part)

    for col in ("signal_quality", "vol_timing_signal"):
        res["live_days"][f"POOLED:{col}"] = len(pooled_dates[col])
        if pooled_frames[col]:
            framed = _dedupe_pooled_signal_frames(pooled_frames[col], col)
            res["bucket_stats"][col]["pooled"] = _quality_bucket_stats(
                framed, col)
        else:
            res["bucket_stats"][col]["pooled"] = _quality_bucket_stats(
                pd.DataFrame(columns=[col, "_net_r", "_net_pnl"]), col)
        res["per_tag_signal_quality" if col == "signal_quality"
            else "per_tag_vol_timing"] = res["bucket_stats"][col]["per_tag"]
        res["pooled_signal_quality" if col == "signal_quality"
            else "pooled_vol_timing"] = res["bucket_stats"][col]["pooled"]
    return res


def _fmt_bucket_stats(bucket: str, stats: dict) -> str:
    s = (stats or {}).get(bucket) or {}
    n = s.get("signals", 0)
    nt = s.get("traded", 0)
    if not n:
        return f"{bucket}: n=0"
    if nt:
        return (f"{bucket}: signals={n} traded={nt} "
                f"avgR={s['avg_r']:+.2f} totalR={s['total_r']:+.2f} "
                f"WR={s['win_rate']:.0f}%")
    return f"{bucket}: signals={n} traded=0"


def _emit_quality_tables(line, eval_res: dict) -> None:
    line(f"  Outcome R by bucket (trailing {eval_res['window_days']} days ending target date):")
    live = eval_res["live_days"]
    s_live = live.get("POOLED:signal_quality", 0)
    s_tags = ", ".join(
        f"{t}={live.get(f'{t}:signal_quality', 0)}" for t in EXPERIMENTS)
    line(f"    signal_quality live days: POOLED={s_live} "
         f"(minimum {eval_res['min_live_days']} for promotion review; {s_tags})")
    for scope, stats in (("POOLED", eval_res["pooled_signal_quality"]),):
        line(f"    signal_quality {scope}: " + " | ".join(
            _fmt_bucket_stats(b, stats) for b in QUALITY_BUCKETS))
    for tag in EXPERIMENTS:
        stats = eval_res["per_tag_signal_quality"].get(tag)
        if stats is not None:
            line(f"    signal_quality {tag}: " + " | ".join(
                _fmt_bucket_stats(b, stats) for b in QUALITY_BUCKETS))

    v_live = live.get("POOLED:vol_timing_signal", 0)
    v_tags = ", ".join(
        f"{t}={live.get(f'{t}:vol_timing_signal', 0)}" for t in EXPERIMENTS)
    line(f"    vol_timing_signal live days (P2 log-only): POOLED={v_live} "
         f"(minimum {eval_res['min_live_days']} for promotion review; {v_tags})")
    line("    vol_timing_signal POOLED: " + " | ".join(
        _fmt_bucket_stats(b, eval_res["pooled_vol_timing"])
        for b in QUALITY_BUCKETS))
    for tag in EXPERIMENTS:
        stats = eval_res["per_tag_vol_timing"].get(tag)
        if stats is not None:
            line(f"    vol_timing_signal {tag}: " + " | ".join(
                _fmt_bucket_stats(b, stats) for b in QUALITY_BUCKETS))


def _signal_quality_summary(target_date: date, line) -> None:
    """Summarize signal_quality labels across all experiments for the date."""
    line("-" * 72)
    line("3C. SIGNAL QUALITY (probability-of-profit label per signal)")
    line("  POSITIVE = soft signals suggest high POP | NEGATIVE = low POP | NEUTRAL = mixed/missing")
    line("")
    any_data = False
    for tag in EXPERIMENTS:
        sig_path = BASE / f"live_paper_trade_log_{tag}_signals.csv"
        sig = _read_csv(sig_path)
        if sig is None or sig.empty or "signal_quality" not in sig.columns:
            continue
        sig = sig.copy()
        if "signal_time" in sig.columns:
            sig["signal_time"] = pd.to_datetime(sig["signal_time"], errors="coerce")
            sig = sig[sig["signal_time"].dt.date == target_date]
        if sig.empty:
            continue
        any_data = True
        total = len(sig)
        pos = int((sig["signal_quality"] == "POSITIVE").sum())
        neg = int((sig["signal_quality"] == "NEGATIVE").sum())
        neu = int((sig["signal_quality"] == "NEUTRAL").sum())
        avg_score = sig["signal_quality_score"].mean() if "signal_quality_score" in sig.columns else float("nan")
        line(f"  {tag}: {total} signals  |  POSITIVE {pos} ({pos/total*100:.0f}%)  "
             f"NEGATIVE {neg} ({neg/total*100:.0f}%)  NEUTRAL {neu} ({neu/total*100:.0f}%)  "
             f"avg score {avg_score:+.2f}")
    if not any_data:
        line("  No signal quality data available today.")
    line("")
    try:
        eval_res = signal_quality_outcome_eval(target_date)
        _emit_quality_tables(line, eval_res)
    except Exception as exc:
        line(f"  Quality outcome evaluation unavailable: {exc}")
    line("")


RETRO_GAP_MIN_PCT = 0.10


def _load_day_ohlc(target_date: date) -> dict:
    """Load target-date 15m OHLC bars per index from the first experiment log
    that has that day, plus the prior available close from the same file.

    Only OHLC bars are used; experiment signals and trades are ignored so the
    retrospective is independent of what our strategies captured.
    """
    out = {}
    for tag in EXPERIMENTS:
        path = BASE / f"live_paper_trade_log_{tag}_ohlc.csv"
        df = _read_csv(path)
        if df is None or df.empty:
            continue
        needed = {"index", "bar_start", "open", "high", "low", "close"}
        if not needed.issubset(df.columns):
            continue
        df = df.copy()
        df["bar_start"] = pd.to_datetime(df["bar_start"], errors="coerce")
        for col in ("open", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["bar_start", "open", "high", "low", "close"])
        df = df.sort_values(["index", "bar_start"]).drop_duplicates(
            ["index", "bar_start"], keep="last")
        for idx in df["index"].dropna().unique():
            idx = str(idx)
            if idx in out:
                continue
            g = df[df["index"].astype(str) == idx]
            day = g[g["bar_start"].dt.date == target_date]
            if day.empty:
                continue
            prior = g[g["bar_start"].dt.date < target_date]
            prev_close = float(prior["close"].iloc[-1]) if not prior.empty else None
            out[idx] = {
                "source": tag,
                "bars": day.sort_values("bar_start").reset_index(drop=True),
                "prev_close": prev_close,
            }
    return out


def _retro_session_stats(bars: pd.DataFrame, prev_close: Optional[float]) -> dict:
    """Summarize the day's tape from 15m OHLC bars only."""
    first = bars.iloc[0]
    last = bars.iloc[-1]
    op = float(first["open"])
    cl = float(last["close"])
    hi = float(bars["high"].max())
    lo = float(bars["low"].min())
    hi_idx = int(bars["high"].idxmax())
    lo_idx = int(bars["low"].idxmin())
    rng = hi - lo
    gap_pct = ((op / prev_close - 1.0) * 100.0
               if prev_close not in (None, 0) and pd.notna(prev_close) else None)
    day_chg_pct = ((cl / prev_close - 1.0) * 100.0
                   if prev_close not in (None, 0) and pd.notna(prev_close) else None)
    open_close_pct = ((cl / op - 1.0) * 100.0) if op else None
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    if "volume" in bars.columns and float(bars["volume"].fillna(0).sum()) > 0:
        vol = bars["volume"].fillna(0)
        vwap = float((typical * vol).sum() / vol.sum())
        vwap_kind = "volume-weighted VWAP"
    else:
        vwap = float(typical.mean())
        vwap_kind = "equal-weight VWAP proxy (no volume)"
    close_loc = ((cl - lo) / rng * 100.0) if rng > 0 else 50.0
    return {
        "open": op,
        "high": hi,
        "high_time": bars.loc[hi_idx, "bar_start"],
        "low": lo,
        "low_time": bars.loc[lo_idx, "bar_start"],
        "close": cl,
        "prev_close": prev_close,
        "gap_pct": gap_pct,
        "day_chg_pct": day_chg_pct,
        "open_close_pct": open_close_pct,
        "range_pts": rng,
        "range_pct": (rng / op * 100.0) if op else None,
        "close_location_pct": close_loc,
        "vwap": vwap,
        "vwap_kind": vwap_kind,
        "bars": len(bars),
        "first_bar": first["bar_start"],
        "last_bar": last["bar_start"],
    }


def _eval_retro_trade(bars: pd.DataFrame, index: str, template: str,
                      side: str, signal_idx: int, stop: float,
                      note: str = "") -> Optional[dict]:
    """Evaluate a mechanical hindsight trade: signal on closed bar, entry at
    next bar open, stop intraday, otherwise exit at session close."""
    entry_idx = signal_idx + 1
    if entry_idx >= len(bars):
        return None
    entry = float(bars.iloc[entry_idx]["open"])
    if not pd.notna(entry) or not pd.notna(stop):
        return None
    direction = 1 if side == "LONG" else -1
    risk = (entry - stop) if direction > 0 else (stop - entry)
    if risk <= 0:
        return None

    mfe = 0.0
    mae = 0.0
    exit_price = None
    exit_time = None
    exit_reason = None
    for j in range(entry_idx, len(bars)):
        row = bars.iloc[j]
        hi = float(row["high"])
        lo = float(row["low"])
        if direction > 0:
            mfe = max(mfe, hi - entry)
            mae = max(mae, entry - lo)
            if lo <= stop:
                exit_price = stop
                exit_time = row["bar_start"]
                exit_reason = "STOP"
                break
        else:
            mfe = max(mfe, entry - lo)
            mae = max(mae, hi - entry)
            if hi >= stop:
                exit_price = stop
                exit_time = row["bar_start"]
                exit_reason = "STOP"
                break
    if exit_price is None:
        last = bars.iloc[-1]
        exit_price = float(last["close"])
        exit_time = last["bar_start"]
        exit_reason = "EOD"

    move = (exit_price - entry) * direction
    return {
        "index": index,
        "template": template,
        "side": side,
        "signal_time": bars.loc[signal_idx, "bar_start"],
        "entry_time": bars.loc[entry_idx, "bar_start"],
        "entry": entry,
        "stop": float(stop),
        "exit": float(exit_price),
        "exit_time": exit_time,
        "exit_reason": exit_reason,
        "risk_pts": float(risk),
        "move_pts": float(move),
        "move_pct": float(move / entry * 100.0),
        "r_multiple": float(move / risk),
        "mfe_pts": float(mfe),
        "mae_pts": float(mae),
        "note": note,
    }


def _scan_gap_fade(bars: pd.DataFrame, prev_close: Optional[float],
                   index: str) -> list:
    """Failed gap-up short / failed gap-down long on first 15m close back
    through the day's open; stop beyond the morning extreme so far."""
    if prev_close in (None, 0) or pd.isna(prev_close) or len(bars) < 2:
        return []
    op = float(bars.iloc[0]["open"])
    gap_pct = (op / prev_close - 1.0) * 100.0
    out = []
    if gap_pct >= RETRO_GAP_MIN_PCT:
        sig = None
        for i in range(len(bars)):
            if float(bars.iloc[i]["close"]) < op:
                sig = i
                break
        if sig is not None and sig + 1 < len(bars):
            stop = float(bars["high"].iloc[:sig + 1].max())
            c = _eval_retro_trade(
                bars, index, "gap_fade", "SHORT", sig, stop,
                f"gap up {gap_pct:+.2f}% then close below day open {op:.2f}")
            if c:
                out.append(c)
    elif gap_pct <= -RETRO_GAP_MIN_PCT:
        sig = None
        for i in range(len(bars)):
            if float(bars.iloc[i]["close"]) > op:
                sig = i
                break
        if sig is not None and sig + 1 < len(bars):
            stop = float(bars["low"].iloc[:sig + 1].min())
            c = _eval_retro_trade(
                bars, index, "gap_fade", "LONG", sig, stop,
                f"gap down {gap_pct:+.2f}% then close above day open {op:.2f}")
            if c:
                out.append(c)
    return out


def _scan_mc_breakdown(bars: pd.DataFrame, index: str) -> list:
    """First 15m close beyond the 09:30 bar's high/low (mother-candle style),
    with no EMA/trend gate; stop beyond the session extreme so far."""
    mc_idx = None
    for i in range(len(bars)):
        ts = pd.Timestamp(bars.iloc[i]["bar_start"])
        if ts.strftime("%H:%M") == "09:30":
            mc_idx = i
            break
    if mc_idx is None or mc_idx + 1 >= len(bars):
        return []
    mc_high = float(bars.iloc[mc_idx]["high"])
    mc_low = float(bars.iloc[mc_idx]["low"])
    out = []
    for side, level in (("SHORT", mc_low), ("LONG", mc_high)):
        sig = None
        for i in range(mc_idx + 1, len(bars) - 1):
            close = float(bars.iloc[i]["close"])
            if (side == "SHORT" and close < level) or (
                    side == "LONG" and close > level):
                sig = i
                break
        if sig is None:
            continue
        if side == "SHORT":
            stop = float(bars["high"].iloc[:sig + 1].max())
        else:
            stop = float(bars["low"].iloc[:sig + 1].min())
        c = _eval_retro_trade(
            bars, index, "mc_breakdown", side, sig, stop,
            f"first close {'below' if side == 'SHORT' else 'above'} "
            f"09:30 bar {'low' if side == 'SHORT' else 'high'} {level:.2f}")
        if c:
            out.append(c)
    return out


def _scan_opening_range(bars: pd.DataFrame, index: str) -> list:
    """First 15m close outside the first 30m opening range (09:15-09:45),
    evaluated separately for long breakout and short breakdown."""
    if len(bars) < 4:
        return []
    or_high = float(bars["high"].iloc[:2].max())
    or_low = float(bars["low"].iloc[:2].min())
    out = []
    for side in ("LONG", "SHORT"):
        sig = None
        for i in range(2, len(bars) - 1):
            close = float(bars.iloc[i]["close"])
            if (side == "LONG" and close > or_high) or (
                    side == "SHORT" and close < or_low):
                sig = i
                break
        if sig is None:
            continue
        stop = or_low if side == "LONG" else or_high
        c = _eval_retro_trade(
            bars, index, "opening_range", side, sig, stop,
            f"30m range {or_low:.2f}-{or_high:.2f} breakout")
        if c:
            out.append(c)
    return out


def _scan_gap_continuation(bars: pd.DataFrame, prev_close: Optional[float],
                           index: str) -> list:
    """Gap-and-go continuation: gap holds above/below day open in the first
    30m, then first close beyond the opening range; stop at opposite OR side."""
    if (prev_close in (None, 0) or pd.isna(prev_close) or len(bars) < 4):
        return []
    op = float(bars.iloc[0]["open"])
    gap_pct = (op / prev_close - 1.0) * 100.0
    or_high = float(bars["high"].iloc[:2].max())
    or_low = float(bars["low"].iloc[:2].min())
    out = []
    if gap_pct >= RETRO_GAP_MIN_PCT and float(bars["low"].iloc[:2].min()) >= op:
        side, level, stop = "LONG", or_high, or_low
    elif gap_pct <= -RETRO_GAP_MIN_PCT and float(bars["high"].iloc[:2].max()) <= op:
        side, level, stop = "SHORT", or_low, or_high
    else:
        return []
    sig = None
    for i in range(2, len(bars) - 1):
        close = float(bars.iloc[i]["close"])
        if (side == "LONG" and close > level) or (
                side == "SHORT" and close < level):
            sig = i
            break
    if sig is not None:
        c = _eval_retro_trade(
            bars, index, "gap_continuation", side, sig, stop,
            f"gap {gap_pct:+.2f}% held opening 30m, then broke "
            f"{'above' if side == 'LONG' else 'below'} OR")
        if c:
            out.append(c)
    return out


def _pick_top_retro_opportunities(candidates: list, k: int = 2) -> list:
    """Pick up to k hindsight opportunities, preferring distinct indices and
    positive EOD moves. Falls back to other templates if fewer indices exist."""
    if not candidates:
        return []
    positive = [c for c in candidates if c["move_pts"] > 0]
    pool = positive if positive else list(candidates)
    ordered = sorted(pool, key=lambda c: (c["move_pct"], c["r_multiple"]),
                     reverse=True)
    if positive:
        best_by_index = {}
        for c in ordered:
            if c["index"] not in best_by_index:
                best_by_index[c["index"]] = c
        top = sorted(best_by_index.values(),
                     key=lambda c: (c["move_pct"], c["r_multiple"]),
                     reverse=True)[:k]
    else:
        top = ordered[:k]
    if len(top) < k:
        chosen = {(c["index"], c["template"], c["side"]) for c in top}
        for c in ordered:
            if len(top) >= k:
                break
            key = (c["index"], c["template"], c["side"])
            if key not in chosen:
                top.append(c)
                chosen.add(key)
    return top


def _retro_strategy_suggestion(c: dict) -> str:
    t = c["template"]
    side = c["side"]
    if t == "gap_fade" and side == "SHORT":
        return (
            "Failed gap-up fade short (paper-only candidate): when the index gaps "
            f">= {RETRO_GAP_MIN_PCT:.2f}% and a 15m bar closes back below the day "
            "open, short next bar open with stop above the morning high so far; "
            "hold to close or trail after 1R. Do not gate by lagging EMA50.")
    if t == "gap_fade" and side == "LONG":
        return (
            "Failed gap-down fade long (paper-only candidate): when the index gaps "
            f"down >= {RETRO_GAP_MIN_PCT:.2f}% and a 15m bar closes back above "
            "the day open, go long next bar open with stop below the morning low "
            "so far; hold to close or trail after 1R. Do not gate by lagging EMA50.")
    if t == "mc_breakdown":
        verb = "short" if side == "SHORT" else "long"
        lvl = "below the 09:30 mother-bar low" if side == "SHORT" else "above the 09:30 mother-bar high"
        return (
            f"Morning mother-bar breakdown {verb} (paper-only candidate): first "
            f"15m close {lvl} ({c['entry_time'].strftime('%H:%M')} entry), no EMA50 "
            "gate, stop beyond the session extreme so far, hold to close. Use a "
            "gap/failed-gap regime check instead of a lagging EMA.")
    if t == "opening_range":
        verb = "breakout long" if side == "LONG" else "breakdown short"
        return (
            f"30-minute opening-range {verb} (paper-only candidate): first 15m "
            "close outside the 09:15-09:45 range, entry next bar open, stop at "
            "the opposite range boundary, hold to close.")
    if t == "gap_continuation":
        verb = "long" if side == "LONG" else "short"
        return (
            f"Gap-and-go {verb} (paper-only candidate): gap >= "
            f"{RETRO_GAP_MIN_PCT:.2f}% holds above/below day open through the "
            "first 30m, then first close beyond the opening range; stop at the "
            "opposite range boundary, hold to close.")
    return "Mechanical paper-only candidate; backtest before any use."


def market_retrospective(target_date: date) -> dict:
    """Build an independent hindsight market retrospective from 15m OHLC bars.

    Deliberately ignores experiment signals/trades. Opportunity scan is
    mechanical and underlying-spot only; no option premiums, slippage or costs.
    """
    idx_data = _load_day_ohlc(target_date)
    result = {
        "available": bool(idx_data),
        "indices": {},
        "candidates": [],
        "top": [],
        "sources": sorted({v["source"] for v in idx_data.values()}),
    }
    for idx in sorted(idx_data):
        bars = idx_data[idx]["bars"]
        prev_close = idx_data[idx]["prev_close"]
        stats = _retro_session_stats(bars, prev_close)
        result["indices"][idx] = stats
        cands = []
        cands.extend(_scan_gap_fade(bars, prev_close, idx))
        cands.extend(_scan_mc_breakdown(bars, idx))
        cands.extend(_scan_opening_range(bars, idx))
        cands.extend(_scan_gap_continuation(bars, prev_close, idx))
        for c in cands:
            c["index_stats"] = stats
        result["candidates"].extend(cands)
    result["top"] = _pick_top_retro_opportunities(result["candidates"], 2)
    return result


def _print_market_retrospective(target_date: date, line) -> None:
    line("-" * 72)
    line("3D. MARKET RETROSPECTIVE (hindsight, independent of captured signals)")
    line("-" * 72)
    line("  Reads only 15m OHLC index bars; ignores experiment signals/trades.")
    line("  Caveat: one-day hindsight on underlying spot points/% only; option")
    line("  premiums/greeks, bid-ask/slippage and costs are not modeled. Not a")
    line("  tested strategy and not a basis to change live gates.")
    retro = market_retrospective(target_date)
    if not retro["available"]:
        line("  No 15m OHLC bars recorded for this date; retrospective unavailable.")
        line("")
        return
    line(f"  OHLC source: {', '.join(retro['sources'])}")
    line("")
    line("  Session tape:")
    for idx in sorted(retro["indices"]):
        s = retro["indices"][idx]
        gap_txt = f"{s['gap_pct']:+.2f}%" if s["gap_pct"] is not None else "n/a"
        day_txt = f"{s['day_chg_pct']:+.2f}%" if s["day_chg_pct"] is not None else "n/a"
        oc_txt = f"{s['open_close_pct']:+.2f}%" if s["open_close_pct"] is not None else "n/a"
        rng_txt = (f"{s['range_pts']:.2f} ({s['range_pct']:.2f}%)"
                   if s["range_pct"] is not None else f"{s['range_pts']:.2f}")
        line(f"    {idx}: prev close {s['prev_close'] if s['prev_close'] is not None else 'n/a'}"
             f" | gap {gap_txt} | open {s['open']:.2f} | "
             f"high {s['high']:.2f} @{s['high_time'].strftime('%H:%M')} | "
             f"low {s['low']:.2f} @{s['low_time'].strftime('%H:%M')} | "
             f"close {s['close']:.2f}")
        line(f"      day {day_txt} | open->close {oc_txt} | range {rng_txt} | "
             f"close location {s['close_location_pct']:.0f}% of range | "
             f"{s['vwap_kind']} {s['vwap']:.2f}")
    line("")
    if not retro["candidates"]:
        line("  Mechanical opportunity scan: no valid candidate setups detected.")
    else:
        line("  Mechanical opportunity scan (signal on bar close, entry next bar")
        line("  open, stop per setup, otherwise EOD close):")
        for idx in sorted(retro["indices"]):
            idx_c = [c for c in retro["candidates"] if c["index"] == idx]
            if not idx_c:
                line(f"    {idx}: no candidate triggered")
                continue
            for c in sorted(idx_c, key=lambda x: (x["move_pct"], x["r_multiple"]),
                            reverse=True):
                line(f"    {idx} {c['template']} {c['side']}: "
                     f"signal {c['signal_time'].strftime('%H:%M')} -> "
                     f"entry {c['entry_time'].strftime('%H:%M')} @{c['entry']:.2f} "
                     f"stop {c['stop']:.2f} -> {c['exit_reason']} @{c['exit']:.2f} "
                     f"({c['move_pts']:+.2f} pts / {c['move_pct']:+.2f}% / "
                     f"{c['r_multiple']:+.2f}R; MFE {c['mfe_pts']:.2f}, "
                     f"MAE {c['mae_pts']:.2f})")
    line("")
    if retro["top"]:
        line("  Top 2 hindsight money-making opportunities & suggested capture:")
        for i, c in enumerate(retro["top"], 1):
            line(f"    {i}. {c['index']} {c['template']} {c['side']} "
                 f"({c['entry_time'].strftime('%H:%M')} @{c['entry']:.2f} -> "
                 f"{c['exit_reason']} @{c['exit']:.2f}, "
                 f"{c['move_pct']:+.2f}%, {c['r_multiple']:+.2f}R; "
                 f"MFE {c['mfe_pts']:.2f}, MAE {c['mae_pts']:.2f})")
            line(f"       Why: {c['note']}.")
            line(f"       Suggested strategy (paper-only): "
                 f"{_retro_strategy_suggestion(c)}")
        line("  Promotion rule: these are hindsight candidate templates, not live")
        line("  rules. Backtest across 1-2 years with costs/option premiums and")
        line("  forward paper-test in a separate arm before touching production.")
    else:
        line("  Top 2 hindsight opportunities: none actionable in OHLC scan today.")
    line("")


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
                            "_insurance_cost_pct", "_dispersion_pct",
                            "_shadow_hedge_status", "_shadow_hedge_instrument",
                            "_shadow_hedge_option_type", "_shadow_hedge_strike",
                            "_shadow_hedge_notional_rupees",
                            "_shadow_hedge_cost_rupees", "_shadow_hedge_cost_pct",
                            "_shadow_hedge_benefit_rupees",
                            "_shadow_hedge_pnl_rupees",
                            "_shadow_hedge_pnl_pct_notional",
                            "_shadow_hedge_entry_verdict",
                            "_shadow_hedge_close_reason",
                            "_vol_timing_signal", "_vol_timing_score",
                            "_vol_timing_reasons"))]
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

    # Paper-only shadow hedge: cost, protection benefit and counterfactual P&L.
    shadow_summary = expE_shadow_hedge_summary(target_date)
    if shadow_summary and shadow_summary.get("has_shadow_data"):
        line("  Paper-only shadow hedge cost/benefit & total P&L impact "
             "(log-only, counterfactual):")
        line("    Proxy assumptions: 1.0x index-equivalent notional split equally "
             "across configured indices;")
        line("    5% OTM index option, ~7-day horizon, Black-Scholes with India "
             "VIX/spot; no bid-ask/slippage;")
        line("    real historical option premiums/greeks unavailable. expE's "
             "ledger/orders are NOT changed.")
        tgt = shadow_summary.get("target") or {}
        if tgt:
            line(f"    Target day {target_date.isoformat()}:")
            line(f"      shadow positions: active={int(tgt.get('active_count') or 0)}"
                 f", closed_today={int(tgt.get('closed_count') or 0)}")
            line(f"      premium cost: Rs.{tgt.get('cost') if tgt.get('cost') is not None else 'n/a'}"
                 f" ({tgt.get('cost_pct_capital') if tgt.get('cost_pct_capital') is not None else 'n/a'}% capital)"
                 f"  |  intrinsic benefit: Rs.{tgt.get('benefit') if tgt.get('benefit') is not None else 'n/a'}"
                 f" ({tgt.get('benefit_pct_capital') if tgt.get('benefit_pct_capital') is not None else 'n/a'}% capital)")
            ratio = (f"{tgt.get('benefit_cost_ratio'):.2f}x"
                     if tgt.get("benefit_cost_ratio") is not None else "n/a")
            line(f"      net benefit (benefit-cost): Rs.{tgt.get('net_benefit') if tgt.get('net_benefit') is not None else 'n/a'}"
                 f"  |  benefit/cost: {ratio}"
                 f"  |  shadow option MTM P&L: Rs.{tgt.get('net_pnl') if tgt.get('net_pnl') is not None else 'n/a'}"
                 f" ({tgt.get('net_pnl_pct_capital') if tgt.get('net_pnl_pct_capital') is not None else 'n/a'}% capital)")
            line(f"      day P&L: actual Rs.{tgt.get('day_pnl_unhedged') if tgt.get('day_pnl_unhedged') is not None else 'n/a'}"
                 f" -> with shadow hedge Rs.{tgt.get('day_pnl_with_hedge') if tgt.get('day_pnl_with_hedge') is not None else 'n/a'}"
                 f"  |  total P&L: actual Rs.{tgt.get('total_pnl_unhedged') if tgt.get('total_pnl_unhedged') is not None else 'n/a'}"
                 f" -> with shadow hedge Rs.{tgt.get('total_pnl_with_hedge') if tgt.get('total_pnl_with_hedge') is not None else 'n/a'}")
        else:
            line(f"    Target day {target_date.isoformat()}: no expE daily row "
                 f"with shadow hedge fields yet.")
        cum = shadow_summary.get("cumulative") or {}
        if cum.get("live_days"):
            ratio = (f"{cum.get('benefit_cost_ratio'):.2f}x"
                     if cum.get("benefit_cost_ratio") is not None else "n/a")
            line(f"    Live-day cumulative ({cum.get('live_days')} day(s) with "
                 f"shadow fields, {cum.get('activity_days')} day(s) with hedge activity):")
            line(f"      premium cost Rs.{cum.get('cost', 0.0):,.2f}  |  "
                 f"intrinsic benefit Rs.{cum.get('benefit', 0.0):,.2f}  |  "
                 f"benefit/cost {ratio}  |  net shadow MTM P&L "
                 f"Rs.{cum.get('net_pnl', 0.0):+,.2f}")
            line(f"      cumulative actual day P&L sum Rs.{cum.get('day_pnl_unhedged', 0.0):+,.2f}"
                 f" -> with shadow hedge Rs.{cum.get('day_pnl_with_hedge', 0.0):+,.2f}"
                 f" (impact Rs.{cum.get('net_pnl', 0.0):+,.2f})")
        line("")
    else:
        line("  Paper-only shadow hedge: no live shadow fields recorded for "
             "this date/window yet (will populate with the next daily write).")
        line("")

    # ---- Per-trade soft/hard signal scoring ----
    line("-" * 72)
    line("3B. SIGNAL DIRECTIONAL SCORING (per trade, today only)")
    line("-" * 72)
    scoring = {}
    scoring.update(score_soft_signals_daily(target_date))
    scoring.update(score_hard_signals_daily(target_date))
    _print_signal_scoring(scoring, line)
    _signal_quality_summary(target_date, line)
    _print_market_retrospective(target_date, line)

    # ---- 3E. Failed-gap shadow arm ----
    line("-" * 72)
    line("3E. FAILED-GAP SHORT SHADOW ARM (expD, paper-only, log-only)")
    line("-" * 72)
    line("  Rule: gap up >= 0.10% at 09:15 -> 15m close below day open (failure) ->")
    line("  first 15m close below 09:30 mother-bar low -> short at next bar open,")
    line("  stop = morning high so far, hold to EOD close. Separate virtual ledger,")
    line("  never touches expD entries/exits/risk. Soft signals logged only.")
    fg_sig = BASE / "live_paper_trade_log_expD_fg_signals.csv"
    fg_trd = BASE / "live_paper_trade_log_expD_fg.csv"
    fg = fg_shadow_daily(fg_sig, fg_trd, target_date)
    if fg["signals"] == 0 and fg["entries"] == 0:
        line("  No failed-gap shadow signals or trades today.")
    else:
        line(f"  Signals: {fg['signals']}  |  Entries: {fg['entries']}  |  "
             f"Stops: {fg['stops']}  |  Premium stops: {fg['premium_stops']}  |  "
             f"EOD exits: {fg['eod_exits']}")
        if fg["net_r"] is not None:
            line(f"  Spot proxy: Net R {fg['net_r']:+.2f}R  |  "
                 f"Net pts {fg['net_pts']:+.2f}  |  "
                 f"Wins: {fg['wins']}  Losses: {fg['losses']}")
        if fg["option_entries"] > 0:
            opt_r = (f"{fg['option_net_r']:+.2f}R"
                     if fg["option_net_r"] is not None else "n/a")
            line(f"  Option sim: entries={fg['option_entries']}  |  "
                 f"Net Rs.{fg['option_net_pnl']:+,.2f}  |  "
                 f"Gross Rs.{fg['option_gross_pnl']:+,.2f}  |  "
                 f"Fees Rs.{fg['option_fees']:,.2f}  |  "
                 f"Slip Rs.{fg['option_slippage_cost']:,.2f}  |  "
                 f"Wins: {fg['option_wins']}  Losses: {fg['option_losses']}  |  "
                 f"Net R {opt_r}")
        else:
            line("  Option sim: no option-resolved entries today (see "
                 "option_status in the ledger).")
        for idx in sorted(fg["by_index"]):
            bi = fg["by_index"][idx]
            base_txt = (f"  {idx}: signals={bi['signals']} entries={bi['entries']} "
                        f"stops={bi['stops']} prem_stops={bi['premium_stops']} "
                        f"eod={bi['eod_exits']}")
            if bi["net_r"] is not None:
                base_txt += f" net_r={bi['net_r']:+.2f}R"
            else:
                base_txt += " net_r=n/a"
            if bi["option_entries"] > 0:
                base_txt += f" opt_net=Rs.{bi['option_net_pnl']:+,.2f}"
            line(base_txt)
    line("")
    line("  Option simulation: ATM CE (long) / PE (short), same DTE floor as")
    line("  expD; entry = REST LTP + slippage_points, exit = REST LTP -")
    line("  slippage_points; Zerodha fees included; premium stop = entry x")
    line("  (1 - sl_pct) checked on 15m closes. Quotes are signal-time/bar-close")
    line("  samples, not intra-bar option ticks, so fills are approximate.")
    line("  Historical option data is unavailable, so offline backtests remain")
    line("  spot-only. Not a basis to change live gates until 20-30 live days")
    line("  with positive net expectancy after realistic costs.")
    line("")

    # ---- 3F. Failed-gap-down fade long shadow arm ----
    line("-" * 72)
    line("3F. FAILED-GAP-DOWN FADE LONG SHADOW ARM (expD, paper-only, log-only)")
    line("-" * 72)
    line("  Rule: gap down >= 0.10% at 09:15 -> 15m close above day open (failure) ->")
    line("  first 15m close above 09:30 mother-bar high -> long at next bar open,")
    line("  stop = morning low so far, hold to EOD close. Separate virtual ledger,")
    line("  never touches expD entries/exits/risk. Soft signals logged only.")
    fgd_sig = BASE / "live_paper_trade_log_expD_fgd_signals.csv"
    fgd_trd = BASE / "live_paper_trade_log_expD_fgd.csv"
    fgd = fg_shadow_daily(fgd_sig, fgd_trd, target_date)
    if fgd["signals"] == 0 and fgd["entries"] == 0:
        line("  No failed-gap-down long shadow signals or trades today.")
    else:
        line(f"  Signals: {fgd['signals']}  |  Entries: {fgd['entries']}  |  "
             f"Stops: {fgd['stops']}  |  Premium stops: {fgd['premium_stops']}  |  "
             f"EOD exits: {fgd['eod_exits']}")
        if fgd["net_r"] is not None:
            line(f"  Spot proxy: Net R {fgd['net_r']:+.2f}R  |  "
                 f"Net pts {fgd['net_pts']:+.2f}  |  "
                 f"Wins: {fgd['wins']}  Losses: {fgd['losses']}")
        if fgd["option_entries"] > 0:
            opt_r = (f"{fgd['option_net_r']:+.2f}R"
                     if fgd["option_net_r"] is not None else "n/a")
            line(f"  Option sim: entries={fgd['option_entries']}  |  "
                 f"Net Rs.{fgd['option_net_pnl']:+,.2f}  |  "
                 f"Gross Rs.{fgd['option_gross_pnl']:+,.2f}  |  "
                 f"Fees Rs.{fgd['option_fees']:,.2f}  |  "
                 f"Slip Rs.{fgd['option_slippage_cost']:,.2f}  |  "
                 f"Wins: {fgd['option_wins']}  Losses: {fgd['option_losses']}  |  "
                 f"Net R {opt_r}")
        else:
            line("  Option sim: no option-resolved entries today (see "
                 "option_status in the ledger).")
        for idx in sorted(fgd["by_index"]):
            bi = fgd["by_index"][idx]
            base_txt = (f"  {idx}: signals={bi['signals']} entries={bi['entries']} "
                        f"stops={bi['stops']} prem_stops={bi['premium_stops']} "
                        f"eod={bi['eod_exits']}")
            if bi["net_r"] is not None:
                base_txt += f" net_r={bi['net_r']:+.2f}R"
            else:
                base_txt += " net_r=n/a"
            if bi["option_entries"] > 0:
                base_txt += f" opt_net=Rs.{bi['option_net_pnl']:+,.2f}"
            line(base_txt)
    line("")
    line("  Option simulation: ATM CE (long) / PE (short), same DTE floor as")
    line("  expD; entry = REST LTP + slippage_points, exit = REST LTP -")
    line("  slippage_points; Zerodha fees included; premium stop = entry x")
    line("  (1 - sl_pct) checked on 15m closes. Quotes are signal-time/bar-close")
    line("  samples, not intra-bar option ticks, so fills are approximate.")
    line("  Historical option data is unavailable, so offline backtests remain")
    line("  spot-only. Not a basis to change live gates until 20-30 live days")
    line("  with positive net expectancy after realistic costs.")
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

    # Shadow hedge cost/benefit/P&L insight.
    if shadow_summary and shadow_summary.get("has_shadow_data"):
        tgt = shadow_summary.get("target") or {}
        tgt_cost = tgt.get("cost") or 0.0
        tgt_net = tgt.get("net_pnl") or 0.0
        if tgt_cost > 0 or tgt_net != 0:
            direction = "improved" if tgt_net > 0 else (
                "reduced" if tgt_net < 0 else "left unchanged")
            insights.append(
                f"- Paper shadow hedge today cost Rs.{tgt_cost:,.2f} and returned "
                f"Rs.{tgt.get('benefit') or 0.0:,.2f} intrinsic protection "
                f"(net MTM Rs.{tgt_net:+,.2f}); it {direction} counterfactual "
                f"expE day P&L (ledger unchanged).")
        else:
            insights.append(
                "- No actionable basket-hedge candidate opened today; shadow "
                "hedge cost/benefit/P&L impact is zero.")
        cum = shadow_summary.get("cumulative") or {}
        if cum.get("live_days") and (cum.get("activity_days") or 0) > 0:
            insights.append(
                f"- Over {cum['live_days']} live day(s), shadow hedges cost "
                f"Rs.{cum.get('cost', 0.0):,.2f} with "
                f"Rs.{cum.get('benefit', 0.0):,.2f} intrinsic benefit and "
                f"net MTM P&L Rs.{cum.get('net_pnl', 0.0):+,.2f} "
                f"(counterfactual day P&L {cum.get('day_pnl_unhedged', 0.0):+,.2f} "
                f"-> {cum.get('day_pnl_with_hedge', 0.0):+,.2f}).")
        else:
            insights.append(
                "- No live-day shadow hedge activity yet; keep accumulating "
                "cost/benefit/P&L observations before judging the hedge.")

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
    line("  9. Review the paper shadow hedge ledger daily (cost, intrinsic benefit, benefit/cost,")
    line("     MTM P&L and counterfactual day/total P&L); keep it log-only and never alter expE orders.")
    line(" 10. After 20-30 trading days with hedge events, evaluate whether the shadow hedge improves")
    line("     total and risk-adjusted P&L net of premium cost before promoting any hedge action.")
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
