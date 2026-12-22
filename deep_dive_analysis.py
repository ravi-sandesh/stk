#!/usr/bin/env python3
"""Deep dive analysis of expB and expC trade logs to find P&L improvement opportunities."""

import re
import os
from datetime import datetime
from collections import defaultdict

LOG_DIR = "/home/ubuntu/stock"

TRADE_RE = re.compile(
    r"^TRADE\s+(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2}):\d{2}\s+->\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\[([^\]]+)\]\s+(\w+)",
    re.MULTILINE,
)
ENTRY_TIME_RE = re.compile(r"Signal\s*:\s*(?:LONG|SHORT)\s*on\s*the\s*(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2}):\d{2}\s+candle")
SPOT_RE = re.compile(r"Spot at signal\s*:\s*Rs\.([\d,.]+)")
PREMIUM_RE = re.compile(r"Premium\s*:\s*quote\s*Rs\.([\d,.]+)\s*\+\s*slippage\s*Rs\.([\d,.]+)\s*=\s*fill\s*Rs\.([\d,.]+)")
SIZE_RE = re.compile(r"^\s*Size\s*:\s*(\d+) lot\(s\) x (\d+) = (\d+) qty", re.MULTILINE)
LOW_RE = re.compile(r"^\s*Low water\s*:\s*Rs\.([\d,.]+)\s+\(([-+\d.]+)%\)", re.MULTILINE)
HIGH_RE = re.compile(r"^\s*High water\s*:\s*Rs\.([\d,.]+)\s+\(([-+\d.]+)%\)", re.MULTILINE)
NET_RE = re.compile(r"^\s*Net\s*:\s*Rs\.([\d,.-]+)", re.MULTILINE)
GROSS_RE = re.compile(r"^\s*Gross\s*:\s*Rs\.([\d,.-]+)", re.MULTILINE)
FEES_RE = re.compile(r"^\s*Fees\s*:\s*Rs\.([\d,.-]+)", re.MULTILINE)
EXIT_RE = re.compile(r"WHY IT WAS SOLD\s*\n\s*(.+?)(?=\n\s*\n|\nP&L|\Z)", re.MULTILINE | re.DOTALL)
SCALE_RE = re.compile(r"Scaled in\s*:\s*\+(\d+) lot\(s\)", re.MULTILINE)
STOP_RE = re.compile(r"Stop-loss\s*:\s*Rs\.([\d,.]+)", re.MULTILINE)
TARGET_RE = re.compile(r"Target\s*:\s*Rs\.([\d,.]+)", re.MULTILINE)
MODE_RE = re.compile(r"Mode\s+(\w+)", re.MULTILINE)
INSTRUMENT_FULL_RE = re.compile(r"Option bought\s*:\s*([\w]+)\d+", re.MULTILINE)


def parse_trades(filepath):
    with open(filepath) as f:
        text = f.read()

    trades = []
    for m in TRADE_RE.finditer(text):
        start = m.start()
        # Find the end of this trade block (next TRADE or end of text)
        next_match = TRADE_RE.search(text, start + 1)
        end = next_match.start() if next_match else len(text)
        block = text[start:end]

        date_str = m.group(1)
        entry_h = int(m.group(2))
        entry_min = int(m.group(3))
        exit_type = m.group(4)
        instrument_type = m.group(5)

        entry_time_m = ENTRY_TIME_RE.search(block)
        spot_m = SPOT_RE.search(block)
        premium_m = PREMIUM_RE.search(block)
        size_m = SIZE_RE.search(block)
        low_m = LOW_RE.search(block)
        high_m = HIGH_RE.search(block)
        net_m = NET_RE.search(block)
        gross_m = GROSS_RE.search(block)
        fees_m = FEES_RE.search(block)
        exit_m = EXIT_RE.search(block)
        scale_m = SCALE_RE.search(block)
        stop_m = STOP_RE.search(block)
        target_m = TARGET_RE.search(block)
        mode_m = MODE_RE.search(block)
        instr_full_m = INSTRUMENT_FULL_RE.search(block)

        if not (spot_m and premium_m and size_m and low_m and high_m and net_m):
            continue

        entry_date = datetime.strptime(date_str, "%Y-%m-%d")
        entry_hour = entry_h + entry_min / 60.0
        entry_time_str = f"{entry_h:02d}:{entry_min:02d}"
        weekday = entry_date.strftime("%A")

        # Determine direction from instrument type (CE=LONG, PE=SHORT)
        direction = "LONG" if instr_full_m and "CE" in instr_full_m.group(1) else "SHORT"

        exit_text = exit_m.group(1).strip() if exit_m else ""
        # Clean up exit text - first line only
        exit_first_line = exit_text.split("\n")[0][:50] if exit_text else ""

        trades.append({
            "date": date_str,
            "datetime": entry_date,
            "entry_hour": entry_hour,
            "entry_time": entry_time_str,
            "weekday": weekday,
            "exit_type": exit_type,
            "direction": direction,
            "instrument": instr_full_m.group(1) if instr_full_m else instrument_type,
            "spot": float(spot_m.group(1).replace(",", "")),
            "premium_entry": float(premium_m.group(3).replace(",", "")),
            "lots": int(size_m.group(1)),
            "lot_size": int(size_m.group(2)),
            "qty": int(size_m.group(3)),
            "low_pct": float(low_m.group(2)),
            "high_pct": float(high_m.group(2)),
            "net": float(net_m.group(1).replace(",", "")),
            "gross": float(gross_m.group(1).replace(",", "")) if gross_m else 0,
            "fees": float(fees_m.group(1).replace(",", "")) if fees_m else 0,
            "exit_reason": exit_first_line,
            "exit_reason_full": exit_text,
            "scaled_in": int(scale_m.group(1)) if scale_m else 0,
            "stop": float(stop_m.group(1).replace(",", "")) if stop_m else None,
            "target": float(target_m.group(1).replace(",", "")) if target_m else None,
            "mode": mode_m.group(1) if mode_m else "UNKNOWN",
        })
    return trades


def analyze(exp_name, trades):
    if not trades:
        print(f"\n{exp_name}: No trades parsed")
        return

    print(f"\n{'='*80}")
    print(f"DEEP DIVE: {exp_name} ({len(trades)} trades)")
    print(f"{'='*80}")

    total_pnl = sum(t["net"] for t in trades)
    wins = [t for t in trades if t["net"] > 0]
    losses = [t for t in trades if t["net"] < 0]
    win_rate = len(wins) / len(trades) * 100 if trades else 0

    print(f"\nOVERVIEW:")
    print(f"  Total P&L:        Rs.{total_pnl:,.2f}")
    print(f"  Wins:             {len(wins)} | Losses: {len(losses)} | Win rate: {win_rate:.1f}%")
    print(f"  Gross profit:     Rs.{sum(t['net'] for t in wins):,.2f}")
    print(f"  Gross loss:       Rs.{sum(t['net'] for t in losses):,.2f}")
    print(f"  Total fees:       Rs.{sum(t['fees'] for t in trades):,.2f}")
    print(f"  Avg win:          Rs.{sum(t['net'] for t in wins)/len(wins):,.2f}" if wins else "  Avg win: N/A")
    print(f"  Avg loss:         Rs.{sum(t['net'] for t in losses)/len(losses):,.2f}" if losses else "  Avg loss: N/A")
    print(f"  Profit factor:    {abs(sum(t['net'] for t in wins) / sum(t['net'] for t in losses)):.2f}" if losses and sum(t['net'] for t in wins) != 0 else "  Profit factor: N/A")

    # 1. By exit type
    print(f"\nBY EXIT TYPE:")
    exit_stats = defaultdict(lambda: {"count": 0, "pnl": 0.0, "wins": 0})
    for t in trades:
        exit_stats[t["exit_type"]]["count"] += 1
        exit_stats[t["exit_type"]]["pnl"] += t["net"]
        if t["net"] > 0:
            exit_stats[t["exit_type"]]["wins"] += 1

    for exit_t, stats in sorted(exit_stats.items(), key=lambda x: -x[1]["pnl"]):
        wr = stats["wins"] / stats["count"] * 100 if stats["count"] else 0
        print(f"  {exit_t:<20} n={stats['count']:>2} P&L=Rs.{stats['pnl']:>11,.2f} WR={wr:>5.1f}%")

    # 2. By direction
    print(f"\nBY DIRECTION:")
    dir_stats = defaultdict(lambda: {"count": 0, "pnl": 0.0, "wins": 0})
    for t in trades:
        dir_stats[t["direction"]]["count"] += 1
        dir_stats[t["direction"]]["pnl"] += t["net"]
        if t["net"] > 0:
            dir_stats[t["direction"]]["wins"] += 1

    for d, s in sorted(dir_stats.items(), key=lambda x: -x[1]["pnl"]):
        wr = s["wins"] / s["count"] * 100 if s["count"] else 0
        print(f"  {d:<8} n={s['count']:>2} P&L=Rs.{s['pnl']:>11,.2f} WR={wr:>5.1f}%")

    # 3. By instrument (CE vs PE)
    print(f"\nBY INSTRUMENT (CE=LONG, PE=SHORT):")
    inst_stats = defaultdict(lambda: {"count": 0, "pnl": 0.0, "wins": 0})
    for t in trades:
        inst_stats[t["instrument"]]["count"] += 1
        inst_stats[t["instrument"]]["pnl"] += t["net"]
        if t["net"] > 0:
            inst_stats[t["instrument"]]["wins"] += 1

    for inst, s in sorted(inst_stats.items(), key=lambda x: -x[1]["pnl"]):
        wr = s["wins"] / s["count"] * 100 if s["count"] else 0
        print(f"  {inst:<25} n={s['count']:>2} P&L=Rs.{s['pnl']:>11,.2f} WR={wr:>5.1f}%")

    # 4. By entry hour
    print(f"\nBY ENTRY HOUR:")
    hour_stats = defaultdict(lambda: {"count": 0, "pnl": 0.0, "wins": 0})
    for t in trades:
        h = int(t["entry_hour"])
        hour_stats[h]["count"] += 1
        hour_stats[h]["pnl"] += t["net"]
        if t["net"] > 0:
            hour_stats[h]["wins"] += 1

    for h in sorted(hour_stats.keys()):
        s = hour_stats[h]
        wr = s["wins"] / s["count"] * 100 if s["count"] else 0
        print(f"  {h:02d}:00-{(h+1):02d}:00  n={s['count']:>2} P&L=Rs.{s['pnl']:>11,.2f} WR={wr:>5.1f}%")

    # 5. By day of week
    print(f"\nBY DAY OF WEEK:")
    dow_stats = defaultdict(lambda: {"count": 0, "pnl": 0.0, "wins": 0})
    for t in trades:
        dow_stats[t["weekday"]]["count"] += 1
        dow_stats[t["weekday"]]["pnl"] += t["net"]
        if t["net"] > 0:
            dow_stats[t["weekday"]]["wins"] += 1

    for dow, s in sorted(dow_stats.items(), key=lambda x: -x[1]["pnl"]):
        wr = s["wins"] / s["count"] * 100 if s["count"] else 0
        print(f"  {dow:<10} n={s['count']:>2} P&L=Rs.{s['pnl']:>11,.2f} WR={wr:>5.1f}%")

    # 6. Scaled vs not scaled
    print(f"\nSCALED IN vs NOT SCALED:")
    scaled = [t for t in trades if t["scaled_in"] > 0]
    not_scaled = [t for t in trades if t["scaled_in"] == 0]
    if scaled:
        print(f"  Scaled in:     n={len(scaled):>2}  P&L=Rs.{sum(t['net'] for t in scaled):>11,.2f}  WR={sum(1 for t in scaled if t['net']>0)/len(scaled)*100:>5.1f}%  Avg P&L=Rs.{sum(t['net'] for t in scaled)/len(scaled):>9,.2f}")
    if not_scaled:
        print(f"  Not scaled:    n={len(not_scaled):>2} P&L=Rs.{sum(t['net'] for t in not_scaled):>11,.2f}  WR={sum(1 for t in not_scaled if t['net']>0)/len(not_scaled)*100:>5.1f}%  Avg P&L=Rs.{sum(t['net'] for t in not_scaled)/len(not_scaled):>9,.2f}")

    # 7. MAE/MFE analysis
    print(f"\nMAE/MFE ANALYSIS:")
    maes = [t["low_pct"] for t in trades]
    mfes = [t["high_pct"] for t in trades]
    print(f"  MAE range: {min(maes):.1f}% to {max(maes):.1f}% (avg {sum(maes)/len(maes):.1f}%)")
    print(f"  MFE range: {min(mfes):.1f}% to {max(mfes):.1f}% (avg {sum(mfes)/len(mfes):.1f}%)")

    # Trades that recovered from deep drawdown
    recovered = [t for t in trades if t["low_pct"] <= -8 and t["net"] > 0]
    print(f"  Trades with MAE <= -8% that still WON: {len(recovered)}")
    for t in recovered:
        print(f"    {t['date']} {t['entry_time']} {t['instrument']} MAE={t['low_pct']:.1f}% -> P&L=Rs.{t['net']:,.2f}")

    # Trades that had small MAE but still lost
    small_mae_losses = [t for t in trades if t["low_pct"] > -5 and t["net"] < 0]
    print(f"  Trades with MAE > -5% that still LOST: {len(small_mae_losses)}")
    for t in small_mae_losses:
        print(f"    {t['date']} {t['entry_time']} {t['instrument']} MAE={t['low_pct']:.1f}% -> P&L=Rs.{t['net']:,.2f} ({t['exit_reason']})")

    # 8. Exit reason detail
    print(f"\nEXIT REASON DETAIL:")
    reason_stats = defaultdict(lambda: {"count": 0, "pnl": 0.0, "wins": 0})
    for t in trades:
        reason = t["exit_reason"][:45] if t["exit_reason"] else "UNKNOWN"
        reason_stats[reason]["count"] += 1
        reason_stats[reason]["pnl"] += t["net"]
        if t["net"] > 0:
            reason_stats[reason]["wins"] += 1

    for reason, stats in sorted(reason_stats.items(), key=lambda x: -x[1]["pnl"]):
        wr = stats["wins"] / stats["count"] * 100 if stats["count"] else 0
        print(f"  {reason:<48} n={stats['count']:>2} P&L=Rs.{stats['pnl']:>11,.2f} WR={wr:>5.1f}%")

    # 9. Trade-by-trade table
    print(f"\nTRADE-BY-TRADE:")
    print(f"{'Date':<11} {'Time':<6} {'Dir':<5} {'ExitType':<14} {'MAE':>6} {'MFE':>6} {'P&L':>12} {'Scale':>6}")
    print("-" * 78)
    for t in sorted(trades, key=lambda x: (x["date"], x["entry_time"])):
        print(f"{t['date']:<11} {t['entry_time']:<6} {t['direction']:<5} {t['exit_type']:<14} "
              f"{t['low_pct']:>6.1f}% {t['high_pct']:>6.1f}% "
              f"Rs.{t['net']:>10,.2f} {t['scaled_in']:>6}")

    return trades


def cross_exp_analysis(expB, expC):
    print(f"\n{'='*80}")
    print("CROSS-EXPERIMENT COMPARISON")
    print(f"{'='*80}")

    # Same-day same-instrument comparison
    expB_by_date = defaultdict(list)
    expC_by_date = defaultdict(list)
    for t in expB:
        expB_by_date[t["date"]].append(t)
    for t in expC:
        expC_by_date[t["date"]].append(t)

    common_dates = set(expB_by_date.keys()) & set(expC_by_date.keys())
    print(f"\nCommon trading dates: {sorted(common_dates)}")

    for date in sorted(common_dates):
        b_trades = expB_by_date[date]
        c_trades = expC_by_date[date]
        b_pnl = sum(t["net"] for t in b_trades)
        c_pnl = sum(t["net"] for t in c_trades)
        print(f"\n  {date}:")
        print(f"    expB: {len(b_trades)} trades, P&L=Rs.{b_pnl:,.2f}")
        print(f"    expC: {len(c_trades)} trades, P&L=Rs.{c_pnl:,.2f}")
        print(f"    Diff:  Rs.{c_pnl - b_pnl:+,.2f} (expC - expB)")


def main():
    expB = parse_trades(os.path.join(LOG_DIR, "live_paper_trade_log_expB_trades.txt"))
    expC = parse_trades(os.path.join(LOG_DIR, "live_paper_trade_log_expC_trades.txt"))

    print(f"Parsed expB: {len(expB)} trades")
    print(f"Parsed expC: {len(expC)} trades")

    analyze("expB", expB)
    analyze("expC", expC)
    cross_exp_analysis(expB, expC)

    print(f"\n{'='*80}")
    print("KEY INSIGHTS FOR P&L IMPROVEMENT")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()