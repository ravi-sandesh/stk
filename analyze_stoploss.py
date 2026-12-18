#!/usr/bin/env python3
"""Simulate different stop-loss levels for expC using logged MAE/MFE data."""

import re
import os

LOG_FILE = "/home/ubuntu/stock/live_paper_trade_log_expC_trades.txt"

TRADE_RE = re.compile(
    r"^TRADE\s+(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}:\d{2}\s+->\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\[([^\]]+)\]\s+(\w+)",
    re.MULTILINE,
)
ENTRY_RE = re.compile(r"^\s*Exit fill\s*:\s*Rs\.([\d,.]+)\s+\(([\d.-]+)% vs entry\)", re.MULTILINE)
# Actually entry is on "Premium ... fill Rs.X" line
ENTRY_FILL_RE = re.compile(r"Premium\s*:\s*quote\s*Rs\.([\d,.]+)\s*\+\s*slippage\s*Rs\.([\d,.]+)\s*=\s*fill\s*Rs\.([\d,.]+)")
LOW_RE = re.compile(r"^\s*Low water\s*:\s*Rs\.([\d,.]+)\s+\(([-+\d.]+)%\)", re.MULTILINE)
HIGH_RE = re.compile(r"^\s*High water\s*:\s*Rs\.([\d,.]+)\s+\(([-+\d.]+)%\)", re.MULTILINE)
NET_RE = re.compile(r"^\s*Net\s*:\s*Rs\.([\d,.-]+)", re.MULTILINE)
SIZE_RE = re.compile(r"^\s*Size\s*:\s*(\d+) lot\(s\)")


def parse_trades(filepath):
    with open(filepath) as f:
        text = f.read()

    trades = []
    for m in TRADE_RE.finditer(text):
        start = m.start()
        next_m = TRADE_RE.search(text, start + 1)
        end = next_m.start() if next_m else len(text)
        block = text[start:end]

        entry_fill_m = ENTRY_FILL_RE.search(block)
        low_m = LOW_RE.search(block)
        high_m = HIGH_RE.search(block)
        net_m = NET_RE.search(block)
        size_m = SIZE_RE.search(block)

        if not (entry_fill_m and low_m and high_m and net_m):
            continue

        entry = float(entry_fill_m.group(3).replace(",", ""))
        low_pct = float(low_m.group(2))
        high_pct = float(high_m.group(2))
        net = float(net_m.group(1).replace(",", ""))
        lots = int(size_m.group(1)) if size_m else 1

        trades.append({
            "date": m.group(1),
            "type": m.group(2),
            "instrument": m.group(3),
            "entry": entry,
            "low_pct": low_pct,      # max adverse excursion %
            "high_pct": high_pct,    # max favorable excursion %
            "net": net,              # actual net P&L
            "lots": lots,
        })
    return trades


def simulate(trades, stop_pct):
    """
    Simulate: if low_pct <= -stop_pct, trade is stopped out at -stop_pct.
    Otherwise, trade exits at actual result.
    Position size adjusted so risk per trade stays constant (Rs.8750).
    
    Risk per trade = position_value * stop_pct = 8750
    So position_value = 8750 / stop_pct
    
    P&L per lot = (exit_pct - entry_pct) * entry_price * qty_per_lot
    But simpler: actual P&L scales with position size.
    
    For simulation, we scale P&L by (new_position / old_position).
    old_position_value = 8750 / 0.10 = 87500 (since expC uses 10% stop)
    new_position_value = 8750 / stop_pct
    
    scale_factor = new_position_value / old_position_value = 0.10 / stop_pct
    
    If stopped: P&L = -8750 (risked amount)
    If not stopped: P&L = actual_net * scale_factor
    """
    total = 0.0
    results = []
    risk_budget = 8750.0
    old_stop = 0.10  # expC's current stop

    for t in trades:
        scale = old_stop / stop_pct  # position size adjustment
        if t["low_pct"] <= -stop_pct * 100:
            # Stopped out
            pnl = -risk_budget  # lose the full risk budget
            exit_reason = "STOP"
        else:
            # Survived to actual exit
            pnl = t["net"] * scale
            exit_reason = "HOLD"

        total += pnl
        results.append({
            "date": t["date"],
            "instrument": t["instrument"],
            "low_pct": t["low_pct"],
            "high_pct": t["high_pct"],
            "actual_net": t["net"],
            "sim_pnl": pnl,
            "exit": exit_reason,
        })
    return total, results


def main():
    trades = parse_trades(LOG_FILE)
    print(f"Parsed {len(trades)} expC trades\n")

    print("=== Trade-by-trade MAE/MFE ===")
    for t in trades:
        print(f"{t['date']} | {t['instrument'][:35]:35s} | "
              f"MAE: {t['low_pct']:>6.1f}% | MFE: {t['high_pct']:>6.1f}% | "
              f"Actual: Rs.{t['net']:>9,.2f} | Lots: {t['lots']}")

    print("\n=== Stop-loss simulation (risk budget Rs.8,750 per trade) ===")
    print(f"{'Stop':<8} {'Trades':<8} {'Stopped':<10} {'Survived':<10} {'Net P&L':<15} {'Win Rate':<10}")
    
    stop_levels = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]
    best = None

    for stop in stop_levels:
        total, results = simulate(trades, stop)
        stopped = sum(1 for r in results if r["exit"] == "STOP")
        survived = len(results) - stopped
        wins = sum(1 for r in results if r["sim_pnl"] > 0)
        win_rate = wins / len(results) * 100 if results else 0
        print(f"{stop*100:>5.0f}%   | {len(results):>5}     | {stopped:>7}    | {survived:>8}    | Rs.{total:>11,.2f} | {win_rate:>7.1f}%")

        if best is None or total > best[1]:
            best = (stop, total, win_rate, stopped, survived)

    print(f"\n=== BEST STOP-LOSS ===")
    print(f"Stop: {best[0]*100:.0f}%")
    print(f"Net P&L: Rs.{best[1]:,.2f}")
    print(f"Win rate: {best[2]:.1f}%")
    print(f"Stopped out: {best[3]} trades, Survived: {best[4]} trades")

    # Compare to current 10%
    total_10, _ = simulate(trades, 0.10)
    print(f"\nCurrent 10% stop net P&L: Rs.{total_10:,.2f}")
    print(f"Improvement with {best[0]*100:.0f}% stop: Rs.{best[1] - total_10:,.2f}")


if __name__ == "__main__":
    main()