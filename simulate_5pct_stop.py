#!/usr/bin/env python3
"""Simulate expC with 5% stop-loss and generate performance charts vs actual 10% stop."""

import re
import os
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

LOG_FILE = "/home/ubuntu/stock/live_paper_trade_log_expC_trades.txt"
OUT_DIR = "/home/ubuntu/stock/charts_5pct_stop"
os.makedirs(OUT_DIR, exist_ok=True)

TRADE_RE = re.compile(
    r"^TRADE\s+(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}:\d{2}\s+->\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\[([^\]]+)\]\s+(\w+)",
    re.MULTILINE,
)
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
            "date": datetime.strptime(m.group(1), "%Y-%m-%d"),
            "type": m.group(2),
            "instrument": m.group(3),
            "entry": entry,
            "low_pct": low_pct,
            "high_pct": high_pct,
            "actual_net": net,
            "lots": lots,
        })
    return trades


def simulate_with_stop(trades, stop_pct, risk_budget=8750.0):
    """
    Constant risk budget per trade.
    old_stop = 0.10 (expC actual). scale = old_stop / new_stop.
    If MAE <= -stop: P&L = -risk_budget (stopped out).
    Else: P&L = actual_net * scale.
    """
    results = []
    old_stop = 0.10
    for t in trades:
        scale = old_stop / stop_pct
        if t["low_pct"] <= -stop_pct * 100:
            pnl = -risk_budget
            exit_reason = "STOP"
        else:
            pnl = t["actual_net"] * scale
            exit_reason = "HOLD"

        results.append({
            "date": t["date"],
            "instrument": t["instrument"],
            "type": t["type"],
            "low_pct": t["low_pct"],
            "high_pct": t["high_pct"],
            "actual_net": t["actual_net"],
            "sim_pnl": pnl,
            "exit": exit_reason,
            "scale": scale,
            "lots": t["lots"],
        })
    return results


def main():
    trades = parse_trades(LOG_FILE)
    print(f"Parsed {len(trades)} expC trades\n")

    # Actual (10% stop)
    actual_results = simulate_with_stop(trades, 0.10)
    actual_pnls = [r["sim_pnl"] for r in actual_results]
    actual_total = sum(actual_pnls)
    actual_wins = sum(1 for p in actual_pnls if p > 0)
    actual_losses = sum(1 for p in actual_pnls if p < 0)

    # Simulated (5% stop)
    sim_results = simulate_with_stop(trades, 0.05)
    sim_pnls = [r["sim_pnl"] for r in sim_results]
    sim_total = sum(sim_pnls)
    sim_wins = sum(1 for p in sim_pnls if p > 0)
    sim_losses = sum(1 for p in sim_pnls if p < 0)

    # Print trade-by-trade comparison
    print(f"{'Date':<12} {'Instrument':<22} {'MAE':>6} {'MFE':>6} {'Actual':>12} {'5% Stop':>12} {'Exit':>8}")
    print("-" * 90)
    for i, (ar, sr) in enumerate(zip(actual_results, sim_results)):
        print(f"{ar['date'].strftime('%Y-%m-%d'):<12} "
              f"{ar['instrument']:<22} "
              f"{ar['low_pct']:>6.1f}% {ar['high_pct']:>6.1f}% "
              f"Rs.{ar['actual_net']:>10,.2f} Rs.{sr['sim_pnl']:>10,.2f} "
              f"{sr['exit']:>8}")

    print(f"\n{'='*90}")
    print(f"ACTUAL 10% STOP:")
    print(f"  Total P&L:    Rs.{actual_total:>12,.2f}")
    print(f"  Wins:         {actual_wins} | Losses: {actual_losses} | Win rate: {actual_wins/len(actual_pnls)*100:.1f}%")
    print(f"  Start bal:    Rs.{trades[0]['actual_net']/(-1) if False else 503369.54:>12,.2f}")
    print(f"  End bal:      Rs.{503369.54 + actual_total:>12,.2f}")

    print(f"\nSIMULATED 5% STOP:")
    print(f"  Total P&L:    Rs.{sim_total:>12,.2f}")
    print(f"  Wins:         {sim_wins} | Losses: {sim_losses} | Win rate: {sim_wins/len(sim_pnls)*100:.1f}%")
    stop_count = sum(1 for r in sim_results if r["exit"] == "STOP")
    print(f"  Stopped out:  {stop_count} trades")
    print(f"  End bal:      Rs.{503369.54 + sim_total:>12,.2f}")
    print(f"\n  IMPROVEMENT:  Rs.{sim_total - actual_total:>+12,.2f} ({(sim_total - actual_total)/abs(actual_total)*100:+.1f}%)")

    # ---------- Charts ----------
    dates = [r["date"] for r in actual_results]

    # Equity curves
    actual_eq = [503369.54]
    sim_eq = [503369.54]
    for p in actual_pnls:
        actual_eq.append(actual_eq[-1] + p)
    for p in sim_pnls:
        sim_eq.append(sim_eq[-1] + p)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("expC — Actual 10% Stop vs Simulated 5% Stop", fontsize=16, fontweight="bold")

    # 1. Equity curve
    axes[0, 0].plot(dates, actual_eq[:-1], marker="o", label="Actual 10% Stop", color="#e74c3c", linewidth=2)
    axes[0, 0].plot(dates, sim_eq[:-1], marker="s", label="Simulated 5% Stop", color="#27ae60", linewidth=2)
    axes[0, 0].axhline(503369.54, color="gray", linestyle="--", alpha=0.5, label="Starting capital")
    axes[0, 0].set_ylabel("Balance (Rs.)")
    axes[0, 0].set_title("Equity Curve Comparison")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0, 0].xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(axes[0, 0].xaxis.get_majorticklabels(), rotation=45, ha="right")

    # 2. Cumulative P&L
    actual_cum = [0]
    sim_cum = [0]
    for p in actual_pnls:
        actual_cum.append(actual_cum[-1] + p)
    for p in sim_pnls:
        sim_cum.append(sim_cum[-1] + p)
    axes[0, 1].plot(dates, actual_cum[:-1], marker="o", label="Actual 10% Stop", color="#e74c3c", linewidth=2)
    axes[0, 1].plot(dates, sim_cum[:-1], marker="s", label="Simulated 5% Stop", color="#27ae60", linewidth=2)
    axes[0, 1].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[0, 1].set_ylabel("Cumulative P&L (Rs.)")
    axes[0, 1].set_title("Cumulative P&L Comparison")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0, 1].xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45, ha="right")

    # 3. Per-trade P&L comparison
    x = range(len(trades))
    width = 0.35
    axes[1, 0].bar([i - width/2 for i in x], actual_pnls, width, label="Actual 10% Stop", color="#e74c3c", alpha=0.8)
    axes[1, 0].bar([i + width/2 for i in x], sim_pnls, width, label="Simulated 5% Stop", color="#27ae60", alpha=0.8)
    axes[1, 0].axhline(0, color="black", linewidth=1)
    axes[1, 0].set_ylabel("P&L (Rs.)")
    axes[1, 0].set_title("Per-Trade P&L Comparison")
    axes[1, 0].set_xlabel("Trade #")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis="y")

    # 4. Win/loss pie comparison
    # Draw two pies side by side using subplots isn't trivial in 2x2, so use text summary instead
    ax4 = axes[1, 1]
    ax4.axis("off")
    summary_text = (
        f"SUMMARY\n"
        f"{'-'*30}\n"
        f"Metric                  | 10% Stop | 5% Stop\n"
        f"{'-'*30}\n"
        f"Total P&L               | Rs.{actual_total:>10,.2f} | Rs.{sim_total:>10,.2f}\n"
        f"Win rate                | {actual_wins/len(actual_pnls)*100:>9.1f}% | {sim_wins/len(sim_pnls)*100:>9.1f}%\n"
        f"Wins                    | {actual_wins:>10} | {sim_wins:>9}\n"
        f"Losses                  | {actual_losses:>10} | {sim_losses:>9}\n"
        f"Stopped out             | {sum(1 for r in actual_results if r['exit']=='STOP'):>10} | {stop_count:>9}\n"
        f"Starting balance        | Rs.{503369.54:>10,.2f} | Rs.{503369.54:>10,.2f}\n"
        f"Ending balance          | Rs.{503369.54 + actual_total:>10,.2f} | Rs.{503369.54 + sim_total:>10,.2f}\n"
        f"{'-'*30}\n"
        f"Improvement:            |          | Rs.{sim_total - actual_total:+,.2f}\n"
    )
    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=11,
             fontfamily="monospace", va="top", ha="left",
             bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.3))

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUT_DIR, "expC_5pct_stop_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nChart saved to: {OUT_DIR}/expC_5pct_stop_comparison.png")


if __name__ == "__main__":
    main()