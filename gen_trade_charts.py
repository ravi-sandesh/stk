#!/usr/bin/env python3
"""Parse paper trade logs and generate performance charts for expB and expC."""

import re
import os
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

LOG_DIR = "/home/ubuntu/stock"
OUT_DIR = "/home/ubuntu/stock/charts"
os.makedirs(OUT_DIR, exist_ok=True)

TRADE_RE = re.compile(
    r"^TRADE\s+(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}:\d{2}\s+->\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\[([^\]]+)\]\s+(\w+)",
    re.MULTILINE,
)
NET_RE = re.compile(r"^\s*Net\s*:\s*Rs\.([\d,.-]+)", re.MULTILINE)
BALANCE_RE = re.compile(r"^\s*Balance\s*:\s*Rs\.([\d,.-]+)", re.MULTILINE)


def parse_trades(filepath):
    """Parse a trades txt file and return list of trade dicts."""
    with open(filepath, "r") as f:
        text = f.read()

    trades = []
    for m in TRADE_RE.finditer(text):
        date_str = m.group(1)
        trade_type = m.group(2)
        instrument = m.group(3)
        start = m.start()
        # Bound the search to this trade's block (up to the next TRADE header)
        next_m = TRADE_RE.search(text, start + 1)
        end = next_m.start() if next_m else len(text)
        block = text[start:end]

        # Find Net and Balance within this trade's block only
        net_m = NET_RE.search(block)
        bal_m = BALANCE_RE.search(block)

        if net_m:
            net_str = net_m.group(1).replace(",", "")
            net = float(net_str)
        else:
            net = 0.0

        balance = None
        if bal_m:
            balance = float(bal_m.group(1).replace(",", ""))

        trades.append(
            {
                "date": datetime.strptime(date_str, "%Y-%m-%d"),
                "type": trade_type,
                "instrument": instrument,
                "net": net,
                "balance": balance,
            }
        )
    return trades


def to_rupees(x):
    return f"Rs.{x:,.2f}"


def plot_cumulative(ax, trades, label, color):
    """Plot cumulative P&L over time."""
    cum = 0.0
    dates = []
    vals = []
    for t in trades:
        cum += t["net"]
        dates.append(t["date"])
        vals.append(cum)
    ax.plot(dates, vals, marker="o", linewidth=2, markersize=5, label=label, color=color)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("Cumulative P&L (Rs.)")
    ax.set_title("Cumulative P&L Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    return dates, vals


def plot_per_trade(ax, trades, label, color):
    """Plot per-trade net P&L as bars."""
    dates = [t["date"] for t in trades]
    pnls = [t["net"] for t in trades]
    colors = ["#2ecc71" if p >= 0 else "#e74c3c" for p in pnls]
    bars = ax.bar(range(len(trades)), pnls, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Net P&L per Trade (Rs.)")
    ax.set_title(f"Per-Trade P&L — {label}")
    ax.set_xlabel("Trade #")
    ax.grid(True, alpha=0.3, axis="y")
    # Annotate with values
    for i, (bar, p) in enumerate(zip(bars, pnls)):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + (max(pnls) * 0.02 if height >= 0 else -max([abs(x) for x in pnls]) * 0.02),
            f"{p:,.0f}",
            ha="center",
            va="bottom" if height >= 0 else "top",
            fontsize=7,
            rotation=90,
        )
    return dates, pnls


def plot_daily(ax, trades, label, color):
    """Aggregate P&L by day and plot."""
    daily = {}
    for t in trades:
        d = t["date"].date()
        daily[d] = daily.get(d, 0.0) + t["net"]
    days = sorted(daily.keys())
    vals = [daily[d] for d in days]
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in vals]
    ax.bar(range(len(days)), vals, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Daily Net P&L (Rs.)")
    ax.set_title(f"Daily P&L — {label}")
    ax.set_xlabel("Trading Day")
    ax.set_xticks(range(len(days)))
    ax.set_xticklabels([d.strftime("%b %d") for d in days], rotation=45, ha="right")
    ax.grid(True, alpha=0.3, axis="y")


def plot_winloss(ax, trades, label):
    """Pie chart of win vs loss."""
    wins = sum(1 for t in trades if t["net"] > 0)
    losses = sum(1 for t in trades if t["net"] < 0)
    breakeven = sum(1 for t in trades if t["net"] == 0)
    sizes = []
    labels = []
    colors = []
    if wins > 0:
        sizes.append(wins)
        labels.append(f"Wins ({wins})")
        colors.append("#2ecc71")
    if losses > 0:
        sizes.append(losses)
        labels.append(f"Losses ({losses})")
        colors.append("#e74c3c")
    if breakeven > 0:
        sizes.append(breakeven)
        labels.append(f"Breakeven ({breakeven})")
        colors.append("#f1c40f")
    ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
    ax.set_title(f"Win / Loss — {label}\nTotal trades: {len(trades)}")


def plot_instrument(ax, trades, label):
    """P&L by instrument."""
    inst = {}
    for t in trades:
        inst[t["instrument"]] = inst.get(t["instrument"], 0.0) + t["net"]
    instruments = list(inst.keys())
    vals = list(inst.values())
    colors = ["#3498db", "#9b59b6"][: len(instruments)]
    ax.bar(instruments, vals, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Net P&L (Rs.)")
    ax.set_title(f"P&L by Instrument — {label}")
    ax.grid(True, alpha=0.3, axis="y")


def main():
    expB = parse_trades(os.path.join(LOG_DIR, "live_paper_trade_log_expB_trades.txt"))
    expC = parse_trades(os.path.join(LOG_DIR, "live_paper_trade_log_expC_trades.txt"))

    print(f"expB: {len(expB)} trades")
    print(f"expC: {len(expC)} trades")

    # ---------- Figure 1: Side-by-side cumulative + per trade ----------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Experiment B — Paper Trading Performance", fontsize=16, fontweight="bold")
    plot_cumulative(axes[0, 0], expB, "expB", "#2980b9")
    plot_per_trade(axes[0, 1], expB, "expB", "#2980b9")
    plot_daily(axes[1, 0], expB, "expB", "#2980b9")
    plot_winloss(axes[1, 1], expB, "expB")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUT_DIR, "expB_overview.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---------- Figure 2: Side-by-side cumulative + per trade ----------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Experiment C — Paper Trading Performance", fontsize=16, fontweight="bold")
    plot_cumulative(axes[0, 0], expC, "expC", "#8e44ad")
    plot_per_trade(axes[0, 1], expC, "expC", "#8e44ad")
    plot_daily(axes[1, 0], expC, "expC", "#8e44ad")
    plot_winloss(axes[1, 1], expC, "expC")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUT_DIR, "expC_overview.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---------- Figure 3: Comparison ----------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("expB vs expC — Comparison", fontsize=16, fontweight="bold")

    # Cumulative comparison
    cumB = 0.0
    cumC = 0.0
    datesB, valsB = [], []
    datesC, valsC = [], []
    for t in expB:
        cumB += t["net"]
        datesB.append(t["date"])
        valsB.append(cumB)
    for t in expC:
        cumC += t["net"]
        datesC.append(t["date"])
        valsC.append(cumC)
    axes[0, 0].plot(datesB, valsB, marker="o", label="expB", color="#2980b9", linewidth=2)
    axes[0, 0].plot(datesC, valsC, marker="s", label="expC", color="#8e44ad", linewidth=2)
    axes[0, 0].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[0, 0].set_ylabel("Cumulative P&L (Rs.)")
    axes[0, 0].set_title("Cumulative P&L Comparison")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0, 0].xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.setp(axes[0, 0].xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Per-trade comparison (aligned by trade index)
    max_len = max(len(expB), len(expC))
    x = range(max_len)
    b_pnls = [t["net"] for t in expB] + [0] * (max_len - len(expB))
    c_pnls = [t["net"] for t in expC] + [0] * (max_len - len(expC))
    width = 0.35
    axes[0, 1].bar([i - width / 2 for i in x], b_pnls, width, label="expB", color="#2980b9", alpha=0.8)
    axes[0, 1].bar([i + width / 2 for i in x], c_pnls, width, label="expC", color="#8e44ad", alpha=0.8)
    axes[0, 1].axhline(0, color="black", linewidth=1)
    axes[0, 1].set_ylabel("Net P&L (Rs.)")
    axes[0, 1].set_title("Per-Trade P&L Comparison")
    axes[0, 1].set_xlabel("Trade #")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis="y")

    # Daily comparison
    dailyB = {}
    dailyC = {}
    for t in expB:
        dailyB[t["date"].date()] = dailyB.get(t["date"].date(), 0.0) + t["net"]
    for t in expC:
        dailyC[t["date"].date()] = dailyC.get(t["date"].date(), 0.0) + t["net"]
    all_days = sorted(set(list(dailyB.keys()) + list(dailyC.keys())))
    b_vals = [dailyB.get(d, 0.0) for d in all_days]
    c_vals = [dailyC.get(d, 0.0) for d in all_days]
    x2 = range(len(all_days))
    axes[1, 0].bar([i - width / 2 for i in x2], b_vals, width, label="expB", color="#2980b9", alpha=0.8)
    axes[1, 0].bar([i + width / 2 for i in x2], c_vals, width, label="expC", color="#8e44ad", alpha=0.8)
    axes[1, 0].axhline(0, color="black", linewidth=1)
    axes[1, 0].set_ylabel("Daily Net P&L (Rs.)")
    axes[1, 0].set_title("Daily P&L Comparison")
    axes[1, 0].set_xlabel("Trading Day")
    axes[1, 0].set_xticks(list(x2))
    axes[1, 0].set_xticklabels([d.strftime("%b %d") for d in all_days], rotation=45, ha="right")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis="y")

    # Win/loss comparison
    b_wins = sum(1 for t in expB if t["net"] > 0)
    b_losses = sum(1 for t in expB if t["net"] < 0)
    c_wins = sum(1 for t in expC if t["net"] > 0)
    c_losses = sum(1 for t in expC if t["net"] < 0)
    x3 = [0, 1]
    axes[1, 1].bar([i - width / 2 for i in x3], [b_wins, c_wins], width, label="Wins", color="#2ecc71", alpha=0.8)
    axes[1, 1].bar([i + width / 2 for i in x3], [b_losses, c_losses], width, label="Losses", color="#e74c3c", alpha=0.8)
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].set_title("Wins vs Losses")
    axes[1, 1].set_xticks(x3)
    axes[1, 1].set_xticklabels(["expB", "expC"])
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUT_DIR, "comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---------- Print summary ----------
    print("\n=== SUMMARY ===")
    for name, trades in [("expB", expB), ("expC", expC)]:
        total = sum(t["net"] for t in trades)
        wins = [t for t in trades if t["net"] > 0]
        losses = [t for t in trades if t["net"] < 0]
        win_pnl = sum(t["net"] for t in wins)
        loss_pnl = sum(t["net"] for t in losses)
        win_rate = len(wins) / len(trades) * 100 if trades else 0
        avg_win = win_pnl / len(wins) if wins else 0
        avg_loss = loss_pnl / len(losses) if losses else 0
        print(f"\n{name}:")
        print(f"  Total trades: {len(trades)}")
        print(f"  Wins: {len(wins)} | Losses: {len(losses)} | Win rate: {win_rate:.1f}%")
        print(f"  Gross wins: Rs.{win_pnl:,.2f} | Gross losses: Rs.{loss_pnl:,.2f}")
        print(f"  Net P&L: Rs.{total:,.2f}")
        print(f"  Avg win: Rs.{avg_win:,.2f} | Avg loss: Rs.{avg_loss:,.2f}")
        if trades:
            print(f"  Starting balance: Rs.{trades[0]['balance']:,.2f}" if trades[0]['balance'] else "  Starting balance: N/A")
            print(f"  Ending balance: Rs.{trades[-1]['balance']:,.2f}" if trades[-1]['balance'] else "  Ending balance: N/A")

    print(f"\nCharts saved to: {OUT_DIR}/")
    for f in sorted(os.listdir(OUT_DIR)):
        print(f"  {f}")


if __name__ == "__main__":
    main()