#!/usr/bin/env python3
"""Backtest expC across multiple stop-loss levels using historical trade data."""

import re
import os
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOG_FILE = "/home/ubuntu/stock/live_paper_trade_log_expC_trades.txt"
OUT_DIR = "/home/ubuntu/stock/backtest_results"
os.makedirs(OUT_DIR, exist_ok=True)

TRADE_RE = re.compile(
    r"^TRADE\s+(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}:\d{2}\s+->\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\[([^\]]+)\]\s+(\w+)",
    re.MULTILINE,
)
ENTRY_FILL_RE = re.compile(r"Premium\s*:\s*quote\s*Rs\.([\d,.]+)\s*\+\s*slippage\s*Rs\.([\d,.]+)\s*=\s*fill\s*Rs\.([\d,.]+)")
LOW_RE = re.compile(r"^\s*Low water\s*:\s*Rs\.([\d,.]+)\s+\(([-+\d.]+)%\)", re.MULTILINE)
HIGH_RE = re.compile(r"^\s*High water\s*:\s*Rs\.([\d,.]+)\s+\(([-+\d.]+)%\)", re.MULTILINE)
NET_RE = re.compile(r"^\s*Net\s*:\s*Rs\.([\d,.-]+)", re.MULTILINE)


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

        if not (entry_fill_m and low_m and high_m and net_m):
            continue

        entry = float(entry_fill_m.group(3).replace(",", ""))
        low_pct = float(low_m.group(2))
        high_pct = float(high_m.group(2))
        net = float(net_m.group(1).replace(",", ""))

        trades.append({
            "date": datetime.strptime(m.group(1), "%Y-%m-%d"),
            "type": m.group(2),
            "instrument": m.group(3),
            "entry": entry,
            "mae_pct": low_pct,   # maximum adverse excursion
            "mfe_pct": high_pct,  # maximum favorable excursion
            "actual_net": net,
        })
    return trades


def backtest(trades, stop_pct, risk_budget=8750.0, old_stop=0.10):
    """
    Constant risk budget backtest.
    
    For each trade:
    - Position size scaled so risk = risk_budget at stop_pct
    - scale = old_stop / stop_pct (relative to expC's actual 10% stop sizing)
    - If MAE <= -stop_pct*100: stopped out, P&L = -risk_budget
    - Else: P&L = actual_net * scale
    
    Returns dict of metrics.
    """
    results = []
    for t in trades:
        scale = old_stop / stop_pct
        if t["mae_pct"] <= -stop_pct * 100:
            pnl = -risk_budget
            exit_reason = "STOP"
        else:
            pnl = t["actual_net"] * scale
            exit_reason = "HOLD"

        results.append({
            "date": t["date"],
            "pnl": pnl,
            "actual_net": t["actual_net"],
            "exit": exit_reason,
            "mae": t["mae_pct"],
            "mfe": t["mfe_pct"],
            "scale": scale,
        })

    pnls = [r["pnl"] for r in results]
    total_pnl = sum(pnls)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    breakeven = [p for p in pnls if p == 0]

    # Equity curve & drawdown
    equity = [503369.54]  # expC starting capital
    for p in pnls:
        equity.append(equity[-1] + p)
    equity_arr = np.array(equity)
    running_max = np.maximum.accumulate(equity_arr)
    drawdown = (running_max - equity_arr) / running_max * 100
    max_dd = drawdown.max() * 100  # in percent

    # Metrics
    n_trades = len(pnls)
    win_rate = len(wins) / n_trades * 100 if n_trades else 0
    gross_profit = sum(wins)
    gross_loss = sum(losses)
    profit_factor = gross_profit / abs(gross_loss) if gross_loss != 0 else float("inf")
    avg_win = gross_profit / len(wins) if wins else 0
    avg_loss = gross_loss / len(losses) if losses else 0
    expectancy = total_pnl / n_trades if n_trades else 0

    # Sharpe-like (simplified: mean/std of daily returns not available, use per-trade)
    returns_std = np.std(pnls) if len(pnls) > 1 else 0
    sharpe = expectancy / returns_std if returns_std > 0 else 0

    # Consecutive losses
    max_consec_loss = 0
    curr_consec = 0
    for p in pnls:
        if p < 0:
            curr_consec += 1
            max_consec_loss = max(max_consec_loss, curr_consec)
        else:
            curr_consec = 0

    return {
        "stop_pct": stop_pct,
        "n_trades": n_trades,
        "stopped_out": sum(1 for r in results if r["exit"] == "STOP"),
        "survived": sum(1 for r in results if r["exit"] == "HOLD"),
        "total_pnl": total_pnl,
        "win_rate": win_rate,
        "wins": len(wins),
        "losses": len(losses),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "max_drawdown_pct": max_dd,
        "sharpe": sharpe,
        "max_consec_loss": max_consec_loss,
        "ending_equity": equity[-1],
        "results": results,
        "equity": equity,
    }


def main():
    trades = parse_trades(LOG_FILE)
    print(f"Parsed {len(trades)} expC trades\n")

    stop_levels = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.20]
    results = []

    print(f"{'Stop':<6} {'Trades':<7} {'Stopped':<9} {'Net P&L':<14} {'Win%':<7} {'PF':<7} {'MaxDD':<8} {'Exp/Trade':<11} {'End Eq':<14}")
    print("-" * 100)

    for sl in stop_levels:
        r = backtest(trades, sl)
        results.append(r)
        print(f"{sl*100:>5.0f}%  | {r['n_trades']:>5}    | {r['stopped_out']:>6}     | "
              f"Rs.{r['total_pnl']:>11,.2f} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>6.2f} | "
              f"{r['max_drawdown_pct']:>6.1f}% | Rs.{r['expectancy']:>9,.2f} | "
              f"Rs.{r['ending_equity']:>11,.2f}")

    # Find best by total P&L
    best_pnl = max(results, key=lambda r: r["total_pnl"])
    best_pf = max(results, key=lambda r: r["profit_factor"])
    best_sharpe = max(results, key=lambda r: r["sharpe"])

    print(f"\n{'='*100}")
    print(f"BEST BY TOTAL P&L:    {best_pnl['stop_pct']*100:.0f}% stop  -> Rs.{best_pnl['total_pnl']:,.2f}")
    print(f"BEST BY PROFIT FACTOR: {best_pf['stop_pct']*100:.0f}% stop  -> PF {best_pf['profit_factor']:.2f}")
    print(f"BEST BY SHARPE:       {best_sharpe['stop_pct']*100:.0f}% stop  -> Sharpe {best_sharpe['sharpe']:.2f}")

    # ---------- Charts ----------
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("expC — Stop-Loss Sensitivity Backtest (19 historical trades)", fontsize=16, fontweight="bold")

    stops = [r["stop_pct"] * 100 for r in results]
    pnls = [r["total_pnl"] for r in results]
    win_rates = [r["win_rate"] for r in results]
    pfs = [r["profit_factor"] for r in results]
    dd = [r["max_drawdown_pct"] for r in results]
    expectancies = [r["expectancy"] for r in results]

    # 1. Total P&L by stop level
    colors = ["#e74c3c" if p < 0 else "#27ae60" for p in pnls]
    axes[0, 0].bar(stops, pnls, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    axes[0, 0].axhline(0, color="black", linewidth=1)
    axes[0, 0].set_xlabel("Stop-Loss (%)")
    axes[0, 0].set_ylabel("Net P&L (Rs.)")
    axes[0, 0].set_title("Total P&L by Stop Level")
    axes[0, 0].grid(True, alpha=0.3, axis="y")
    for i, v in enumerate(pnls):
        axes[0, 0].text(stops[i], v + max(pnls)*0.02, f"{v:,.0f}", ha="center", fontsize=8, rotation=90)

    # 2. Win rate by stop level
    axes[0, 1].plot(stops, win_rates, marker="o", color="#3498db", linewidth=2)
    axes[0, 1].set_xlabel("Stop-Loss (%)")
    axes[0, 1].set_ylabel("Win Rate (%)")
    axes[0, 1].set_title("Win Rate by Stop Level")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 100)

    # 3. Profit factor by stop level
    axes[0, 2].plot(stops, pfs, marker="s", color="#9b59b6", linewidth=2)
    axes[0, 2].axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="Break-even PF=1.0")
    axes[0, 2].set_xlabel("Stop-Loss (%)")
    axes[0, 2].set_ylabel("Profit Factor")
    axes[0, 2].set_title("Profit Factor by Stop Level")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # 4. Max drawdown by stop level
    axes[1, 0].bar(stops, dd, color="#e67e22", alpha=0.8, edgecolor="black", linewidth=0.5)
    axes[1, 0].set_xlabel("Stop-Loss (%)")
    axes[1, 0].set_ylabel("Max Drawdown (%)")
    axes[1, 0].set_title("Max Drawdown by Stop Level")
    axes[1, 0].grid(True, alpha=0.3, axis="y")

    # 5. Expectancy per trade
    axes[1, 1].plot(stops, expectancies, marker="d", color="#2ecc71", linewidth=2)
    axes[1, 1].axhline(0, color="black", linewidth=1)
    axes[1, 1].set_xlabel("Stop-Loss (%)")
    axes[1, 1].set_ylabel("Expectancy per Trade (Rs.)")
    axes[1, 1].set_title("Expectancy per Trade by Stop Level")
    axes[1, 1].grid(True, alpha=0.3)

    # 6. Equity curves: best vs actual
    ax = axes[1, 2]
    actual = next(r for r in results if abs(r["stop_pct"] - 0.10) < 0.001)
    best = best_pnl
    dates_actual = [r["date"] for r in actual["results"]]
    dates_best = [r["date"] for r in best["results"]]
    ax.plot(dates_actual, actual["equity"][:-1], marker="o", label=f'Actual {actual["stop_pct"]*100:.0f}% stop', color="#e74c3c", linewidth=2)
    ax.plot(dates_best, best["equity"][:-1], marker="s", label=f'Best {best["stop_pct"]*100:.0f}% stop', color="#27ae60", linewidth=2)
    ax.axhline(503369.54, color="gray", linestyle="--", alpha=0.5, label="Start capital")
    ax.set_ylabel("Equity (Rs.)")
    ax.set_title(f"Equity Curve: Actual vs Best Stop")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUT_DIR, "expC_stop_sensitivity.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Detailed table saved to text
    with open(os.path.join(OUT_DIR, "expC_backtest_summary.txt"), "w") as f:
        f.write("expC Stop-Loss Backtest Results\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"{'Stop':<6} {'Trades':<7} {'Stopped':<9} {'Net P&L':<15} {'Win%':<7} {'PF':<8} {'AvgWin':<12} {'AvgLoss':<12} {'MaxDD':<9} {'Expect':<12} {'EndEq':<14}\n")
        f.write("-" * 100 + "\n")
        for r in results:
            f.write(f"{r['stop_pct']*100:>5.0f}%  | {r['n_trades']:>5}    | {r['stopped_out']:>6}     | "
                    f"Rs.{r['total_pnl']:>12,.2f} | {r['win_rate']:>5.1f}% | {r['profit_factor']:>7.2f} | "
                    f"Rs.{r['avg_win']:>10,.2f} | Rs.{r['avg_loss']:>10,.2f} | "
                    f"{r['max_drawdown_pct']:>7.1f}% | Rs.{r['expectancy']:>10,.2f} | "
                    f"Rs.{r['ending_equity']:>12,.2f}\n")
        f.write("\n" + "=" * 100 + "\n")
        f.write(f"BEST BY TOTAL P&L:    {best_pnl['stop_pct']*100:.0f}% stop  -> Rs.{best_pnl['total_pnl']:,.2f}\n")
        f.write(f"BEST BY PROFIT FACTOR: {best_pf['stop_pct']*100:.0f}% stop  -> PF {best_pf['profit_factor']:.2f}\n")
        f.write(f"BEST BY SHARPE:       {best_sharpe['stop_pct']*100:.0f}% stop  -> Sharpe {best_sharpe['sharpe']:.2f}\n")
        f.write(f"\nCurrent (10% stop):   Rs.{actual['total_pnl']:,.2f} | Win {actual['win_rate']:.1f}% | PF {actual['profit_factor']:.2f}\n")
        f.write(f"Improvement at best:  Rs.{best_pnl['total_pnl'] - actual['total_pnl']:+,.2f}\n")

    print(f"\nResults saved to: {OUT_DIR}/")
    print(f"  - expC_stop_sensitivity.png")
    print(f"  - expC_backtest_summary.txt")

    # Print detailed best stop breakdown
    print(f"\n{'='*100}")
    print(f"DETAILED: {best_pnl['stop_pct']*100:.0f}% STOP (Best by P&L)")
    print(f"{'='*100}")
    print(f"{'Date':<12} {'MAE':>6} {'MFE':>6} {'Actual P&L':>14} {'Sim P&L':>14} {'Exit':>8}")
    print("-" * 70)
    for r in best_pnl["results"]:
        print(f"{r['date'].strftime('%Y-%m-%d'):<12} "
              f"{r['mae']:>6.1f}% {r['mfe']:>6.1f}% "
              f"Rs.{r['actual_net']:>12,.2f} "
              f"Rs.{r['pnl']:>12,.2f} {r['exit']:>8}")


if __name__ == "__main__":
    main()