#!/usr/bin/env python3
"""Generate charts for the 2025-2026 NIFTY historical backtest."""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/ubuntu/stock")
from backtest_nifty_historical import load_data, compute_indicators, generate_signals, run_backtest

OUT = "/home/ubuntu/stock/backtest_results"
df = compute_indicators(load_data())
sig = generate_signals(df, years=(2025, 2026))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Mother-Candle Strategy — NIFTY 15-min Historical Backtest (2025–2026 YTD)", fontsize=15, fontweight="bold")

# 1. Leverage sensitivity by year
levs = [20, 40, 60, 80, 100, 150]
r25, r26, long_r, short_r = [], [], [], []
for lev in levs:
    tr = run_backtest(df, sig, leverage=lev)
    r25.append(tr[tr.year == 2025]["r"].sum())
    r26.append(tr[tr.year == 2026]["r"].sum())
    long_r.append(tr[tr.signal == "LONG"]["r"].sum())
    short_r.append(tr[tr.signal == "SHORT"]["r"].sum())

x = np.arange(len(levs))
w = 0.35
axes[0, 0].bar(x - w/2, r25, w, label="2025", color="#2980b9", alpha=0.8)
axes[0, 0].bar(x + w/2, r26, w, label="2026 YTD", color="#e67e22", alpha=0.8)
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels([f"{l}x" for l in levs])
axes[0, 0].axhline(0, color="black", linewidth=1)
axes[0, 0].set_ylabel("Total R")
axes[0, 0].set_title("Total R by Year & Leverage (all signals)")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3, axis="y")

# 2. LONG vs SHORT
axes[0, 1].bar(x - w/2, long_r, w, label="LONG (CE)", color="#e74c3c", alpha=0.8)
axes[0, 1].bar(x + w/2, short_r, w, label="SHORT (PE)", color="#27ae60", alpha=0.8)
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels([f"{l}x" for l in levs])
axes[0, 1].axhline(0, color="black", linewidth=1)
axes[0, 1].set_ylabel("Total R")
axes[0, 1].set_title("LONG vs SHORT Signals by Leverage")
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis="y")

# 3. Equity curve SHORT-only vs ALL (leverage 60)
tr_all = run_backtest(df, sig, leverage=60).sort_values("date")
tr_short = run_backtest(df, sig, leverage=60)
tr_short = tr_short[tr_short.signal == "SHORT"].sort_values("date")

cum_all = tr_all["r"].cumsum().values
cum_short = tr_short["r"].cumsum().values
axes[1, 0].plot(range(len(cum_all)), cum_all, label="All signals", color="#e74c3c", linewidth=1.5, alpha=0.8)
axes[1, 0].plot(range(len(cum_short)), cum_short, label="SHORT only", color="#27ae60", linewidth=1.5)
axes[1, 0].axhline(0, color="black", linewidth=1)
axes[1, 0].set_xlabel("Trade # (chronological)")
axes[1, 0].set_ylabel("Cumulative R")
axes[1, 0].set_title("Equity Curve: All vs SHORT-only (60x leverage)")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. By hour (SHORT only, 60x)
hours = sorted(tr_short["hour"].astype(int).unique())
h_means = [tr_short[tr_short["hour"].astype(int) == h]["r"].mean() for h in hours]
h_counts = [sum(1 for _ in tr_short[tr_short["hour"].astype(int) == h]["r"]) for h in hours]
colors = ["#27ae60" if m >= 0 else "#e74c3c" for m in h_means]
axes[1, 1].bar(hours, h_means, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
axes[1, 1].axhline(0, color="black", linewidth=1)
axes[1, 1].set_xlabel("Entry hour")
axes[1, 1].set_ylabel("Avg R per trade")
axes[1, 1].set_title("Avg R by Entry Hour — SHORT only (60x)")
axes[1, 1].grid(True, alpha=0.3, axis="y")
for h, m, c in zip(hours, h_means, h_counts):
    axes[1, 1].text(h, m + (0.02 if m >= 0 else -0.02), f"n={c}", ha="center",
                    va="bottom" if m >= 0 else "top", fontsize=8)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(f"{OUT}/nifty_2025_2026_backtest.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Chart saved to {OUT}/nifty_2025_2026_backtest.png")