#!/usr/bin/env python3
"""
Historical backtest of the mother-candle breakout strategy on NIFTY 15-min index data.
2025 (full year) + 2026 YTD.

LIMITATION: No historical options premium data available. We backtest the exact SIGNAL
logic and proxy option premium moves as index moves x LEVERAGE (sensitivity-tested).
"""

import os
import numpy as np
import pandas as pd
from collections import defaultdict

CSV = "NSE_Nifty_50_Index_Minute_data/NIFTY 50_15minute.csv"
OUT = "/home/ubuntu/stock/backtest_results"
os.makedirs(OUT, exist_ok=True)


def load_data():
    df = pd.read_csv(CSV)
    df.columns = [c.lower().strip() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["date"])
    df.set_index("datetime", inplace=True)
    df.sort_index(inplace=True)
    return df


def compute_indicators(df):
    df = df.copy()
    df["body"] = (df["close"] - df["open"]).abs()
    df["length"] = df["high"] - df["low"]
    df["avg_body_8"] = df["body"].rolling(8).mean().shift(1)
    df["is_mc"] = (df["body"] >= 1.5 * df["avg_body_8"]) & (df["body"] >= 0.7 * df["length"])
    df["mc_high"] = np.where(df["is_mc"], df["high"], np.nan)
    df["mc_low"] = np.where(df["is_mc"], df["low"], np.nan)
    df["active_mc_high"] = pd.Series(df["mc_high"]).ffill(limit=50)
    df["active_mc_low"] = pd.Series(df["mc_low"]).ffill(limit=50)
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["trend"] = np.where(df["close"] > df["ema50"], "UP", "DOWN")

    # ADX(14) manual — align all series to df.index
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()
    return df


def generate_signals(df, years=(2025, 2026)):
    """Generate breakout signals using exact engine logic."""
    signals = []
    df = df.copy()
    years_set = set(years)

    for i in range(1, len(df)):
        ts = df.index[i]
        if ts.year not in years_set:
            continue
        if ts.hour == 9 and ts.minute <= 15:  # skip opening bar
            continue

        cur = df.iloc[i]
        prev = df.iloc[i - 1]
        if pd.isna(cur["active_mc_high"]) or pd.isna(cur["adx"]):
            continue

        # ADX state machine
        mode = "LIVE"
        if cur["adx"] > 35:
            mode = "PAPER"
        elif cur["adx"] < 25:
            mode = "LIVE"

        signal = None
        option_type = None
        if (cur["close"] > cur["active_mc_high"]) and (prev["close"] <= prev["active_mc_high"]) and (cur["trend"] == "UP"):
            signal, option_type = "LONG", "CE"
        elif (cur["close"] < cur["active_mc_low"]) and (prev["close"] >= prev["active_mc_low"]) and (cur["trend"] == "DOWN"):
            signal, option_type = "SHORT", "PE"

        if signal:
            signals.append({
                "datetime": ts,
                "date": ts.date(),
                "hour": ts.hour + ts.minute / 60.0,
                "signal": signal,
                "option_type": option_type,
                "entry_spot": cur["close"],
                "body_ratio": cur["body"] / cur["avg_body_8"] if cur["avg_body_8"] > 0 else 0,
                "adx": cur["adx"],
                "trend": cur["trend"],
                "mode": mode,
                "atr": (df["high"].iloc[i-13:i+1] - df["low"].iloc[i-13:i+1]).mean() if i >= 14 else np.nan,
            })
    return signals


def evaluate_trade(df, sig, end_idx, leverage, stop_pct, target_pct, scale_pct, trail_giveback=None):
    """
    Simulate one trade from signal to EOD using index moves x leverage as premium proxy.
    Rules: stop at -stop_pct, scale at +scale_pct (add equal lots, move stop to breakeven-ish),
    target at +target_pct, EOD square-off.
    Returns dict of outcome.
    """
    direction = 1 if sig["signal"] == "LONG" else -1
    entry_spot = sig["entry_spot"]
    sig_i = df.index.get_loc(sig["datetime"])

    mfe_idx = 0.0
    mae_idx = 0.0
    exit_prem_pct = None
    exit_reason = None
    scaled = False
    scale_prem_pct = scale_pct
    stop_prem_pct = -stop_pct
    target_prem_pct = target_pct

    # Walk forward bars
    for j in range(sig_i + 1, min(end_idx + 1, len(df))):
        bar = df.iloc[j]
        ts = df.index[j]

        # EOD: last bar before 15:30 (or 15:15)
        is_eod = (ts.hour == 15 and ts.minute >= 15)

        # Compute index move % from entry for high and low
        high_move = (bar["high"] - entry_spot) / entry_spot * 100 * direction * leverage
        low_move = (bar["low"] - entry_spot) / entry_spot * 100 * direction * leverage
        close_move = (bar["close"] - entry_spot) / entry_spot * 100 * direction * leverage

        mfe_idx = max(mfe_idx, high_move)
        mae_idx = min(mae_idx, low_move)

        # Check exits in priority: stop, target, scale
        if not scaled and low_move <= stop_prem_pct:
            exit_prem_pct = stop_prem_pct - 0.3  # gap/slip assumption
            exit_reason = "STOP"
            break
        if not scaled and scale_pct > 0 and high_move >= scale_prem_pct:
            scaled = True
            # after scaling, stop moved to entry + (scale - stop)/2 roughly; use breakeven+ buffer
            stop_prem_pct = scale_pct * 0.5
        if scaled and low_move <= stop_prem_pct:
            exit_prem_pct = stop_prem_pct - 0.3
            exit_reason = "SCALED_SL" if stop_prem_pct > 0 else "STOP"
            break
        if high_move >= target_prem_pct:
            exit_prem_pct = target_prem_pct - 0.3
            exit_reason = "SCALED_WIN" if scaled else "WIN"
            break
        if is_eod:
            exit_prem_pct = close_move
            exit_reason = "EOD"
            break

    if exit_prem_pct is None:
        exit_prem_pct = close_move if "close_move" in dir() else 0.0
        exit_reason = "EOD"

    # P&L in R units (1R = initial stop risk). Assume 2x size when scaled.
    # Premium % move relative to initial stop: r_multiple = prem_pct / stop_pct
    r1 = exit_prem_pct / stop_pct
    if scaled:
        # leg1 at r1, leg2 entered at scale level
        r2 = (exit_prem_pct - scale_pct) / stop_pct
        r_multiple = 0.5 * r1 + 0.5 * r2  # equal size, avg
    else:
        r_multiple = r1

    return {
        "r": r_multiple,
        "exit": exit_reason,
        "scaled": scaled,
        "mfe_idx": mfe_idx,
        "mae_idx": mae_idx,
        "prem_mfe": mfe_idx,
        "prem_mae": mae_idx,
    }


def run_backtest(df, signals, leverage=6.0, stop_pct=10.0, target_pct=40.0, scale_pct=20.0):
    # Group signals by date, find EOD index per date
    date_end = {}
    for idx, ts in enumerate(df.index):
        date_end[ts.date()] = idx  # last bar of day (but we want 15:15, data ends ~15:30)

    results = []
    for sig in signals:
        end_idx = date_end.get(sig["date"], len(df) - 1)
        out = evaluate_trade(df, sig, end_idx, leverage, stop_pct, target_pct, scale_pct)
        out.update({
            "date": sig["date"],
            "year": sig["datetime"].year,
            "hour": sig["hour"],
            "signal": sig["signal"],
            "mode": sig["mode"],
            "body_ratio": sig["body_ratio"],
            "adx": sig["adx"],
        })
        results.append(out)
    return pd.DataFrame(results)


def summarize(df_trades, label):
    if df_trades.empty:
        print(f"{label}: no trades")
        return
    total_r = df_trades["r"].sum()
    wins = (df_trades["r"] > 0).sum()
    losses = (df_trades["r"] < 0).sum()
    pf = df_trades.loc[df_trades["r"] > 0, "r"].sum() / abs(df_trades.loc[df_trades["r"] < 0, "r"].sum()) if losses > 0 else float("inf")
    print(f"\n{label}:")
    print(f"  Trades: {len(df_trades)} | Wins: {wins} | Losses: {losses} | WR: {wins/len(df_trades)*100:.1f}%")
    print(f"  Total R: {total_r:+.2f}R | Profit factor: {pf:.2f} | Avg R: {df_trades['r'].mean():+.3f}")
    print(f"  Scaled: {df_trades['scaled'].sum()} | Max drawdown (R): ", end="")
    cum = df_trades["r"].cumsum()
    print(f"{(cum - cum.cummax()).min():.2f}R")
    print(f"  Exit breakdown: {df_trades['exit'].value_counts().to_dict()}")


def main():
    print("Loading data...")
    raw = load_data()
    df = compute_indicators(raw)
    print("Generating signals for 2025-2026...")
    signals = generate_signals(df, years=(2025, 2026))
    print(f"Total signals: {len(signals)}")
    for y in [2025, 2026]:
        print(f"  {y}: {sum(1 for s in signals if s['datetime'].year == y)}")

    if not signals:
        print("No signals found. Exiting.")
        return

    print("\n" + "="*80)
    print("SIGNAL-LEVEL BACKTEST (index moves x leverage = option premium proxy)")
    print("="*80)

    # Sensitivity across leverage
    print("\n--- Leverage sensitivity (10% stop / 40% target / 20% scale) ---")
    print("ATM option premium leverage is typically 50-100x (delta~0.5 / small premium).")
    print(f"{'Lev':<6} {'2025 R':<12} {'2026 R':<12} {'Total R':<12} {'WR':<8} {'PF':<8} {'Scaled':<8}")
    print("-" * 68)
    for lev in [20, 40, 60, 80, 100, 150]:
        tr = run_backtest(df, signals, leverage=lev)
        r25 = tr[tr["year"] == 2025]["r"].sum()
        r26 = tr[tr["year"] == 2026]["r"].sum()
        wins = (tr["r"] > 0).sum()
        losses = (tr["r"] < 0).sum()
        pf = tr.loc[tr["r"] > 0, "r"].sum() / abs(tr.loc[tr["r"] < 0, "r"].sum()) if losses else float("inf")
        print(f"{lev:<6} {r25:>+11.2f} {r26:>+11.2f} {tr['r'].sum():>+11.2f} {wins/len(tr)*100:>6.1f}% {pf:>7.2f} {tr['scaled'].sum():>7}")

    # Main config: leverage 60
    print("\n--- Main config: leverage 60x ---")
    tr = run_backtest(df, signals, leverage=60.0)
    summarize(tr[tr["year"] == 2025], "2025 full year")
    summarize(tr[tr["year"] == 2026], "2026 YTD")

    # Stop sensitivity at leverage 60
    print("\n--- Stop-loss sensitivity (leverage 60x, 2025+2026 combined) ---")
    print(f"{'Stop':<6} {'Total R':<12} {'WR':<8} {'PF':<8} {'Scaled':<8}")
    print("-" * 45)
    for sl in [5, 8, 10, 12, 15, 20]:
        tt = run_backtest(df, signals, leverage=60.0, stop_pct=sl, target_pct=40, scale_pct=20)
        wins = (tt["r"] > 0).sum()
        losses = (tt["r"] < 0).sum()
        pf = tt.loc[tt["r"] > 0, "r"].sum() / abs(tt.loc[tt["r"] < 0, "r"].sum()) if losses else float("inf")
        print(f"{sl:>4}%  | {tt['r'].sum():>+10.2f} | {wins/len(tt)*100:>5.1f}% | {pf:>6.2f} | {tt['scaled'].sum():>6}")

    # By signal direction
    print("\n--- By direction (leverage 60x) ---")
    for sig_type in ["LONG", "SHORT"]:
        summarize(tr[tr["signal"] == sig_type], sig_type)

    # By hour
    print("\n--- By entry hour (leverage 60x) ---")
    for h in sorted(tr["hour"].astype(int).unique()):
        summarize(tr[tr["hour"].astype(int) == h], f"Hour {h:02d}")

    # By mode
    print("\n--- By ADX mode (leverage 60x) ---")
    for mode in ["LIVE", "PAPER"]:
        summarize(tr[tr["mode"] == mode], mode)

    # Save trades
    tr.to_csv(f"{OUT}/nifty_2025_2026_signals.csv", index=False)
    print(f"\nTrade-level results saved to {OUT}/nifty_2025_2026_signals.csv")


if __name__ == "__main__":
    main()