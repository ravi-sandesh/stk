#!/usr/bin/env python3
"""
Offline backtest: Failed-gap -> Mother-bar SHORT and gap-down fade LONG
(paper-only).

Per-gap-day loop (gap days are a small subset of all trading days, so this is
fast). Same rules as the live shadow arms:

  SHORT (direction="short", default):
  - Index gaps up >= gap_min_pct at 09:15 vs previous session close.
  - Watch for failure: a 15m close below the day open.
  - After failure: first 15m close below the 09:30 mother-bar low -> signal.
  - Enter at the NEXT bar's open. Stop = highest high from 09:15 through the
    signal bar (morning high so far). Exit at stop hit or EOD close.

  LONG (direction="long"):
  - Index gaps down >= gap_min_pct (absolute) at 09:15 vs previous close.
  - Watch for failure: a 15m close above the day open.
  - After failure: first 15m close above the 09:30 mother-bar high -> signal.
  - Enter at the NEXT bar's open. Stop = lowest low from 09:15 through the
    signal bar (morning low so far). Exit at stop hit or EOD close.

  Both: one trade per index per day. No new signals at/after
  fg_last_signal_time. No EMA50 gate, no soft-signal gate, no expiry-day block.

Underlying spot proxy only: no option premiums, slippage, or costs.
Results are in index points and R multiples.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, time as dtime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("NSE_Nifty_50_Index_Minute_data")

FILE_MAP = {
    "NIFTY": DATA_DIR / "NIFTY 50_15minute.csv",
    "BANKNIFTY": Path(".cache/breadth_2y/idx_NSEBANK_056895ebcd.csv"),
}


def load_15m(index: str, start: date | None, end: date | None) -> pd.DataFrame:
    path = FILE_MAP[index]
    if not path.exists():
        raise FileNotFoundError(f"No 15m data file for {index}: {path}")

    df = pd.read_csv(path)
    colmap = {}
    for c in df.columns:
        lc = c.strip().lower()
        if lc in ("datetime", "date", "ts", "timestamp"):
            colmap[c] = "bar_start"
        elif lc == "open":
            colmap[c] = "open"
        elif lc == "high":
            colmap[c] = "high"
        elif lc == "low":
            colmap[c] = "low"
        elif lc == "close":
            colmap[c] = "close"
        elif lc == "volume":
            colmap[c] = "volume"
    df = df.rename(columns=colmap)

    if "bar_start" not in df.columns:
        raise ValueError(f"No datetime column in {path}: {list(df.columns)}")

    df["bar_start"] = pd.to_datetime(df["bar_start"], errors="coerce")
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["bar_start", "open", "high", "low", "close"])
    df = df.sort_values("bar_start").reset_index(drop=True)

    df = df[(df["bar_start"].dt.time >= dtime(9, 15)) &
            (df["bar_start"].dt.time <= dtime(15, 15))].copy()

    if start is not None:
        df = df[df["bar_start"].dt.date >= start]
    if end is not None:
        df = df[df["bar_start"].dt.date <= end]

    return df


def backtest_failed_gap(
    df: pd.DataFrame,
    index: str,
    gap_min_pct: float = 0.10,
    last_signal_time: dtime = dtime(13, 0),
    stop_buffer_pct: float = 0.0,
    direction: str = "short",
) -> list[dict]:
    """
    Backtest the failed-gap -> mother-bar rule for SHORT (gap-up breakdown)
    or LONG (gap-down fade). Loops over eligible gap days only. Returns one
    dict per completed trade.
    """
    if direction not in ("short", "long"):
        raise ValueError(f"direction must be 'short' or 'long', got {direction!r}")
    is_long = direction == "long"
    results = []

    # Day-level info: prev close, day open.
    day_close = df.groupby(df["bar_start"].dt.date)["close"].last()
    day_open = df.groupby(df["bar_start"].dt.date)["open"].first()
    trading_days = sorted(df["bar_start"].dt.date.unique())
    prev_close_map = {}
    for i, day in enumerate(trading_days):
        prev_close_map[day] = None if i == 0 else float(day_close.iloc[i - 1])

    for day in trading_days:
        prev_close = prev_close_map[day]
        if prev_close is None or prev_close <= 0:
            continue

        day_df = df[df["bar_start"].dt.date == day].sort_values("bar_start").reset_index(drop=True)
        if len(day_df) < 4:
            continue

        do = float(day_open.loc[day])
        gap_pct = (do / prev_close - 1.0) * 100.0

        # Only gap-up days for SHORT; only gap-down days for LONG.
        if is_long:
            if gap_pct > -gap_min_pct:
                continue
        elif gap_pct < gap_min_pct:
            continue

        # 09:30 mother bar.
        mc_mask = day_df["bar_start"].dt.time == dtime(9, 30)
        if not mc_mask.any():
            continue
        mc_pos = int(day_df.index[mc_mask][0])
        mc_high = float(day_df.loc[mc_pos, "high"])
        mc_low = float(day_df.loc[mc_pos, "low"])
        mc_level = mc_high if is_long else mc_low

        times = day_df["bar_start"].dt.time
        opens = day_df["open"].to_numpy(dtype=float)
        highs = day_df["high"].to_numpy(dtype=float)
        lows = day_df["low"].to_numpy(dtype=float)
        closes = day_df["close"].to_numpy(dtype=float)
        n = len(day_df)

        # Morning extreme so far.
        morning_high = np.maximum.accumulate(highs)
        morning_low = np.minimum.accumulate(lows)

        # Failure: first bar closing back through the day open.
        failure_pos = None
        for pos in range(n):
            if (closes[pos] > do) if is_long else (closes[pos] < do):
                failure_pos = pos
                break
        if failure_pos is None:
            continue  # no failure

        # Signal: first bar after failure closing beyond the mother-bar level,
        # before cutoff.
        signal_pos = None
        for pos in range(failure_pos + 1, n):
            if times.iloc[pos] >= last_signal_time:
                break
            if (closes[pos] > mc_level) if is_long else (closes[pos] < mc_level):
                signal_pos = pos
                break
        if signal_pos is None:
            continue  # no signal

        if is_long:
            stop = morning_low[signal_pos] * (
                1.0 - stop_buffer_pct / 100.0)
        else:
            stop = morning_high[signal_pos] * (
                1.0 + stop_buffer_pct / 100.0)

        # Entry: next bar open.
        entry_pos = signal_pos + 1
        if entry_pos >= n:
            continue
        entry_price = opens[entry_pos]

        # Exit: walk forward from entry.
        exit_price = None
        exit_time = None
        exit_reason = None
        exit_pos = entry_pos

        for pos in range(entry_pos, n):
            if (lows[pos] <= stop) if is_long else (highs[pos] >= stop):
                exit_price = stop
                exit_time = day_df["bar_start"].iloc[pos]
                exit_reason = "STOP"
                exit_pos = pos
                break
            if times.iloc[pos] >= dtime(15, 15):
                exit_price = closes[pos]
                exit_time = day_df["bar_start"].iloc[pos]
                exit_reason = "EOD"
                exit_pos = pos
                break

        if exit_price is None:
            exit_price = closes[-1]
            exit_time = day_df["bar_start"].iloc[-1]
            exit_reason = "EOD"
            exit_pos = n - 1

        if is_long:
            # LONG: risk = entry - stop (positive), move = exit - entry.
            risk = entry_price - stop
            move = exit_price - entry_price
        else:
            # SHORT: risk = stop - entry (positive), move = entry - exit.
            risk = stop - entry_price
            move = entry_price - exit_price
        if risk <= 0:
            continue
        r_multiple = move / risk

        # MFE / MAE for trade window [entry_pos, exit_pos].
        mfe = 0.0
        mae = 0.0
        for pos2 in range(entry_pos, exit_pos + 1):
            if is_long:
                mfe = max(mfe, highs[pos2] - entry_price)
                mae = max(mae, entry_price - lows[pos2])
            else:
                mfe = max(mfe, entry_price - lows[pos2])
                mae = max(mae, highs[pos2] - entry_price)

        results.append({
            "date": day.isoformat(),
            "index": index,
            "direction": direction,
            "gap_pct": round(gap_pct, 4),
            "day_open": round(do, 2),
            "mc_high": round(mc_high, 4) if is_long else None,
            "mc_low": round(mc_low, 4) if not is_long else None,
            "morning_high": round(float(morning_high[signal_pos]), 4)
                            if not is_long else None,
            "morning_low": round(float(morning_low[signal_pos]), 4)
                           if is_long else None,
            "signal_time": day_df["bar_start"].iloc[signal_pos].strftime("%H:%M"),
            "entry_time": day_df["bar_start"].iloc[entry_pos].strftime("%H:%M"),
            "entry_spot": round(entry_price, 2),
            "stop_spot": round(stop, 2),
            "risk_pts": round(risk, 2),
            "exit_time": exit_time.strftime("%H:%M"),
            "exit_spot": round(exit_price, 2),
            "exit_reason": exit_reason,
            "move_pts": round(move, 2),
            "r_multiple": round(r_multiple, 4),
            "mfe_pts": round(mfe, 2),
            "mae_pts": round(mae, 2),
        })

    return results


def summarize(results: list[dict], label: str = "") -> None:
    if not results:
        print(f"  {label}: NO TRADES")
        return
    rs = [x["r_multiple"] for x in results]
    wins = [x for x in results if x["r_multiple"] > 0]
    losses = [x for x in results if x["r_multiple"] < 0]
    stops = [x for x in results if x["exit_reason"] == "STOP"]
    eods = [x for x in results if x["exit_reason"] == "EOD"]

    total_r = sum(rs)
    avg_r = np.mean(rs)
    win_rate = len(wins) / len(results) * 100
    pf = (sum(x["r_multiple"] for x in wins) /
          abs(sum(x["r_multiple"] for x in losses))) if losses else float("inf")
    max_dd = _max_drawdown(rs)

    print(f"  {label}:")
    print(f"    Trades: {len(results)}  |  Wins: {len(wins)} ({win_rate:.1f}%)  "
          f"Losses: {len(losses)}  |  Stops: {len(stops)}  EOD: {len(eods)}")
    print(f"    Sum R: {total_r:+.2f}  |  Avg R: {avg_r:+.3f}  |  PF: {pf:.2f}")
    print(f"    Max DD (R): {max_dd:+.2f}  |  Best R: {max(rs):+.2f}  "
          f"Worst R: {min(rs):+.2f}")
    print(f"    Sum pts: {sum(x['move_pts'] for x in results):+.2f}  "
          f"Avg pts: {np.mean([x['move_pts'] for x in results]):+.2f}")


def _max_drawdown(rs: list[float]) -> float:
    peak = 0.0
    max_dd = 0.0
    cum = 0.0
    for x in rs:
        cum += x
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
    return max_dd


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Offline backtest: failed-gap -> mother-bar SHORT or "
                    "failed-gap-down fade LONG (paper-only)")
    ap.add_argument("--index", choices=["NIFTY", "BANKNIFTY"], default="NIFTY")
    ap.add_argument("--direction", choices=["short", "long"], default="short")
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument("--gap-min", type=float, default=None)
    ap.add_argument("--cutoff", type=str, default=None)
    ap.add_argument("--buffer", type=float, default=0.0,
                    help="stop buffer as %% of morning extreme added/subtracted")
    args = ap.parse_args()
    direction = args.direction
    label = "FAILED-GAP SHORT" if direction == "short" else \
        "FAILED-GAP-DOWN FADE LONG"

    start = date.fromisoformat(args.start) if args.start else None
    end = date.fromisoformat(args.end) if args.end else None

    if args.gap_min is not None:
        df = load_15m(args.index, start, end)
        print(f"\n{'='*70}")
        print(f"{label} BACKTEST: {args.index}")
        lt = dtime(13, 0)
        if args.cutoff:
            hh, mm = args.cutoff.split(":")
            lt = dtime(int(hh), int(mm))
        print(f"  gap>={args.gap_min}% | cutoff {lt.strftime('%H:%M')} | "
              f"buffer {args.buffer}%")
        print(f"  Data: {df['bar_start'].min()} to {df['bar_start'].max()}  "
              f"({df['bar_start'].dt.date.nunique()} trading days)")
        print(f"{'='*70}")
        res = backtest_failed_gap(df, args.index,
                                  gap_min_pct=args.gap_min,
                                  last_signal_time=lt,
                                  stop_buffer_pct=args.buffer,
                                  direction=direction)
        summarize(res, "single run")
        if res:
            suffix = f"_{direction}" if direction != "short" else ""
            out = Path(f"backtest_failed_gap_{args.index}{suffix}_"
                       f"{args.gap_min}_{lt.strftime('%H%M')}.csv")
            pd.DataFrame(res).to_csv(out, index=False)
            print(f"\n  Detailed trade log written to {out}")
    else:
        df = load_15m(args.index, start, end)
        print(f"\n{'='*70}")
        print(f"{label} PARAMETER SWEEP: {args.index}")
        print(f"  Data: {df['bar_start'].min()} to {df['bar_start'].max()}  "
              f"({df['bar_start'].dt.date.nunique()} trading days)")
        print(f"{'='*70}")

        print("\n--- BASELINE (gap>=0.10%, cutoff 13:00) ---")
        res = backtest_failed_gap(df, args.index,
                                  gap_min_pct=0.10, last_signal_time=dtime(13, 0),
                                  direction=direction)
        summarize(res, "baseline")

        print("\n--- GAP THRESHOLD SWEEP ---")
        for g in [0.05, 0.10, 0.15, 0.20]:
            res = backtest_failed_gap(df, args.index,
                                      gap_min_pct=g, last_signal_time=dtime(13, 0),
                                      direction=direction)
            summarize(res, f">= {g:.2f}%")

        print("\n--- ENTRY CUTOFF SWEEP ---")
        for lt in [dtime(13, 0), dtime(14, 0)]:
            res = backtest_failed_gap(df, args.index,
                                      gap_min_pct=0.10, last_signal_time=lt,
                                      direction=direction)
            summarize(res, f"cutoff {lt.strftime('%H:%M')}")

        print("\n--- STOP BUFFER SWEEP ---")
        for buf in [0.0, 0.1, 0.2]:
            res = backtest_failed_gap(df, args.index,
                                      gap_min_pct=0.10,
                                      last_signal_time=dtime(13, 0),
                                      stop_buffer_pct=buf,
                                      direction=direction)
            summarize(res, f"buffer {buf}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
