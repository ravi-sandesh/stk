#!/usr/bin/env python3
"""
Backtest global-index weight schemes against actual Nifty next-day returns.

Downloads global index daily closes via yfinance, aligns with Nifty daily
closes (from cached 15m data), and tests multiple weight schemes to see which
best predicts the next day's Nifty return.

Usage:
    python backtest_global_weights.py
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
CACHE_DIR = Path(".cache/breadth_2y")
NIFTY_15M = CACHE_DIR / "idx_NSEI_056895ebcd.csv"

# Global index tickers (yfinance) - same as the bot's GLOBAL_INDEX_TICKERS
GLOBAL_TICKERS = {
    "^GSPC": "S&P 500",
    "^IXIC": "Nasdaq",
    "^DJI": "Dow Jones",
    "^N225": "Nikkei 225",
    "^HSI": "Hang Seng",
    "^FTSE": "FTSE 100",
    "^GDAXI": "DAX",
    "CL=F": "Crude Oil",
    "INR=X": "USD / INR",
}

# Candidate weight schemes to test (keys are display names matching
# global_daily columns)
WEIGHT_SCHEMES = {
    "equal": {name: 1.0 / len(GLOBAL_TICKERS) for name in GLOBAL_TICKERS.values()},
    "current_bot": {
        "S&P 500": 0.25,
        "Nasdaq": 0.20,
        "Dow Jones": 0.15,
        "Nikkei 225": 0.15,
        "Hang Seng": 0.10,
        "FTSE 100": 0.05,
        "DAX": 0.05,
        "Crude Oil": -0.05,
        "USD / INR": -0.05,
    },
    "sp_only": {"S&P 500": 1.0},
    "us_only": {
        "S&P 500": 0.40,
        "Nasdaq": 0.30,
        "Dow Jones": 0.30,
    },
    "asia_only": {
        "Nikkei 225": 0.40,
        "Hang Seng": 0.30,
    },
    "negative_oil_fx": {
        "S&P 500": 0.30,
        "Nasdaq": 0.25,
        "Dow Jones": 0.15,
        "Nikkei 225": 0.15,
        "Hang Seng": 0.05,
        "FTSE 100": 0.05,
        "DAX": 0.05,
        "Crude Oil": -0.10,
        "USD / INR": -0.10,
    },
    "no_oil_fx": {
        "S&P 500": 0.28,
        "Nasdaq": 0.22,
        "Dow Jones": 0.17,
        "Nikkei 225": 0.17,
        "Hang Seng": 0.08,
        "FTSE 100": 0.04,
        "DAX": 0.04,
    },
}


def load_nifty_daily() -> pd.Series:
    """Load Nifty 15m data from cache and resample to daily close."""
    df = pd.read_csv(NIFTY_15M, parse_dates=["Datetime"])
    df = df.sort_values("Datetime")
    df["date"] = df["Datetime"].dt.date
    daily = df.groupby("date")["Close"].last()
    daily.index = pd.to_datetime(daily.index)
    return daily


def download_global_daily() -> pd.DataFrame:
    """Download daily closes for all global tickers."""
    frames: dict[str, pd.Series] = {}
    for ticker, name in GLOBAL_TICKERS.items():
        try:
            hist = yf.Ticker(ticker).history(period="2y", interval="1d")
            if hist is None or hist.empty:
                logging.warning("No data for %s (%s)", ticker, name)
                continue
            closes = hist["Close"].dropna()
            closes.index = closes.index.tz_convert("UTC").tz_convert(IST).tz_localize(None)
            closes.index = closes.index.date
            frames[name] = closes
            logging.info("Downloaded %s (%s): %d days", name, ticker, len(closes))
        except Exception as exc:
            logging.warning("Failed to download %s (%s): %s", ticker, name, exc)
    if not frames:
        return pd.DataFrame()
    df = pd.DataFrame(frames)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def align_and_test(nifty_daily: pd.Series, global_daily: pd.DataFrame):
    """Align global data with Nifty and test weight schemes."""
    # Nifty next-day return
    nifty_ret = nifty_daily.pct_change().shift(-1)  # next day's return
    nifty_ret.name = "nifty_next_ret"

    # Global index daily returns (same day)
    global_ret = global_daily.pct_change()

    # Join on date
    merged = pd.concat([nifty_ret, global_ret], axis=1, join="inner").dropna()
    logging.info("Aligned %d trading days with both Nifty and global data", len(merged))

    if merged.empty:
        logging.error("No overlapping data - cannot test")
        return

    results = []
    for scheme_name, weights in WEIGHT_SCHEMES.items():
        # Build weighted global move for each day
        w_series = pd.Series(weights)
        # Only use tickers present in the data
        available = [name for name in w_series.index if name in merged.columns]
        if not available:
            logging.warning("No available tickers for scheme %s", scheme_name)
            continue
        w_avail = w_series[available]
        w_norm = w_avail / w_avail.abs().sum()  # normalize by abs sum
        weighted_move = (merged[available] * w_norm).sum(axis=1)

        # Correlation with Nifty next-day return
        corr = merged["nifty_next_ret"].corr(weighted_move)

        # Also test: sign accuracy (does weighted move predict direction?)
        sign_acc = ((weighted_move > 0) == (merged["nifty_next_ret"] > 0)).mean()

        # IC (information coefficient) - rank correlation
        ic = merged["nifty_next_ret"].rank().corr(weighted_move.rank())

        results.append({
            "scheme": scheme_name,
            "correlation": round(corr, 4),
            "rank_ic": round(ic, 4),
            "sign_accuracy": round(sign_acc, 4),
            "n_days": len(merged),
        })
        logging.info(
            "Scheme %-12s corr=%+.4f  rankIC=%+.4f  sign_acc=%.4f  weights=%s",
            scheme_name, corr, ic, sign_acc,
            {k: round(v, 2) for k, v in weights.items()},
        )

    results_df = pd.DataFrame(results).sort_values("correlation", ascending=False)
    print("\n=== Global-index weight scheme comparison ===\n")
    print(results_df.to_string(index=False))
    print("\nBest scheme by correlation:", results_df.iloc[0]["scheme"])

    # Save results
    results_df.to_csv("global_weight_backtest_results.csv", index=False)
    logging.info("Results saved to global_weight_backtest_results.csv")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")

    print("Loading Nifty daily data from cache...")
    nifty_daily = load_nifty_daily()
    print(f"  Nifty daily: {len(nifty_daily)} days, {nifty_daily.index.min().date()} to {nifty_daily.index.max().date()}")

    print("\nDownloading global index daily data via yfinance...")
    global_daily = download_global_daily()
    if global_daily.empty:
        print("ERROR: No global data downloaded. Cannot proceed.")
        return

    print(f"\nGlobal daily data: {len(global_daily)} days, {global_daily.index.min().date()} to {global_daily.index.max().date()}")
    print(f"  Columns: {list(global_daily.columns)}")

    print("\nAligning and testing weight schemes...")
    align_and_test(nifty_daily, global_daily)


if __name__ == "__main__":
    main()
