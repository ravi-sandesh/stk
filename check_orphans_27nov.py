"""Mark the two positions orphaned by the 15:08 runtime-limit kill.

The paper bot squares off at 15:25 using LTP. Fetch the actual 15:25 minute
candle for each symbol so the missed P&L is measured, not estimated.
"""
import os
import sys

from kiteconnect import KiteConnect

BASE = os.path.dirname(os.path.abspath(__file__))


def load_env(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


load_env(os.path.join(BASE, ".env"))

api_key = os.environ["KITE_API_KEY"]
token = os.environ["KITE_ACCESS_TOKEN"]
kite = KiteConnect(api_key=api_key)
kite.set_access_token(token)

ORPHANS = [
    # symbol, entry premium, lots, lot size
    ("BANKNIFTY26DEC63200PE", 1235.00, 1, 30),
    ("NIFTY26D0125650PE", 156.65, 4, 65),
]

instruments = kite.instruments("NFO")
by_symbol = {i["tradingsymbol"]: i for i in instruments}


def friction(lots, lot_size, entry, exit_px):
    qty = lots * lot_size
    buy = qty * entry
    sell = qty * exit_px
    total = buy + sell
    brokerage = 40.0
    stt = sell * 0.00125
    txn = total * 0.0005
    stamp = buy * 0.00003
    sebi = total * 0.000001
    gst = 0.18 * (brokerage + txn + sebi)
    return brokerage + stt + txn + stamp + sebi + gst


from datetime import datetime, timedelta

day = datetime(2026, 11, 27)
for symbol, entry, lots, lot_size in ORPHANS:
    inst = by_symbol.get(symbol)
    if inst is None:
        print(f"{symbol}: NOT FOUND in instrument master")
        continue
    tok = inst["instrument_token"]
    candles = kite.historical_data(tok, day + timedelta(hours=15, minutes=10),
                                   day + timedelta(hours=15, minutes=30), "minute")
    if not candles:
        print(f"{symbol}: no candles")
        continue
    print(f"\n{symbol} token={tok} entry=Rs.{entry:.2f} lots={lots} lot_size={lot_size}")
    for c in candles:
        print("   ", c["date"].strftime("%H:%M"), f"O {c['open']:.2f} H {c['high']:.2f} "
              f"L {c['low']:.2f} C {c['close']:.2f}")
    last = candles[-1]["close"]
    # square-off uses the 15:25 LTP -> close of the 15:25 minute candle
    so = next((c["close"] for c in candles if c["date"].strftime("%H:%M") == "15:25"), last)
    qty = lots * lot_size
    gross = (so - entry) * qty
    fees = friction(lots, lot_size, entry, so)
    print(f"    square-off (15:25) Rs.{so:.2f} | gross Rs.{gross:,.2f} | "
          f"fees Rs.{fees:,.2f} | net Rs.{gross - fees:,.2f}")
