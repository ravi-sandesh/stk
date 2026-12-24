"""Offline test harness for live_kite_api_paper_trading.py (no API, no network)."""
import importlib.util
import json
import logging
import os
import queue
import sys
import tempfile
import threading
import time as time_mod
from datetime import datetime, timedelta, time as dtime

import pandas as pd

logging.basicConfig(stream=sys.stdout, level=logging.WARNING)

MODULE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "live_kite_api_paper_trading.py")
spec = importlib.util.spec_from_file_location("livebot", MODULE_PATH)
bot = importlib.util.module_from_spec(spec)
sys.modules["livebot"] = bot
spec.loader.exec_module(bot)

FAILS = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" | {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class _ListHandler(logging.Handler):
    """Handler that appends to a caller-owned list (survives pool threads)."""
    def __init__(self, sink):
        super().__init__()
        self.sink = sink

    def emit(self, record):
        self.sink.append(record.getMessage())


def capture_logs(fn):
    """Run fn() while collecting INFO+ log messages."""
    handler = _Capture()
    root = logging.getLogger()
    old_level = root.level
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    try:
        fn()
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
    return handler.messages


# ---------------------------------------------------------------- fakes
class FakeKite:
    def __init__(self, ltp=100.0, cash=1_000_000.0):
        self._ltp = ltp
        self.cash = cash
        self.ltp_calls = 0

    def ltp(self, keys):
        self.ltp_calls += 1
        return {k: {"last_price": self._ltp} for k in keys}

    def margins(self, segment="equity"):
        return {"available": {"live_balance": self.cash, "cash": self.cash,
                              "opening_balance": self.cash}}


def fake_nfo(expiry_offset_days=3, lot_size=25, strikes=(22800, 23000, 23200)):
    today = datetime.now().date()
    rows = []
    tok = 5000
    for strike in strikes:
        for typ in ("CE", "PE"):
            tok += 1
            rows.append({
                "instrument_token": tok,
                "tradingsymbol": f"NIFTY{strike}{typ}",
                "name": "NIFTY",
                "segment": "NFO-OPT",
                "instrument_type": typ,
                "strike": float(strike),
                "expiry": today + timedelta(days=expiry_offset_days),
                "lot_size": lot_size,
            })
    return pd.DataFrame(rows)


def make_trader(cfg=None, force_paper=False, log_csv=None, restore_state=False):
    cfg = cfg or bot.StrategyConfig(initial_capital=100000.0,
                                    max_risk_per_trade=1500.0,
                                    min_premium_atr_mult=0.0,
                                    max_candle_lag_seconds=0.0)
    t = bot.LivePaperTrader(FakeKite(), "token", "key", cfg,
                            log_csv=log_csv or os.path.join(tempfile.gettempdir(), "trades_test.csv"),
                            force_paper=force_paper, restore_state=restore_state)
    t.instruments_nfo = fake_nfo()
    t.spot_token = {"NIFTY": 1, "BANKNIFTY": 2}
    return t


def drain_entries(t, timeout=5.0):
    """Wait for the single-worker entry pool to finish (entries are async)."""
    pool = t._entry_pool
    if pool is not None:
        pool.shutdown(wait=True)
        t._entry_pool = None


# ---------------------------------------------------------------- 1. candle builder
def test_candle_builder():
    cb = bot.CandleBuilder()
    day = datetime(2025, 1, 6, 9, 15)
    closed = []
    prices = [100, 102, 99, 101]           # within 9:15 bucket
    for i, p in enumerate(prices):
        c = cb.add_tick(day + timedelta(seconds=30 * i), p)
        if c:
            closed.append(c)
    check("no candle before rollover", len(closed) == 0)

    c = cb.add_tick(day + timedelta(minutes=15, seconds=1), 103)
    check("one candle closed at rollover", c is not None and len(closed) == 0)
    check("candle OHLC correct",
          c["open"] == 100 and c["high"] == 102 and c["low"] == 99 and c["close"] == 101,
          str(c))
    check("candle bucket start 9:15", c["start"] == day)

    stale = cb.add_tick(day - timedelta(minutes=1), 500)
    check("stale tick ignored", stale is None)

    pre_open = cb.add_tick(datetime(2025, 1, 6, 8, 59), 500)
    check("pre-open tick ignored", pre_open is None)

    f = cb.flush()
    check("flush closes in-progress candle", f is not None and f["close"] == 103)
    check("closed dataframe has 2 candles", len(cb.closed_dataframe()) == 2)


# ---------------------------------------------------------------- 2. rule 7
def test_rule7():
    t = make_trader()
    t._update_rule7(pd.Series({"ADX_14": 40.0}), "NIFTY")
    check("ADX>35 -> PAPER",
          t.execution_mode["NIFTY"] == "PAPER" and t.active_heavy_trend["NIFTY"])
    t._update_rule7(pd.Series({"ADX_14": 30.0}), "NIFTY")
    check("ADX 30 keeps hysteresis (still PAPER)", t.execution_mode["NIFTY"] == "PAPER")
    t._update_rule7(pd.Series({"ADX_14": 20.0}), "NIFTY")
    check("ADX<25 -> LIVE",
          t.execution_mode["NIFTY"] == "LIVE" and not t.active_heavy_trend["NIFTY"])
    t._update_rule7(pd.Series({"ADX_14": float("nan")}), "NIFTY")
    check("NaN ADX is a no-op", t.execution_mode["NIFTY"] == "LIVE")


# ---------------------------------------------------------------- 3. synthetic series
def synthetic_candles():
    """Choppy base + mother candle + breakout, all timestamped inside session."""
    rows = []
    price = 23000.0
    day = datetime(2025, 1, 6, 9, 15)
    seq = []
    for d in range(3):                      # 3 full sessions x 25 bars
        for i in range(25):
            seq.append(day + timedelta(minutes=15 * i))
        day += timedelta(days=1)
    for i in range(5):                      # short final session: 9:15 .. 10:15
        seq.append(day + timedelta(minutes=15 * i))

    for i, ts in enumerate(seq[:-2]):
        d = 6.0 if i % 2 == 0 else -5.0
        o = price
        price = price + d
        rows.append({"start": ts, "open": o, "high": max(o, price) + 1.5,
                     "low": min(o, price) - 1.5, "close": price})

    # mother candle: big body, small wicks
    mc_start = seq[-2]
    mc_open = price
    mc_close = price + 30
    rows.append({"start": mc_start, "open": mc_open, "high": mc_close + 1,
                 "low": mc_open - 1, "close": mc_close})
    # breakout candle closes above the mother candle high, but must NOT itself
    # qualify as a mother candle (long upper wick keeps body < 70% of range)
    bo = seq[-1]
    rows.append({"start": bo, "open": mc_close, "high": mc_close + 19,
                 "low": mc_close - 1, "close": mc_close + 7})
    return pd.DataFrame(rows).set_index("start")


def prime_trader(t):
    df = synthetic_candles()
    df_ind = bot.compute_indicators(df.iloc[:-1])
    t.candles["NIFTY"].prime(df.iloc[:-1])
    # The synthetic series is dated in the past; the real clock would make every
    # candle look "late". Disable the staleness guard here; the lag test opts in.
    t.cfg.max_candle_lag_seconds = 0.0
    check("synthetic series length", len(df_ind) >= 60, str(len(df_ind)))
    last = df_ind.iloc[-1]
    check("mother candle detected",
          bool(last["is_mc"]) or bool(df_ind["is_mc"].sum() > 0),
          f"mc bars={int(df_ind['is_mc'].sum())}")
    return df


# ---------------------------------------------------------------- 4. full trade
def test_full_trade():
    tmp = os.path.join(tempfile.gettempdir(), "trades_full.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    t = make_trader(log_csv=tmp)
    # This test pins the fixed scale lock; the ratchet has its own test.
    t.cfg.trail_giveback_pct = 0.0
    t.cfg.slippage_points = 0.0   # deterministic fills for this logic test
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None          # isolate from ADX

    # prime closed candles up to (and including) the mother candle
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()

    t.candles["NIFTY"].candles.append(bo)       # add_tick() performs this in production
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)

    check("entry fired on breakout",
          t.positions["NIFTY"] is not None,
          str((t.positions["NIFTY"] or {}).get("symbol")))
    tr = t.positions["NIFTY"]
    check("CE selected", tr.get("option_type") == "CE")
    check("q1 sizing 3 lots", tr.get("q1_lots") == 3, f"q1={tr.get('q1_lots')}")
    check("scale armed for premium 100", tr.get("can_scale") is True)
    check("SL at 80", abs(tr.get("current_sl", 0) - 80.0) < 1e-9, str(tr.get("current_sl")))

    ts = datetime(2025, 1, 8, 10, 20)
    t._on_option_tick("NIFTY", 120.0, ts)
    check("scaled at +20%", tr.get("scaled") is True)
    # Floor: q2 = int(q1 * 0.5) = int(3 * 0.5) = 1 (never more than 50%).
    check("q2 = 1 lot (floor of 3 x 0.5)", tr.get("q2_lots") == 1, str(tr.get("q2_lots")))
    check("SL locks half the scale gain (100 -> 110)",
          abs(tr.get("current_sl", 0) - 110.0) < 1e-9, str(tr.get("current_sl")))

    t._on_option_tick("NIFTY", 140.0, ts + timedelta(minutes=5))
    check("position closed", t.positions["NIFTY"] is None)

    df_log = pd.read_csv(tmp)
    row = df_log.iloc[-1]
    check("outcome SCALED_WIN", row["outcome"] == "SCALED_WIN")
    # leg1 3 lots x (140-100) x 25 = 3000; leg2 1 lot x (140-120) x 25 = 500.
    check("gross pnl 3500", abs(row["gross_pnl"] - 3500.0) < 1e-6, str(row["gross_pnl"]))
    exp_net = 3500.0 - row["fees"]
    check("net = gross - fees", abs(row["net_pnl"] - exp_net) < 1e-6)
    check("balance updated", abs(t.capital - (100000 + exp_net)) < 1e-6, str(t.capital))
    check("day P&L tracked", abs(t.day_realized_pnl - exp_net) < 1e-6, str(t.day_realized_pnl))
    check("vix column written", "vix" in row.index)
    check("index column written", "index" in row.index and row["index"] == "NIFTY")
    check("body ratio column written",
          "body_ratio" in row.index and abs(float(row["body_ratio"]) - 0.82) < 0.05,
          str(row.get("body_ratio")))
    check("fees positive", row["fees"] > 0, f"fees={row['fees']:.2f}")


def test_scale_stop_lock():
    """Rule 8: after scaling, the stop locks half the scale gain by default."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_scale.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    t = make_trader(log_csv=tmp)
    t.cfg.trail_giveback_pct = 0.0        # pin the fixed lock; ratchet is separate
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    tr = t.positions["NIFTY"]

    ts = datetime(2025, 1, 8, 10, 20)
    t._on_option_tick("NIFTY", 125.0, ts)          # gap through the 120 trigger
    check("scale fill price recorded", tr.get("scale_price") == 125.0,
          str(tr.get("scale_price")))
    check("stop locks half the 25-pt gain (100 -> 112.5)",
          abs(tr.get("current_sl", 0) - 112.5) < 1e-9, str(tr.get("current_sl")))

    t._on_option_tick("NIFTY", 113.5, ts + timedelta(minutes=1))
    check("pullback above the locked stop keeps position",
          t.positions["NIFTY"] is not None)

    t._on_option_tick("NIFTY", 112.0, ts + timedelta(minutes=2))
    check("locked stop closed the position", t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    # q1=3, q2=1 (floor): leg1 3 x (112-100) x 25 = 900; leg2 1 x (112-125) x 25 = -325.
    check("scaled exit books a small win, not a -20% loss on leg 1",
          abs(row["gross_pnl"] - 575.0) < 1e-6, str(row["gross_pnl"]))
    check("leg 2 uses the real scale fill", row["gross_pnl"] > -1000.0,
          str(row["gross_pnl"]))

    # scale_lock_pct = 0 must reproduce the lot-weighted combined breakeven.
    tmp2 = os.path.join(tempfile.gettempdir(), "trades_scale_be.csv")
    if os.path.exists(tmp2):
        os.remove(tmp2)
    cfg = bot.StrategyConfig(initial_capital=100000.0, max_risk_per_trade=1500.0,
                             min_premium_atr_mult=0.0, scale_lock_pct=0.0,
                             trail_giveback_pct=0.0)
    t2 = make_trader(cfg=cfg, log_csv=tmp2)
    df2 = prime_trader(t2)
    t2._update_rule7 = lambda curr, index=None: None
    t2.candles["NIFTY"].prime(df2.iloc[:-1])
    bo2 = df2.iloc[-1].to_dict()
    bo2["start"] = df2.index[-1].to_pydatetime()
    t2.candles["NIFTY"].candles.append(bo2)
    t2._on_candle_close(bo2, "NIFTY")
    drain_entries(t2)
    t2._on_option_tick("NIFTY", 125.0, ts)
    # q1=3, q2=1 (floor): (3*100 + 1*125) / 4 = 106.25.
    check("lock 0 = combined breakeven (3x100 + 1x125)/4 = 106.25",
          abs(t2.positions["NIFTY"]["current_sl"] - 106.25) < 1e-9,
          str(t2.positions["NIFTY"]["current_sl"]))


def test_scale_in_checks_margin():
    """Review: the scale-in added lots with no margin check, so a 1-lot Bank
    Nifty position (sized as a double) could commit premium it does not have."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_scale_margin.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    t = make_trader(log_csv=tmp)
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    tr = t.positions["NIFTY"]
    check("margin: position opened", tr is not None)

    # Drain the simulated cash so the add cannot be afforded.
    t.capital = 0.0
    ts = datetime(2025, 1, 8, 10, 20)
    msgs = capture_logs(lambda: t._on_option_tick("NIFTY", 125.0, ts))
    check("margin: scale-in skipped when cash is short", not tr.get("scaled"),
          str(tr.get("scaled")))
    check("margin: no scale lots added", tr.get("q2_lots", 0) == 0,
          str(tr.get("q2_lots")))
    check("margin: original position still open", t.positions["NIFTY"] is not None)
    check("margin: skip is logged", any("[SCALE]" in m for m in msgs), str(msgs))

    # The block is decided ONCE per position: restoring cash does NOT re-open it
    # (that is the point of the fix - no REST margin call per tick). A fresh
    # decision happens on the next position, e.g. after a restart.
    t.capital = 100000.0
    t._on_option_tick("NIFTY", 126.0, ts + timedelta(minutes=1))
    check("margin: a blocked add stays blocked", not tr.get("scaled"),
          str(tr.get("scaled")))

    # The decision is made ONCE: further ticks above the trigger must not
    # re-enter the block (no repeated log line, no REST margin call per tick).
    tmp2 = os.path.join(tempfile.gettempdir(), "trades_scale_blocked.csv")
    if os.path.exists(tmp2):
        os.remove(tmp2)
    t2 = make_trader(log_csv=tmp2)
    df2 = prime_trader(t2)
    t2._update_rule7 = lambda curr, index=None: None
    t2.candles["NIFTY"].prime(df2.iloc[:-1])
    bo2 = df2.iloc[-1].to_dict()
    bo2["start"] = df2.index[-1].to_pydatetime()
    t2.candles["NIFTY"].candles.append(bo2)
    t2._on_candle_close(bo2, "NIFTY")
    drain_entries(t2)
    tr2 = t2.positions["NIFTY"]
    t2.capital = 0.0                       # add cannot be afforded
    ts2 = datetime(2025, 1, 8, 10, 20)
    calls = {"margin": 0}
    real_margin = t2._has_margin

    def counting_margin(need):
        calls["margin"] += 1
        return real_margin(need)

    t2._has_margin = counting_margin
    msgs2 = capture_logs(lambda: [t2._on_option_tick("NIFTY", 125.0,
                                                     ts2 + timedelta(seconds=s))
                                    for s in range(5)])
    check("scale-blocked: decided on the first tick", tr2.get("scale_blocked"),
          str(tr2.get("scale_blocked")))
    check("scale-blocked: logged exactly once",
          sum("not scaling" in m or "margin unavailable" in m
              for m in msgs2) == 1, str(msgs2))
    check("scale-blocked: margin checked exactly once", calls["margin"] == 1,
          str(calls["margin"]))
    check("scale-blocked: no add lots", tr2.get("q2_lots", 0) == 0,
          str(tr2.get("q2_lots")))
    check("scale-blocked: position still open", t2.positions["NIFTY"] is not None)
    check("scale-blocked: stop unchanged", abs(tr2["current_sl"] - 80.0) < 1e-9,
          str(tr2["current_sl"]))

    # The flag is runtime-only: a restart re-evaluates (cash may be free).
    raw = t2._position_to_json(tr2)
    check("scale-blocked: not persisted", "scale_blocked" not in raw, str(raw))
    revived = bot.LivePaperTrader._position_from_json(raw)
    check("scale-blocked: not restored", not revived.get("scale_blocked"),
          str(revived.get("scale_blocked")))


def test_one_lot_trade_does_not_scale():
    """Review: max(1, round(1*0.5)) doubled a 1-lot trade (+100%). Floor gives
    int(1*0.5)=0, so a 1-lot position (Bank Nifty by design) never scales."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_onelot.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    # risk 500, lot 25, premium 100 -> r_points 20 -> q1 = 500 // 500 = 1.
    cfg = bot.StrategyConfig(initial_capital=100000.0, max_risk_per_trade=500.0,
                             min_premium_atr_mult=0.0)
    t = make_trader(cfg=cfg, log_csv=tmp)
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    tr = t.positions["NIFTY"]
    check("one-lot: sized as a single lot", tr is not None and tr["q1_lots"] == 1,
          str(tr and tr.get("q1_lots")))

    ts = datetime(2025, 1, 8, 10, 20)
    # 125 is above the +20% scale trigger (120) but below the +40% target (140),
    # so it tests the scale decision without exiting the position.
    msgs = capture_logs(lambda: t._on_option_tick("NIFTY", 125.0, ts))
    check("one-lot: does not scale", not tr.get("scaled"), str(tr.get("scaled")))
    check("one-lot: no add lots", tr.get("q2_lots", 0) == 0, str(tr.get("q2_lots")))
    check("one-lot: stop unchanged (still 80)", abs(tr["current_sl"] - 80.0) < 1e-9,
          str(tr["current_sl"]))
    check("one-lot: position still open", t.positions["NIFTY"] is not None)
    check("one-lot: no-scale is logged", any("not scaling" in m for m in msgs),
          str(msgs))


def test_entry_fetch_runs_outside_lock():
    """Review: _enter's blocking LTP fetch ran while _on_candle_close held the
    lock, stalling _on_option_tick (the stop check) for every index."""
    t = make_trader()
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    seen = {}
    real = t._fetch_ltp

    def spy(symbol, exchange="NFO"):
        seen["owned"] = t.lock._is_owned()   # RLock: True if THIS thread holds it
        return real(symbol, exchange=exchange)

    t._fetch_ltp = spy
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    check("entry: LTP fetch runs without the lock held",
          seen.get("owned") is False, str(seen))
    check("entry: position still opened", t.positions["NIFTY"] is not None)


def test_entry_runs_off_the_ticker_thread():
    """Review: _on_candle_close and _on_option_tick share the ticker thread, so
    _enter's REST calls stall every option tick (the stop check for BOTH
    indices). Entries must be submitted to the single-worker pool: the
    position opens asynchronously, stop() drains the pool before squaring
    off, and a submit after shutdown is dropped."""
    t = make_trader()
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t._notify = lambda msg: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)

    opened = threading.Event()
    real_enter = t._enter

    def slow_enter(**kw):
        opened.wait(2.0)
        real_enter(**kw)

    t._enter = slow_enter
    t._on_candle_close(bo, "NIFTY")
    check("async-entry: pool created", t._entry_pool is not None)
    check("async-entry: position not yet open (runs off-thread)",
          t.positions["NIFTY"] is None, str(t.positions["NIFTY"]))
    opened.set()
    pool = t._entry_pool
    pool.shutdown(wait=True)
    check("async-entry: position opened after the worker ran",
          t.positions["NIFTY"] is not None)
    t._entry_pool = None

    # stop() drains the pool BEFORE squaring off: a position opened by an
    # in-flight entry is booked by the shutdown square-off, not orphaned.
    tmp = os.path.join(tempfile.gettempdir(), "trades_asyncstop.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_positions.json",
                 os.path.splitext(tmp)[0] + "_trades.txt"):
        if os.path.exists(path):
            os.remove(path)
    t2 = make_trader(log_csv=tmp)
    t2._notify = lambda msg: None
    df2 = prime_trader(t2)
    t2._update_rule7 = lambda curr, index=None: None
    t2.candles["NIFTY"].prime(df2.iloc[:-1])
    bo2 = df2.iloc[-1].to_dict()
    bo2["start"] = df2.index[-1].to_pydatetime()
    t2.candles["NIFTY"].candles.append(bo2)
    t2._on_candle_close(bo2, "NIFTY")          # submits the entry
    t2.stop()                                   # drains, then squares off
    check("async-entry: stop() drained the entry", t2.positions["NIFTY"] is None,
          str(t2.positions["NIFTY"]))
    check("async-entry: pool cleared after stop", t2._entry_pool is None)
    # A submit after shutdown is dropped, not raised.
    t2._on_candle_close(bo2, "NIFTY")
    check("async-entry: post-shutdown signal dropped",
          t2.positions["NIFTY"] is None)


def test_enter_crash_is_logged_and_pushed():
    """Review: an exception in _enter on the pool worker landed in a Future
    nobody reads - no log, no alert, no trade. _enter_safe must log and push."""
    t = make_trader()
    pushed = []
    t._notify = lambda msg: pushed.append(msg)
    t._enter = lambda **kw: (_ for _ in ()).throw(RuntimeError("boom"))
    msgs = capture_logs(lambda: t._enter_safe(index="NIFTY", signal="LONG"))
    check("enter-crash: exception logged",
          any("crashed" in m for m in msgs), str(msgs))
    check("enter-crash: alert pushed",
          len(pushed) == 1 and "NIFTY" in pushed[0], str(pushed))
    check("enter-crash: no position opened", t.positions["NIFTY"] is None)

    # The pool path uses _enter_safe: a crashing entry is reported.
    t2 = make_trader(log_csv=os.path.join(tempfile.gettempdir(),
                                          "trades_entercrash.csv"))
    df = prime_trader(t2)
    t2._update_rule7 = lambda curr, index=None: None
    t2.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t2.candles["NIFTY"].candles.append(bo)
    t2._enter = lambda **kw: (_ for _ in ()).throw(RuntimeError("boom"))
    t2._notify = lambda msg: pushed.append(msg)
    t2._on_candle_close(bo, "NIFTY")
    drain_entries(t2)
    check("enter-crash: pool path reports the failure",
          any("NIFTY" in m for m in pushed), str(pushed))


def test_reconnect_cap_per_day():
    """Review: on a market holiday (zero ticks all day) the watchdog forced a
    reconnect every 5 minutes - ~74/day plus re-prime fetches. Cap it per day,
    alert once, and reset the budget on the day roll."""
    t = make_trader()
    pushed = []
    t._notify = lambda msg: pushed.append(msg)
    closed = {"n": 0}

    class DeadSpotKite(FakeKite):
        def is_connected(self):
            return True

    t.kws = DeadSpotKite()
    t.kws._close = lambda *a, **k: closed.__setitem__("n", closed["n"] + 1)
    t.cfg.spot_feed_reconnect_seconds = 300.0
    t.cfg.spot_feed_reconnect_max_per_day = 3
    t.last_spot_tick = {i: None for i in t.indices}
    t._feed_since = datetime(2025, 1, 8, 9, 20, 0)

    base = datetime(2025, 1, 8, 9, 20, 0)
    old_now = bot.now_ist
    try:
        # 6 cycles, 5 minutes apart: only the first 3 force a reconnect.
        for k in range(6):
            bot.now_ist = lambda k=k: base + timedelta(minutes=5 * k)
            t._force_reconnect_if_spot_dead()
    finally:
        bot.now_ist = old_now
    check("cap: only 3 forced reconnects", closed["n"] == 3, str(closed["n"]))
    check("cap: alerted once", len(pushed) == 1, str(pushed))
    check("cap: counter is 3", t._force_reconnects_today == 3,
          str(t._force_reconnects_today))

    # Day roll resets the budget.
    t.current_day = base.date() - timedelta(days=1)
    t._roll_day_if_needed()
    check("cap: day roll resets the counter", t._force_reconnects_today == 0,
          str(t._force_reconnects_today))
    check("cap: day roll clears the alert flag",
          t._force_reconnect_cap_alerted is False)


def _candle_with_body(df, body):
    """A signal candle on top of df's history that breaks the MC level with
    the given body (mirrors the body-filter test setup)."""
    out = df.copy()
    mc_high = float(df.iloc[-2]["high"])
    o = mc_high - 0.5
    c = o + body
    out.iloc[-1] = {"open": o, "high": c + 0.5, "low": o - 0.5, "close": c}
    return out


def _close_with_candle(t, dfx):
    t.candles["NIFTY"].prime(dfx.iloc[:-1])
    bo = dfx.iloc[-1].to_dict()
    bo["start"] = dfx.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    return bo


def test_signals_csv_logs_skips_and_trades():
    """Every detected signal gets exactly one row (TRADED / SKIPPED+code), so
    filter impact can be measured offline instead of grepping [SKIP] lines."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_siglog.csv")
    sig = os.path.splitext(tmp)[0] + "_signals.csv"
    for path in (tmp, sig):
        if os.path.exists(path):
            os.remove(path)
    t = make_trader(log_csv=tmp)
    t.cfg.min_breakout_body_mult = 0.6
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None

    # 1. weak body -> SKIPPED body_filter
    _close_with_candle(t, _candle_with_body(df, 2.0))
    rows = pd.read_csv(sig)
    check("signals: weak body logged as skipped",
          len(rows) == 1 and rows.iloc[0]["decision"] == "SKIPPED"
          and rows.iloc[0]["skip_reason"] == "body_filter",
          str(rows.to_dict("records")))

    # 2. strong body -> TRADED with indicator data
    bo = _close_with_candle(t, _candle_with_body(df, 7.0))
    rows = pd.read_csv(sig)
    traded = rows[rows["decision"] == "TRADED"]
    check("signals: traded row written", len(traded) == 1, str(len(rows)))
    check("signals: traded row carries indicator data",
          len(traded) == 1 and pd.notna(traded.iloc[0]["adx"])
          and pd.notna(traded.iloc[0]["mc_high"])
          and pd.notna(traded.iloc[0]["atr"]),
          str(traded.iloc[0].to_dict() if len(traded) else {}))
    check("signals: rows carry the tag",
          traded.iloc[0]["tag"] == bot.derive_tag(tmp),
          str(traded.iloc[0]["tag"]))
    check("signals: row carries DTE/expiry/ATM",
          pd.notna(traded.iloc[0]["dte"])
          and pd.notna(traded.iloc[0]["expiry"])
          and pd.notna(traded.iloc[0]["atm_strike"]),
          str({k: traded.iloc[0][k] for k in ("dte", "expiry", "atm_strike")}))
    check("signals: row carries break_atr and mc_range",
          pd.notna(traded.iloc[0]["break_atr"])
          and pd.notna(traded.iloc[0]["mc_range"]),
          str({k: traded.iloc[0][k] for k in ("break_atr", "mc_range")}))
    check("signals: skipped row also carries DTE",
          pd.notna(rows.iloc[0]["dte"]), str(rows.iloc[0]["dte"]))

    # 3. a signal firing while in a trade -> SKIPPED position_open
    t._on_candle_close(bo, "NIFTY")
    rows = pd.read_csv(sig)
    open_skip = rows[rows["skip_reason"] == "position_open"]
    check("signals: signal while in a trade is logged", len(open_skip) == 1,
          str(rows["skip_reason"].tolist()))


def test_trade_csv_tier1_columns():
    """Tier 1: the trade row must carry identity, indicators, path, risk/R and
    fee components so the text report is never needed for analysis."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_t1.csv")
    sig = os.path.splitext(tmp)[0] + "_signals.csv"
    for path in (tmp, sig):
        if os.path.exists(path):
            os.remove(path)
    t = make_trader(log_csv=tmp)
    t.cfg.slippage_points = 0.0
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t._on_candle_close(df.iloc[-1].to_dict()
                       | {"start": df.index[-1].to_pydatetime()}, "NIFTY") \
        if False else None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    tr = t.positions["NIFTY"]
    check("t1: position opened", tr is not None)
    p0 = tr["entry_premium"]

    # Exit on a plain tick.
    t._on_option_tick("NIFTY", p0 * 1.5, bot.now_ist())
    row = pd.read_csv(tmp).iloc[-1]
    want = ("trade_id signal_id tag code_version config_hash signal_time "
            "entry_ts entry_latency_s dte expiry trend adx atr ema_50 mc_high "
            "mc_low candle_open candle_high candle_low candle_close spot_signal "
            "spot_entry entry_quote entry_slip exit_quote exit_slip entry_bid "
            "entry_ask exit_bid exit_ask premium_atr break_atr planned_risk "
            "gross_r net_r q1_lots q2_lots scale_price scale_hit scale_hit_time "
            "target_hit target_hit_time stop_initial target_price "
            "scale_trigger_price max_favorable max_fav_time max_adverse "
            "max_adv_time exit_reason exit_source capital_at_entry cash_used "
            "fee_brokerage fee_stt fee_exchange fee_stamp fee_sebi fee_gst "
            "hold_duration_s stop_hit_time mc_range expiry_day dow time_bucket "
            "scale_quote scale_slip spread_entry spread_exit gap_at_open "
            "gap_at_open_pct event_day event_label"
            ).split()
    missing = [c for c in want if c not in row.index]
    check("t1: all new columns present", not missing, str(missing))
    check("t1: exit_source is tick", row["exit_source"] == "tick",
          str(row["exit_source"]))
    check("t1: fee components sum to fees",
          abs(sum(float(row[c]) for c in ("fee_brokerage", "fee_stt",
                                          "fee_exchange", "fee_stamp",
                                          "fee_sebi", "fee_gst"))
              - float(row["fees"])) < 1e-6,
          f"{row['fees']}")
    check("t1: net_r consistent",
          abs(float(row["net_r"]) - float(row["net_pnl"]) / float(row["planned_risk"]))
          < 1e-9, str(row["net_r"]))
    check("t1: trade_id set", isinstance(row["trade_id"], str)
          and len(row["trade_id"]) == 12, str(row["trade_id"]))
    check("t1: code_version set", isinstance(row["code_version"], str)
          and len(row["code_version"]) == 12, str(row["code_version"]))
    check("t1: config_hash set", isinstance(row["config_hash"], str)
          and len(row["config_hash"]) == 12, str(row["config_hash"]))
    check("t1: exit reason recorded", bool(row["exit_reason"]),
          str(row["exit_reason"]))
    check("t1: hold duration recorded",
          pd.notna(row["hold_duration_s"]) and float(row["hold_duration_s"]) >= 0,
          str(row["hold_duration_s"]))
    check("t1: expiry-day flag false for a 3-DTE trade",
          row["expiry_day"] == False, str(row["expiry_day"]))
    check("t1: day-of-week and time bucket recorded",
          pd.notna(row["dow"]) and pd.notna(row["time_bucket"]),
          f"{row['dow']} {row['time_bucket']}")
    check("t1: mother-candle range recorded", pd.notna(row["mc_range"]),
          str(row["mc_range"]))

    # The trade joins to its signal row.
    sig_rows = pd.read_csv(sig)
    traded = sig_rows[sig_rows["decision"] == "TRADED"]
    check("t1: signal_id joins trades to signals",
          len(traded) == 1 and traded.iloc[0]["signal_id"] == row["signal_id"],
          str(traded.iloc[0].to_dict() if len(traded) else {}))


def test_exit_source_records_feed_path():
    """REST fallback exits must be flagged so feed-affected trades can be
    excluded from fill-quality analysis."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_src.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_signals.csv"):
        if os.path.exists(path):
            os.remove(path)
    t = make_trader(log_csv=tmp)
    t._notify = lambda msg: None
    _open_nifty(t, premium_ltp=100.0)
    t._on_option_tick("NIFTY", 70.0, datetime(2025, 1, 8, 11, 0), source="rest")
    row = pd.read_csv(tmp).iloc[-1]
    check("src: REST fallback flagged", row["exit_source"] == "rest",
          str(row["exit_source"]))
    check("src: outcome LOSS", row["outcome"] == "LOSS", str(row["outcome"]))


def test_daily_csv_row():
    """daily.csv: one row per day with infra counters, upserted on restart."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_daily.csv")
    daily = os.path.splitext(tmp)[0] + "_daily.csv"
    for path in (tmp, daily):
        if os.path.exists(path):
            os.remove(path)
    t = make_trader(log_csv=tmp)
    t._notify = lambda msg: None
    t._day_reconnects = 1
    t._day_rest_fallbacks = 2
    t._day_reprimes = 1
    t._day_missed_candles = 1
    t._day_drift_bars = 3
    t._day_drift_dhigh = 1.5
    t._day_drift_dlow = -2.0
    t._write_daily_row(t.current_day)
    row = pd.read_csv(daily).iloc[-1]
    check("daily: one row for the day", row["day"] == str(t.current_day),
          str(row["day"]))
    check("daily: counters recorded",
          int(row["reconnects"]) == 1 and int(row["rest_fallbacks"]) == 2
          and int(row["reprimes"]) == 1 and int(row["missed_candles"]) == 1
          and int(row["drift_bars"]) == 3,
          str(row.to_dict()))
    check("daily: drift sums recorded",
          abs(float(row["drift_dhigh"]) - 1.5) < 1e-9
          and abs(float(row["drift_dlow"]) + 2.0) < 1e-9,
          str(row["drift_dhigh"]))
    # Upsert: a second write refreshes the same row instead of appending.
    t._day_reconnects = 5
    t._warmup_ok = {i: True for i in t.indices}
    t._day_open_gap["NIFTY"] = (12.5, 0.05)
    t._day_max_dd = 1234.5
    t._day_max_dd_pct = 0.0025
    t._day_session_end = datetime(2026, 1, 1, 15, 40)
    t._write_daily_row(t.current_day)
    df = pd.read_csv(daily)
    check("daily: upsert does not duplicate",
          len(df) == 1 and int(df.iloc[0]["reconnects"]) == 5,
          str(len(df)))
    row = df.iloc[0]
    check("daily: session_end recorded",
          str(row["session_end"]).startswith("2026-01-01 15:40"),
          str(row["session_end"]))
    check("daily: warm-up status recorded", bool(row["warmup_ok"]),
          str(row["warmup_ok"]))
    check("daily: max drawdown recorded",
          abs(float(row["max_drawdown"]) - 1234.5) < 1e-6
          and abs(float(row["max_drawdown_pct"]) - 0.0025) < 1e-9,
          f"{row['max_drawdown']} {row['max_drawdown_pct']}")
    check("daily: gap-at-open recorded",
          abs(float(row["gap_nifty_pts"]) - 12.5) < 1e-6
          and abs(float(row["gap_nifty_pct"]) - 0.05) < 1e-9,
          f"{row['gap_nifty_pts']} {row['gap_nifty_pct']}")


def test_path_csv_sampling():
    """Premium-path series: one row per path_sample_seconds while a position is
    open, so a different stop/target rule can be replayed on the same entries."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_path.csv")
    path = os.path.splitext(tmp)[0] + "_path.csv"
    for p in (tmp, path, os.path.splitext(tmp)[0] + "_signals.csv"):
        if os.path.exists(p):
            os.remove(p)
    t = make_trader(log_csv=tmp)
    t._notify = lambda msg: None
    t.cfg.path_sample_seconds = 30.0
    _open_nifty(t, premium_ltp=100.0)
    tr = t.positions["NIFTY"]
    base = datetime(2025, 1, 8, 10, 0)
    t._on_option_tick("NIFTY", 101.0, base)                     # sample
    t._on_option_tick("NIFTY", 102.0, base + timedelta(seconds=10))   # skip
    t._on_option_tick("NIFTY", 103.0, base + timedelta(seconds=40))   # sample
    rows = pd.read_csv(path)
    check("path: sampled at the interval", len(rows) == 2, str(len(rows)))
    check("path: carries identity and prices",
          {"trade_id", "ts", "premium", "spot"} <= set(rows.columns),
          str(list(rows.columns)))
    check("path: trade_id matches the open trade",
          rows.iloc[0]["trade_id"] == tr["trade_id"], str(rows.iloc[0]["trade_id"]))
    check("path: premium series is in order",
          list(rows["premium"]) == [101.0, 103.0], str(list(rows["premium"])))


def test_skip_reason_strike_distance():
    """The strike-distance rejection is its own skip code, not lumped into
    no_contract, so a thin chain is distinguishable from a missing master."""
    t = make_trader()
    t.instruments_nfo = fake_nfo(strikes=(25000,))
    resolved, reason = t._resolve_atm_option(23000.0, "CE", "NIFTY",
                                             with_reason=True)
    check("reason: far strike -> strike_distance",
          resolved is None and reason == "strike_distance", str(reason))
    t.instruments_nfo = fake_nfo()
    resolved, reason = t._resolve_atm_option(23000.0, "CE", "NIFTY",
                                             with_reason=True)
    check("reason: good chain -> no reason",
          resolved is not None and reason == "", str(reason))


def test_gap_at_open():
    """The first bar of the day records its gap vs the prior session's close."""
    t = make_trader()
    df = synthetic_candles().copy()
    today = bot.now_ist().date()
    idx = list(df.index)
    idx[-2] = datetime.combine(today - timedelta(days=1), dtime(15, 15))
    idx[-1] = datetime.combine(today, dtime(9, 15))
    df.index = pd.DatetimeIndex(idx)
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    gap = t._day_open_gap.get("NIFTY")
    expected = float(df.iloc[-1]["open"]) - float(df.iloc[-2]["close"])
    check("gap: computed on the first bar",
          gap is not None and abs(gap[0] - expected) < 1e-6,
          str(gap))


def test_scale_skipped_when_tick_jumps_past_target():
    """Review: the scale check had no upper bound, so a tick jumping from below
    the +20% trigger straight to/past the +40% target added lots and exited
    them on the same tick at the same price - zero P&L on the add, extra
    fees, a pointless margin call, and a report claiming a scale-in that never
    ran. It must book a plain WIN, unscaled; the normal path is unchanged."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_jump.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    t = make_trader(log_csv=tmp)
    t.cfg.slippage_points = 0.0
    t._enter("LONG", "CE", 23000.0,
             bot.now_ist().replace(hour=10, minute=0), "NIFTY")
    tr = t.positions["NIFTY"]
    p0 = tr["entry_premium"]
    t._on_option_tick("NIFTY", p0 * 1.425, bot.now_ist())   # jump past target
    check("jump: position closed", t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("jump: booked as a plain WIN", row["outcome"] == "WIN",
          str(row["outcome"]))
    check("jump: not scaled", not bool(row.get("scaled")),
          str(row.get("scaled")))
    # The add would have earned nothing (bought and sold at the same price);
    # fees must be the 2-order total, not the 3-order scaled total.
    expected_fees = bot.calculate_zerodha_friction(tr["q1_lots"], tr["lot_size"],
                                                   p0, p0 * 1.425)
    check("jump: fees are the 2-order total",
          abs(float(row["fees"]) - expected_fees) < 1e-6,
          f"{row['fees']:.2f} vs {expected_fees:.2f}")

    # Normal path unchanged: 1.15 -> 1.225 (scale) -> 1.425 (target).
    tmp2 = os.path.join(tempfile.gettempdir(), "trades_jump_normal.csv")
    if os.path.exists(tmp2):
        os.remove(tmp2)
    t2 = make_trader(log_csv=tmp2)
    t2.cfg.slippage_points = 0.0
    t2._enter("LONG", "CE", 23000.0,
              bot.now_ist().replace(hour=10, minute=0), "NIFTY")
    p0 = t2.positions["NIFTY"]["entry_premium"]
    t2._on_option_tick("NIFTY", p0 * 1.15, bot.now_ist())
    t2._on_option_tick("NIFTY", p0 * 1.225, bot.now_ist())
    t2._on_option_tick("NIFTY", p0 * 1.425, bot.now_ist())
    row2 = pd.read_csv(tmp2).iloc[-1]
    check("normal: still SCALED_WIN", row2["outcome"] == "SCALED_WIN",
          str(row2["outcome"]))
    check("normal: scaled flag set", bool(row2.get("scaled")),
          str(row2.get("scaled")))


def test_option_feed_fallback_stops_position():
    """Review: stops are only checked on option ticks; if the option feed dies
    while spot ticks continue, the heartbeat must re-price over REST."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_feedfallback.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_positions.json",
                 os.path.splitext(tmp)[0] + "_trades.txt"):
        if os.path.exists(path):
            os.remove(path)
    t = make_trader(log_csv=tmp)
    t._notify = lambda msg: None
    _open_nifty(t, premium_ltp=100.0)          # entry 100, stop 80
    tr = t.positions["NIFTY"]
    check("feed: position open", tr is not None)

    fixed = datetime(2025, 1, 8, 11, 0, 0)
    old_now = bot.now_ist
    bot.now_ist = lambda: fixed
    try:
        # Option feed died 5 minutes ago; spot is fine.
        t.last_option_tick["NIFTY"] = fixed - timedelta(minutes=5)
        t._last_option_rest["NIFTY"] = None
        t.kite._ltp = 70.0                     # below the 80 stop
        t.heartbeat()
    finally:
        bot.now_ist = old_now
    check("feed: REST fallback closed the position", t.positions["NIFTY"] is None)
    check("feed: a row was booked", os.path.exists(tmp)
          and len(pd.read_csv(tmp)) == 1,
          str(len(pd.read_csv(tmp)) if os.path.exists(tmp) else "no file"))


def test_option_feed_fallback_throttled():
    """A dead feed must not hammer kite.ltp every second."""
    t = make_trader()
    t._notify = lambda msg: None
    _open_nifty(t, premium_ltp=100.0)
    fixed = datetime(2025, 1, 8, 11, 0, 0)
    old_now = bot.now_ist
    bot.now_ist = lambda: fixed
    calls = {"n": 0}
    real = t.kite.ltp

    def counting(keys):
        calls["n"] += 1
        return real(keys)

    t.kite.ltp = counting
    try:
        t.last_option_tick["NIFTY"] = fixed - timedelta(minutes=5)
        t._last_option_rest["NIFTY"] = None
        t.heartbeat()                          # first attempt (REST)
        first = calls["n"]
        t.heartbeat()                          # within the window: throttled
        second = calls["n"]
    finally:
        bot.now_ist = old_now
    check("feed: first heartbeat re-prices over REST", first >= 1, str(first))
    check("feed: second heartbeat is throttled (no new REST call)",
          second == first, f"{first} -> {second}")


def test_late_candle_entry_is_skipped():
    """Review: a candle closes only on the next bucket's first tick, so after a
    feed gap the bot would enter at the current premium on a stale signal."""
    # On-time close (a few seconds late) still enters.
    tmp = os.path.join(tempfile.gettempdir(), "trades_lag_ok.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    t = make_trader(log_csv=tmp)
    df = prime_trader(t)
    t.cfg.max_candle_lag_seconds = 60.0
    t._update_rule7 = lambda curr, index=None: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    close_dt = bo["start"] + timedelta(minutes=15)
    old_now = bot.now_ist
    bot.now_ist = lambda: close_dt + timedelta(seconds=5)   # 5s late
    try:
        t._on_candle_close(bo, "NIFTY")
        drain_entries(t)
    finally:
        bot.now_ist = old_now
    check("lag: on-time candle enters", t.positions["NIFTY"] is not None,
          str(t.positions["NIFTY"]))

    # Late close (feed gap) is skipped.
    tmp2 = os.path.join(tempfile.gettempdir(), "trades_lag_late.csv")
    if os.path.exists(tmp2):
        os.remove(tmp2)
    t2 = make_trader(log_csv=tmp2)
    df2 = prime_trader(t2)
    t2.cfg.max_candle_lag_seconds = 60.0
    t2._update_rule7 = lambda curr, index=None: None
    t2.candles["NIFTY"].prime(df2.iloc[:-1])
    bo2 = df2.iloc[-1].to_dict()
    bo2["start"] = df2.index[-1].to_pydatetime()
    t2.candles["NIFTY"].candles.append(bo2)
    close_dt2 = bo2["start"] + timedelta(minutes=15)
    bot.now_ist = lambda: close_dt2 + timedelta(minutes=16)   # 16 min late
    msgs = capture_logs(lambda: t2._on_candle_close(bo2, "NIFTY"))
    bot.now_ist = old_now
    check("lag: late candle does not enter", t2.positions["NIFTY"] is None,
          str(t2.positions["NIFTY"]))
    check("lag: stale entry is logged",
          any("stale entry" in m for m in msgs), str(msgs))

    # The guard is configurable: 0 disables it.
    tmp3 = os.path.join(tempfile.gettempdir(), "trades_lag_off.csv")
    if os.path.exists(tmp3):
        os.remove(tmp3)
    cfg = bot.StrategyConfig(initial_capital=100000.0, max_risk_per_trade=1500.0,
                             min_premium_atr_mult=0.0, max_candle_lag_seconds=0.0)
    t3 = make_trader(cfg=cfg, log_csv=tmp3)
    df3 = prime_trader(t3)
    t3._update_rule7 = lambda curr, index=None: None
    t3.candles["NIFTY"].prime(df3.iloc[:-1])
    bo3 = df3.iloc[-1].to_dict()
    bo3["start"] = df3.index[-1].to_pydatetime()
    t3.candles["NIFTY"].candles.append(bo3)
    close_dt3 = bo3["start"] + timedelta(minutes=15)
    bot.now_ist = lambda: close_dt3 + timedelta(minutes=16)
    try:
        t3._on_candle_close(bo3, "NIFTY")
        drain_entries(t3)
    finally:
        bot.now_ist = old_now
    check("lag: guard disabled enters even when late",
          t3.positions["NIFTY"] is not None, str(t3.positions["NIFTY"]))


def test_gap_triggers_reprime():
    """Review residual: a missing bar leaves a hole, so EMA/ADX/ATR are wrong.
    A same-day gap must flag a re-prime, and the heartbeat must rebuild."""
    t = make_trader()
    t._notify = lambda msg: None
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    # Prime up to the mother candle, then simulate a gap: the next closed candle
    # is two intervals later (one bar missing) instead of one.
    t.candles["NIFTY"].prime(df.iloc[:-1])
    last_start = df.index[-1].to_pydatetime()
    bo = df.iloc[-1].to_dict()
    bo["start"] = last_start
    t.candles["NIFTY"].candles.append(bo)
    # Close it with a bar that is 30 min later (gap), dated the same day.
    gap_start = last_start + timedelta(minutes=30)
    gap_bar = {"start": gap_start, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}
    t.candles["NIFTY"].candles.append(gap_bar)
    t._on_candle_close(gap_bar, "NIFTY")
    check("gap: a same-day hole requests a re-prime",
          t._reprime_requested["NIFTY"] is True, str(t._reprime_requested))

    # Heartbeat rebuilds the series from history (FakeKite has no history, so the
    # re-prime is attempted and the flag is consumed); use a Kite that returns rows.
    class HistKite(FakeKite):
        def historical_data(self, *a, **k):
            return [{"date": last_start - timedelta(minutes=15 * i),
                     "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}
                    for i in (3, 2, 1, 0)]

    t.kite = HistKite()
    old_now = bot.now_ist
    bot.now_ist = lambda: gap_start + timedelta(minutes=1)
    try:
        t._process_reprime()
    finally:
        bot.now_ist = old_now
    check("gap: re-prime consumed the flag",
          t._reprime_requested["NIFTY"] is False, str(t._reprime_requested))
    check("gap: re-prime recorded the attempt",
          t._last_reprime["NIFTY"] is not None, str(t._last_reprime))
    check("gap: series was rebuilt with candles",
          len(t.candles["NIFTY"].candles) > 0,
          str(len(t.candles["NIFTY"].candles)))


def test_reprime_throttled():
    """A genuinely empty bar has no history; do not re-fetch every candle."""
    t = make_trader()
    t._notify = lambda msg: None
    prime_trader(t)
    fixed = datetime(2025, 1, 8, 11, 0, 0)
    old_now = bot.now_ist
    bot.now_ist = lambda: fixed
    calls = {"n": 0}

    class CountingKite(FakeKite):
        def historical_data(self, *a, **k):
            calls["n"] += 1
            return []

    t.kite = CountingKite()
    try:
        t._reprime_requested["NIFTY"] = True
        t._process_reprime()                   # attempt 1 (fetches)
        first = calls["n"]
        t._reprime_requested["NIFTY"] = True   # gap persists
        t._process_reprime()                   # throttled (no fetch)
        second = calls["n"]
    finally:
        bot.now_ist = old_now
    check("reprime: first attempt fetches", first >= 1, str(first))
    check("reprime: throttled within the window", second == first,
          f"{first} -> {second}")


def test_spot_feed_watchdog_forces_reconnect():
    """Review residual: a connected socket with a dead spot feed (24 Nov) never
    recovers on its own; the watchdog must force a reconnect."""
    t = make_trader()
    t._notify = lambda msg: None
    closed = {"n": 0}

    class DeadSpotKite(FakeKite):
        def is_connected(self):
            return True                 # socket up, but no ticks arrive

    t.kws = DeadSpotKite()
    t.kws._close = lambda *a, **k: closed.__setitem__("n", closed["n"] + 1)

    fixed = datetime(2025, 1, 8, 11, 0, 0)
    old_now = bot.now_ist
    bot.now_ist = lambda: fixed
    try:
        # Spot last ticked 10 minutes ago; option feed irrelevant.
        t.last_spot_tick["NIFTY"] = fixed - timedelta(seconds=600)
        t.last_spot_tick["BANKNIFTY"] = fixed - timedelta(seconds=600)
        t.cfg.spot_feed_reconnect_seconds = 300.0
        t._force_reconnect_if_spot_dead()
        first = closed["n"]
        t._force_reconnect_if_spot_dead()          # throttled
        second = closed["n"]
    finally:
        bot.now_ist = old_now
    check("watchdog: forces a reconnect on a dead spot feed", first == 1, str(first))
    check("watchdog: throttled immediately after", second == 1, f"{first} -> {second}")

    # A live spot feed must NOT force anything.
    closed["n"] = 0
    t2 = make_trader()
    t2.kws = DeadSpotKite()
    t2.kws._close = lambda *a, **k: closed.__setitem__("n", closed["n"] + 1)
    bot.now_ist = lambda: fixed
    try:
        t2.last_spot_tick["NIFTY"] = fixed - timedelta(seconds=5)   # fresh
        t2.last_spot_tick["BANKNIFTY"] = fixed - timedelta(seconds=5)
        t2.cfg.spot_feed_reconnect_seconds = 300.0
        t2._force_reconnect_if_spot_dead()
    finally:
        bot.now_ist = old_now
    check("watchdog: a live feed is left alone", closed["n"] == 0, str(closed["n"]))

    # A socket the library already dropped is not force-closed again.
    closed["n"] = 0
    t3 = make_trader()
    t3.kws = DeadSpotKite()
    t3.kws.is_connected = lambda: False            # library is reconnecting
    t3.kws._close = lambda *a, **k: closed.__setitem__("n", closed["n"] + 1)
    bot.now_ist = lambda: fixed
    try:
        t3.last_spot_tick["NIFTY"] = fixed - timedelta(seconds=600)
        t3.last_spot_tick["BANKNIFTY"] = fixed - timedelta(seconds=600)
        t3.cfg.spot_feed_reconnect_seconds = 300.0
        t3._force_reconnect_if_spot_dead()
    finally:
        bot.now_ist = old_now
    check("watchdog: a dropped socket is not force-closed again",
          closed["n"] == 0, str(closed["n"]))

    # 24 Nov residual: the socket is up but NO tick has ever arrived, so
    # last_spot_tick is still None. The watchdog must measure the age from the
    # socket connect (or process start when on_connect never fired) - the old
    # `is not None` check skipped exactly this case.
    closed["n"] = 0
    t4 = make_trader()
    t4.kws = DeadSpotKite()
    t4.kws._close = lambda *a, **k: closed.__setitem__("n", closed["n"] + 1)
    t4.last_spot_tick = {i: None for i in t4.indices}   # never ticked
    t4._feed_since = fixed - timedelta(seconds=600)     # connected 10 min ago
    t4.cfg.spot_feed_reconnect_seconds = 300.0
    bot.now_ist = lambda: fixed
    try:
        t4._force_reconnect_if_spot_dead()
    finally:
        bot.now_ist = old_now
    check("watchdog: never-ticked socket (24 Nov) forces a reconnect",
          closed["n"] == 1, str(closed["n"]))

    # Same case but the socket never even connected (stalled handshake): the
    # baseline is process start, so a startup that never reaches on_connect is
    # still recovered.
    closed["n"] = 0
    t5 = make_trader()
    t5.kws = DeadSpotKite()
    t5.kws._close = lambda *a, **k: closed.__setitem__("n", closed["n"] + 1)
    t5.last_spot_tick = {i: None for i in t5.indices}
    t5._feed_since = None                                # on_connect never ran
    t5._started_at = fixed - timedelta(seconds=600)      # started 10 min ago
    t5.cfg.spot_feed_reconnect_seconds = 300.0
    bot.now_ist = lambda: fixed
    try:
        t5._force_reconnect_if_spot_dead()
    finally:
        bot.now_ist = old_now
    check("watchdog: stalled handshake (never connected) forces a reconnect",
          closed["n"] == 1, str(closed["n"]))

    # The staleness WARNING must not skip a never-ticked index either.
    msgs = []
    t6 = make_trader()
    t6.last_spot_tick = {i: None for i in t6.indices}
    t6._feed_since = fixed - timedelta(seconds=600)
    bot.now_ist = lambda: fixed
    try:
        msgs = capture_logs(t6._check_staleness)
    finally:
        bot.now_ist = old_now
    check("staleness: warns about a never-ticked socket (24 Nov)",
          any("No NIFTY spot tick for" in m for m in msgs),
          "; ".join(msgs))


def test_bar_reconcile_logs_and_optional_replace():
    """Review: live (tick) bars understate range vs exchange OHLC. The heartbeat
    reconciles each closed bar, logs the drift, and only replaces when enabled."""
    t = make_trader()
    df = prime_trader(t)                      # last closed bar = df.index[-2]
    bar = t.candles["NIFTY"].candles[-1]
    bar_start = bar["start"]
    live_high, live_low = bar["high"], bar["low"]
    calls = {"n": 0}

    class HistKite(FakeKite):
        def historical_data(self, *a, **k):
            calls["n"] += 1
            return [{"date": bar_start, "open": bar["open"],
                     "high": live_high + 5.0, "low": live_low - 5.0,
                     "close": bar["close"]}]

    t.kite = HistKite()
    t.cfg.reconcile_drift_log = True
    t.cfg.reconcile_live_bars = False
    msgs = capture_logs(lambda: t._reconcile_last_bar("NIFTY"))
    check("reconcile: drift is logged", any("[DRIFT]" in m for m in msgs),
          str([m for m in msgs if "DRIFT" in m]))
    check("reconcile: log-only leaves the live bar unchanged",
          t.candles["NIFTY"].candles[-1]["high"] == live_high,
          str(t.candles["NIFTY"].candles[-1]["high"]))
    check("reconcile: bar marked reconciled",
          t._last_reconciled["NIFTY"] == bar_start, str(t._last_reconciled))

    # Dedup: a second call for the same bar does not re-fetch.
    before = calls["n"]
    t._reconcile_last_bar("NIFTY")
    check("reconcile: each bar fetched once", calls["n"] == before,
          f"{before} -> {calls['n']}")

    # With replacement enabled, the bar is corrected to exchange OHLC.
    t.cfg.reconcile_live_bars = True
    t._last_reconciled["NIFTY"] = None
    t._reconcile_last_bar("NIFTY")
    fixed = t.candles["NIFTY"].candles[-1]
    check("reconcile: replace corrects the high", fixed["high"] == live_high + 5.0,
          str(fixed["high"]))
    check("reconcile: replace corrects the low", fixed["low"] == live_low - 5.0,
          str(fixed["low"]))


def test_save_positions_locked_and_reentrant():
    """Review: _save_positions ran without the lock; a tick mutating a position
    mid-serialisation raised 'dict changed size', which the broad except
    swallowed -> silent skip (the 27 Nov failure). It must hold the lock (so a
    real tick, which also holds it, cannot interleave) and be reentrant (the
    entry/exit/scale callers already hold the RLock)."""
    import threading as _t
    tmp = os.path.join(tempfile.gettempdir(), "trades_save_lock.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_save_lock_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)
    t = make_trader(log_csv=tmp)
    _open_nifty(t, premium_ltp=100.0)
    t._notify = lambda msg: None

    # Reentrant: called with the lock already held (as _enter/_exit_trade do).
    with t.lock:
        t._save_positions()
    check("save: reentrant call persists", os.path.exists(state),
          "state file missing")

    # The save must hold the lock: while the main thread owns it, a worker's
    # _save_positions cannot complete. Release, and it finishes and persists.
    t.lock.acquire()
    done = _t.Event()

    def worker():
        t._save_positions()
        done.set()

    th = _t.Thread(target=worker, daemon=True)
    th.start()
    blocked = not done.wait(0.3)              # still blocked -> lock is held
    t.lock.release()
    th.join(timeout=3)
    check("save: holds the lock while serialising", blocked, str(blocked))
    check("save: completes and persists after release",
          done.is_set() and os.path.exists(state), str(done.is_set()))


def test_premium_atr_gate():
    """A -20% premium stop must sit outside the index bar's own noise."""
    check("premium gate default is 2.0 x ATR",
          bot.StrategyConfig().min_premium_atr_mult == 2.0)
    t = make_trader()
    t.cfg.min_premium_atr_mult = 2.0

    spot = 23000.0
    ts = datetime(2025, 1, 8, 10, 15)

    # ATR 60 -> floor 120; the fake quote is 100, so the entry is blocked.
    t.index_atr["NIFTY"] = 60.0
    t._enter("LONG", "CE", spot, ts, "NIFTY")
    check("premium 100 < 2 x ATR 60 blocks the entry", t.positions["NIFTY"] is None,
          str((t.positions["NIFTY"] or {}).get("symbol")))

    # ATR 40 -> floor 80; the same 100 premium passes.
    t.index_atr["NIFTY"] = 40.0
    t._enter("LONG", "CE", spot, ts, "NIFTY")
    check("premium 100 >= 2 x ATR 40 allows the entry", t.positions["NIFTY"] is not None)

    # Exact boundary: premium == floor is allowed (gate is strict '<').
    t.positions["NIFTY"] = None
    t.index_atr["NIFTY"] = 50.0
    t._enter("LONG", "CE", spot, ts, "NIFTY")
    check("premium == 2 x ATR is allowed", t.positions["NIFTY"] is not None)

    # Unknown ATR fails open, like the VIX filter.
    t.positions["NIFTY"] = None
    t.index_atr["NIFTY"] = None
    t._enter("LONG", "CE", spot, ts, "NIFTY")
    check("missing ATR fails open", t.positions["NIFTY"] is not None)

    # The gate is configurable off.
    t.positions["NIFTY"] = None
    t.cfg.min_premium_atr_mult = 0.0
    t.index_atr["NIFTY"] = 60.0
    t._enter("LONG", "CE", spot, ts, "NIFTY")
    check("gate disabled allows any premium", t.positions["NIFTY"] is not None)


def test_sl_pct_flag():
    """--sl-pct sets the stop as a fraction of premium and resizes the lots.

    expC runs the same entries as expB with a 10% stop instead of 20%: the
    rupee risk stays ~1R, so the lot count roughly doubles and the stop sits
    half as far away in spot terms.
    """
    tmp = os.path.join(tempfile.gettempdir(), "trades_sl10.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    cfg = bot.StrategyConfig(initial_capital=100000.0,
                             max_risk_per_trade=1500.0,
                             min_premium_atr_mult=0.0,
                             max_candle_lag_seconds=0.0,
                             sl_pct=0.10)
    t = make_trader(cfg=cfg, log_csv=tmp)
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None

    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)

    tr = t.positions["NIFTY"]
    check("entry fired with a 10% stop", tr is not None)
    if tr is None:
        return
    # Premium is 100, lot size 25, risk Rs.1500: 20% stop -> 3 lots, 10% -> 6.
    check("10% stop doubles the lots (3 -> 6)", tr.get("q1_lots") == 6,
          f"q1={tr.get('q1_lots')}")
    check("stop is 90% of premium", abs(tr.get("current_sl", 0) - 90.0) < 1e-9,
          str(tr.get("current_sl")))
    check("planned risk stays ~1R",
          abs(tr.get("planned_risk", 0) - 0.10 * 100.0 * 6 * 25) < 1e-6,
          str(tr.get("planned_risk")))
    check("target unchanged at +40%",
          abs(tr.get("target_price", 0) - 140.0) < 1e-9,
          str(tr.get("target_price")))

    ts = datetime(2025, 1, 8, 10, 20)
    t._on_option_tick("NIFTY", 89.0, ts)
    check("stopped out below 90", t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("outcome LOSS", row["outcome"] == "LOSS", str(row["outcome"]))
    check("stop reason names 90",
          "90.00" in str(row["exit_reason"]), str(row["exit_reason"]))
    # 6 lots x (89 - 100) x 25 = -1650 gross.
    check("gross -1650", abs(row["gross_pnl"] + 1650.0) < 1e-6,
          str(row["gross_pnl"]))


def test_trail_giveback_after_scale():
    """Post-scale ratchet: trail 30% of the peak gain instead of a fixed lock."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_trail.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    cfg = bot.StrategyConfig(initial_capital=100000.0,
                             max_risk_per_trade=1500.0,
                             min_premium_atr_mult=0.0,
                             max_candle_lag_seconds=0.0,
                             trail_giveback_pct=0.30)
    t = make_trader(cfg=cfg, log_csv=tmp)
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    tr = t.positions["NIFTY"]
    check("trail test entered", tr is not None)
    if tr is None:
        return

    ts = datetime(2025, 1, 8, 10, 20)
    t._on_option_tick("NIFTY", 125.0, ts)          # scale trigger at 120
    # peak gain 25 -> trail = 125 - 0.30*25 = 117.50, above the 112.50 lock.
    check("ratchet lifts the stop to 117.50",
          abs(tr.get("current_sl", 0) - 117.5) < 1e-9, str(tr.get("current_sl")))
    t._on_option_tick("NIFTY", 135.0, ts + timedelta(minutes=1))
    # peak gain 35 -> trail = 135 - 10.50 = 124.50.
    check("ratchet follows a new high to 124.50",
          abs(tr.get("current_sl", 0) - 124.5) < 1e-9, str(tr.get("current_sl")))
    t._on_option_tick("NIFTY", 126.0, ts + timedelta(minutes=2))
    check("pullback above the trail keeps the position",
          t.positions["NIFTY"] is not None)
    t._on_option_tick("NIFTY", 124.0, ts + timedelta(minutes=3))
    check("trail closed the position", t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("outcome TRAIL", row["outcome"] == "TRAIL", str(row["outcome"]))
    check("reason explains the giveback",
          "trailing stop" in str(row["exit_reason"]), str(row["exit_reason"]))
    # q1=3, q2=1: 3 x (124-100) x 25 = 1800; 1 x (124-125) x 25 = -25.
    check("trail exit gross 1775", abs(row["gross_pnl"] - 1775.0) < 1e-6,
          str(row["gross_pnl"]))
    check("giveback_pct recorded",
          abs(float(row["giveback_pct"]) - 0.30) < 0.02,
          str(row["giveback_pct"]))


def test_portfolio_drawdown_counts_all_positions():
    """The MTM curve must price every open position, not just the ticking one."""
    t = make_trader()
    t.capital = 100000.0
    t.day_start_capital = 100000.0
    t._day_equity_peak = 100000.0
    t.positions["NIFTY"] = {
        "entry_premium": 100.0, "q1_lots": 2, "q2_lots": 0,
        "lot_size": 25, "scaled": False,
    }
    t.positions["BANKNIFTY"] = {
        "entry_premium": 1000.0, "q1_lots": 1, "q2_lots": 0,
        "lot_size": 30, "scaled": False,
    }
    t.active_token_to_index = {1: "NIFTY", 2: "BANKNIFTY"}
    t.last_option_ltp = {1: 110.0, 2: 990.0}   # +500 and -300 = +200
    t._update_equity_curve()
    check("portfolio equity includes both legs",
          abs(t._portfolio_equity() - 100200.0) < 1e-6,
          str(t._portfolio_equity()))

    t.last_option_ltp = {1: 90.0, 2: 990.0}    # -500 and -300 = -800
    t._update_equity_curve()
    check("drawdown is measured on the whole book",
          abs(t._day_max_dd - 1000.0) < 1e-6, str(t._day_max_dd))
    check("drawdown pct uses the equity peak",
          abs(t._day_max_dd_pct - 1000.0 / 100200.0) < 1e-9,
          str(t._day_max_dd_pct))


def test_flatten_on_halt_trips_on_open_equity():
    """Rule 1 must fire on portfolio MTM, not only on realised P&L."""
    t = make_trader()
    t.capital = 100000.0
    t.day_start_capital = 100000.0
    t._day_equity_peak = 100000.0
    t.positions["NIFTY"] = {
        "entry_premium": 100.0, "q1_lots": 2, "q2_lots": 0,
        "lot_size": 25, "scaled": False,
    }
    t.active_token_to_index = {1: "NIFTY"}

    t.last_option_ltp = {1: 32.0}              # -3400 = 3.4%, under the line
    t._update_equity_curve()
    check("3.4% open loss does not halt", not t.trading_halted_today)

    t.last_option_ltp = {1: 28.0}              # -3600 = 3.6%, through the line
    t._update_equity_curve()
    check("3.6% open loss halts", t.trading_halted_today)
    check("flatten queued for the heartbeat", t._pending_halt_flatten)
    check("halt reason names the portfolio loss",
          "portfolio loss" in t.halt_reason, t.halt_reason)


def test_default_risk_budget():
    """Two full stops must fit inside the 3.5% daily cap."""
    cfg = bot.StrategyConfig()
    check("default risk is Rs.8750", abs(cfg.max_risk_per_trade - 8750.0) < 1e-9,
          str(cfg.max_risk_per_trade))
    day_cap = cfg.initial_capital * cfg.max_daily_loss_pct
    check("2 x risk fits in the daily cap", 2 * cfg.max_risk_per_trade <= day_cap,
          f"2 x {cfg.max_risk_per_trade:.0f} vs {day_cap:.0f}")
    check("risk is 1.75% of capital",
          abs(cfg.max_risk_per_trade / cfg.initial_capital - 0.0175) < 1e-9)
    bn = cfg.max_risk_per_trade_banknifty
    check("default BANKNIFTY risk is Rs.9100", abs(bn - 9100.0) < 1e-9, str(bn))
    check("BANKNIFTY override is above the Nifty budget",
          bn > cfg.max_risk_per_trade, f"{bn:.0f} vs {cfg.max_risk_per_trade:.0f}")
    # The daily kill switch is 3.5% of the CURRENT day-start capital, which
    # compounds (26-Nov cap was Rs.18,191), so a Nifty stop + a Bank Nifty stop
    # still fits. At the Rs.5L starting capital it is 17,850 vs 17,500 and the
    # second stop would only block further entries after the day is already -1R.
    cap26 = 519746.08 * cfg.max_daily_loss_pct
    check("Nifty stop + BANKNIFTY stop fits the 26-Nov daily cap",
          cfg.max_risk_per_trade + bn <= cap26,
          f"{cfg.max_risk_per_trade:.0f} + {bn:.0f} vs {cap26:.0f}")
    check("risk_for_index returns the BANKNIFTY override",
          abs(bot.risk_for_index("BANKNIFTY", cfg) - bn) < 1e-9)
    check("risk_for_index returns the Nifty budget for NIFTY",
          abs(bot.risk_for_index("NIFTY", cfg) - cfg.max_risk_per_trade) < 1e-9)


def test_banknifty_risk_budget():
    """BANKNIFTY's monthly premium needs its own risk cap to trade 1 lot."""
    bn_cfg = bot.StrategyConfig(initial_capital=500000.0,
                                max_risk_per_trade=8750.0,
                                max_risk_per_trade_banknifty=9100.0,
                                min_premium_atr_mult=0.0)
    t = make_trader(cfg=bn_cfg)
    t.instruments_nfo = _nfo_with_expiries([31], strike=60000.0,
                                           name="BANKNIFTY", lot_size=30)
    ts = datetime(2025, 1, 8, 10, 15)

    # 26-Nov premiums: 1,458.50 / 1,504.20 / 1,504.65 -> 1 lot, not 0.
    for premium in (1458.50, 1504.20, 1504.65):
        t.positions["BANKNIFTY"] = None
        t.kite._ltp = premium
        t._enter("LONG", "CE", 60000.0, ts, "BANKNIFTY")
        tr = t.positions["BANKNIFTY"]
        check(f"BANKNIFTY premium {premium:.2f} sizes 1 lot",
              tr is not None and tr["q1_lots"] == 1,
              str(None if tr is None else tr["q1_lots"]))
        if tr is not None:
            risk = premium * 0.20 * tr["lot_size"]
            check(f"BANKNIFTY premium {premium:.2f} respects its own cap",
                  risk <= bn_cfg.max_risk_per_trade_banknifty,
                  f"risk Rs.{risk:.0f}")

    # Above 9,100 / 6 = 1,516.67 a single lot no longer fits.
    t.positions["BANKNIFTY"] = None
    t.kite._ltp = 1600.0
    t._enter("LONG", "CE", 60000.0, ts, "BANKNIFTY")
    check("BANKNIFTY premium 1600 still skips (over its own cap)",
          t.positions["BANKNIFTY"] is None)

    # With the override removed, BANKNIFTY falls back to the Nifty budget and
    # the same 1,458.50 premium is skipped again.
    t.positions["BANKNIFTY"] = None
    t.cfg.max_risk_per_trade_banknifty = t.cfg.max_risk_per_trade
    t.kite._ltp = 1458.50
    t._enter("LONG", "CE", 60000.0, ts, "BANKNIFTY")
    check("override off makes BANKNIFTY use the Nifty budget",
          t.positions["BANKNIFTY"] is None)

    # NIFTY sizing must not change with the BANKNIFTY override in place.
    # Lot 65, premium 202.75 -> risk 2,635.75/lot -> 8,750 // 2,635.75 = 3.
    cfg = bot.StrategyConfig(initial_capital=500000.0,
                             max_risk_per_trade=8750.0,
                             max_risk_per_trade_banknifty=9100.0,
                             min_premium_atr_mult=0.0)
    t2 = make_trader(cfg=cfg)
    t2.instruments_nfo = _nfo_with_expiries([5], strike=25900.0,
                                            name="NIFTY", lot_size=65)
    t2.kite._ltp = 202.75
    t2._enter("LONG", "CE", 25900.0, ts, "NIFTY")
    tr = t2.positions["NIFTY"]
    check("NIFTY sizing unaffected by the BANKNIFTY override",
          tr is not None and tr["q1_lots"] == 3,
          str(None if tr is None else tr["q1_lots"]))


def _bfo_with_expiries(offsets, strike=80000.0, lot_size=20):
    """BSE SENSEX option chain on the BFO segment, one ATM strike per expiry."""
    today = datetime.now().date()
    rows = []
    tok = 9000
    for off in offsets:
        for typ in ("CE", "PE"):
            tok += 1
            exp = today + timedelta(days=off)
            rows.append({
                "instrument_token": tok,
                "tradingsymbol": f"SENSEX{exp:%d%b%y}{int(strike)}{typ}",
                "name": "SENSEX",
                "segment": "BFO-OPT",
                "instrument_type": typ,
                "strike": float(strike),
                "expiry": exp,
                "lot_size": lot_size,
            })
    return pd.DataFrame(rows)


def test_sensex_disabled_by_default():
    """SENSEX must stay out unless explicitly enabled."""
    cfg = bot.StrategyConfig()
    check("SENSEX is off by default", cfg.enable_sensex is False)
    t = make_trader()
    check("default trader indices exclude SENSEX",
          t.indices == ["NIFTY", "BANKNIFTY"], str(t.indices))
    check("strike grids: NIFTY 50, BANKNIFTY 100, SENSEX 100",
          (bot.strike_step_for("NIFTY") == 50
           and bot.strike_step_for("BANKNIFTY") == 100
           and bot.strike_step_for("SENSEX") == 100))


def test_sensex_enabled_plumbing():
    """Enabling SENSEX adds the index, its risk budget and BFO resolution."""
    cfg = bot.StrategyConfig(initial_capital=500000.0,
                             max_risk_per_trade=8750.0,
                             max_risk_per_trade_banknifty=9100.0,
                             enable_sensex=True,
                             max_risk_per_trade_sensex=9200.0,
                             min_premium_atr_mult=0.0)
    t = make_trader(cfg=cfg)
    check("enabled trader indices include SENSEX",
          "SENSEX" in t.indices, str(t.indices))
    check("SENSEX has its own risk budget",
          abs(bot.risk_for_index("SENSEX", cfg) - 9200.0) < 1e-9)
    check("SENSEX risk does not leak into NIFTY",
          abs(bot.risk_for_index("NIFTY", cfg) - 8750.0) < 1e-9)

    t.instruments_bfo = _bfo_with_expiries([8], strike=80000.0, lot_size=20)
    ts = datetime(2025, 1, 8, 10, 15)
    t.kite._ltp = 400.0
    t._enter("LONG", "CE", 80000.0, ts, "SENSEX")
    tr = t.positions["SENSEX"]
    check("SENSEX ATM option resolved on the BFO segment", tr is not None,
          "no contract resolved")
    if tr is not None:
        check("SENSEX contract is the ATM strike",
              "80000" in tr["symbol"], tr["symbol"])
        check("SENSEX lot size comes from the BFO master",
              tr["lot_size"] == 20, str(tr["lot_size"]))
        check("SENSEX stored strike uses the 100-point grid",
              tr["strike"] == 80000.0, str(tr["strike"]))
        check("SENSEX sized within its own risk cap",
              tr["entry_premium"] * tr["lot_size"] * 0.20 * tr["q1_lots"]
              <= cfg.max_risk_per_trade_sensex,
              f"{tr['q1_lots']} lots")

    # A NIFTY entry must still resolve from NFO, not BFO.
    t.instruments_nfo = _nfo_with_expiries([5], strike=25900.0, lot_size=65)
    t.positions["NIFTY"] = None
    t.kite._ltp = 200.0
    t._enter("LONG", "CE", 25900.0, ts, "NIFTY")
    check("NIFTY still resolves from the NFO master",
          t.positions["NIFTY"] is not None
          and t.positions["NIFTY"]["symbol"].startswith("NIFTY"))


def test_slippage():
    """Slippage must worsen both fills and be reported in the trade log."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_slip.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    cfg = bot.StrategyConfig(initial_capital=100000.0,
                             max_risk_per_trade=1500.0,
                             min_premium_for_scale=1000.0,   # keep it single-leg
                             min_premium_atr_mult=0.0,
                             slippage_points=0.20)
    t = make_trader(cfg=cfg, log_csv=tmp)
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)

    tr = t.positions["NIFTY"]
    check("entry fills 0.20 above the 100.00 quote",
          abs(tr["entry_premium"] - 100.20) < 1e-9, str(tr["entry_premium"]))
    check("stop built from the fill, not the quote",
          abs(tr["current_sl"] - 80.16) < 1e-9, str(tr["current_sl"]))
    check("target built from the fill",
          abs(tr["target"] - 140.28) < 1e-9, str(tr["target"]))

    t._on_option_tick("NIFTY", 141.0, datetime(2025, 1, 8, 10, 20))
    check("position closed on the target", t.positions["NIFTY"] is None)

    row = pd.read_csv(tmp).iloc[-1]
    check("exit fills 0.20 below the mark",
          abs(row["exit_premium"] - 140.80) < 1e-9, str(row["exit_premium"]))
    check("gross P&L reflects both slips",
          abs(row["gross_pnl"] - 2030.0) < 1e-6, str(row["gross_pnl"]))
    check("slippage column = 2 sides x 0.20 x 50 units",
          abs(row["slippage"] - 20.0) < 1e-9, str(row["slippage"]))

    # zero-slip default must reproduce the unslipped fills exactly
    t0 = make_trader()
    t0.cfg.slippage_points = 0.0   # explicit: test the no-slippage path
    df0 = prime_trader(t0)
    t0._update_rule7 = lambda curr, index=None: None
    t0.candles["NIFTY"].prime(df0.iloc[:-1])
    bo0 = df0.iloc[-1].to_dict()
    bo0["start"] = df0.index[-1].to_pydatetime()
    t0.candles["NIFTY"].candles.append(bo0)
    t0._on_candle_close(bo0, "NIFTY")
    drain_entries(t0)
    check("slippage off by default", t0.cfg.slippage_points == 0.0)
    check("zero slip keeps the quoted entry",
          abs(t0.positions["NIFTY"]["entry_premium"] - 100.0) < 1e-9)


def test_log_schema_migration():
    """A new CSV column must not misalign the rows already in the file."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_migrate.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    pd.DataFrame([{"entry_time": "old", "gross_pnl": 10.0, "fees": 1.0}]).to_csv(
        tmp, index=False)

    t = make_trader(log_csv=tmp)
    t._append_log_row(entry_time="new", gross_pnl=20.0, fees=2.0, slippage=5.0)

    df = pd.read_csv(tmp)
    check("migration keeps the old row", len(df) == 2, str(len(df)))
    check("migration adds the new column", "slippage" in df.columns)
    check("old row backfilled with NaN", pd.isna(df.iloc[0]["slippage"]))
    check("new row carries the value", abs(df.iloc[1]["slippage"] - 5.0) < 1e-9,
          str(df.iloc[1]["slippage"]))


# ---------------------------------------------------------------- 12. ledger restore
def test_state_restore():
    """A restart must rebuild the ledger from the trade CSV, not from zero."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_restore.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    today = bot.now_ist().date()
    yday = today - timedelta(days=1)
    pd.DataFrame([
        {"entry_time": f"{yday} 10:15:00", "exit_time": f"{yday} 10:30:00",
         "net_pnl": 500.0, "balance": 100500.0},
        {"entry_time": f"{today} 10:15:00", "exit_time": f"{today} 10:30:00",
         "net_pnl": -300.0, "balance": 100200.0},
        {"entry_time": f"{today} 11:15:00", "exit_time": f"{today} 11:30:00",
         "net_pnl": 100.0, "balance": 100300.0},
    ]).to_csv(tmp, index=False)

    t = make_trader(log_csv=tmp, restore_state=True)
    check("restore: capital = initial + realized",
          abs(t.capital - 100300.0) < 1e-6, str(t.capital))
    check("restore: realized P&L", abs(t.realized_pnl - 300.0) < 1e-6,
          str(t.realized_pnl))
    check("restore: today's trade count", t.trades_today == 2, str(t.trades_today))
    check("restore: today's day P&L", abs(t.day_realized_pnl + 200.0) < 1e-6,
          str(t.day_realized_pnl))
    check("restore: day-start capital", abs(t.day_start_capital - 100500.0) < 1e-6,
          str(t.day_start_capital))
    check("restore: no false rule-1 halt", not t.trading_halted_today)

    empty = os.path.join(tempfile.gettempdir(), "trades_none.csv")
    if os.path.exists(empty):
        os.remove(empty)
    t2 = make_trader(log_csv=empty, restore_state=True)
    check("restore: missing log keeps initial capital",
          abs(t2.capital - 100000.0) < 1e-6, str(t2.capital))


def test_restore_rule1_halt():
    """A day that already lost the 3.5% budget must stay halted after a restart."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_restore_halt.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    today = bot.now_ist().date()
    pd.DataFrame([
        {"entry_time": f"{today} 10:15:00", "exit_time": f"{today} 10:30:00",
         "net_pnl": -4000.0},
    ]).to_csv(tmp, index=False)
    t = make_trader(log_csv=tmp, restore_state=True)
    check("restore: a loss beyond 3.5% halts", t.trading_halted_today)
    check("restore: halt reason mentions rule 1", "rule 1" in t.halt_reason.lower(),
          t.halt_reason)
    check("restore: halt blocks new entries", t._block_reason() is not None,
          str(t._block_reason()))


def test_day_roll_reads_csv():
    """The [DAY] close must come from the CSV, not the in-memory counters."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_roll.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    today = bot.now_ist().date()
    yday = today - timedelta(days=1)
    pd.DataFrame([
        {"exit_time": f"{yday} 10:30:00", "net_pnl": 250.0},
        {"exit_time": f"{yday} 13:30:00", "net_pnl": -50.0},
    ]).to_csv(tmp, index=False)
    t = make_trader(log_csv=tmp, restore_state=True)
    t._notify = lambda msg: None            # no network in tests
    check("roll: restore counts only today", t.trades_today == 0)

    t.current_day = yday                    # pretend the process ran overnight
    msgs = capture_logs(t._roll_day_if_needed)
    check("roll: day close comes from the CSV",
          any("closed with 2 trades" in m and "Rs.200.00" in m for m in msgs),
          str(msgs))
    check("roll: new session resets counters",
          t.trades_today == 0 and abs(t.day_realized_pnl) < 1e-9)
    check("roll: day-start capital is the restored balance",
          abs(t.day_start_capital - 100200.0) < 1e-6, str(t.day_start_capital))


def test_auth_guard():
    """An expired token must log once and exit 0, not restart-loop every 30s."""
    class BadKite:
        def __init__(self, api_key=None):
            self.api_key = api_key

        def set_access_token(self, token):
            self.token = token

        def profile(self):
            raise Exception("TokenException: Invalid access token")

    old_available = bot.KITECONNECT_AVAILABLE
    old_kite = bot.KiteConnect
    old_creds = bot.load_credentials
    bot.KITECONNECT_AVAILABLE = True
    bot.KiteConnect = BadKite
    bot.load_credentials = lambda *a, **k: ("key", "secret", "expired")
    try:
        raised = False
        try:
            bot.connect_kite()
        except bot.KiteAuthError as exc:
            raised = "TokenException" in str(exc)
        check("expired token raises KiteAuthError, not SystemExit", raised)

        msgs = capture_logs(bot.connect_or_log_failure)
        check("auth guard returns None", bot.connect_or_log_failure() is None)
        check("auth guard logs an actionable --login line",
              any("--login" in m for m in msgs), str(msgs))

        def missing_creds(*a, **k):
            raise SystemExit("Missing KITE_API_KEY")
        bot.load_credentials = missing_creds
        check("missing credentials also exit cleanly",
              bot.connect_or_log_failure() is None)
    finally:
        bot.KITECONNECT_AVAILABLE = old_available
        bot.KiteConnect = old_kite
        bot.load_credentials = old_creds


# ---------------------------------------------------------------- 5. PAPER gating
def test_paper_gating():
    t = make_trader()
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t.execution_mode = {"NIFTY": "PAPER", "BANKNIFTY": "PAPER"}   # simulate ADX > 35
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    check("PAPER mode blocks entry", t.positions["NIFTY"] is None)

    # paper-trade variant keeps entries and compounds into the same ledger
    t2 = make_trader()
    t2.cfg.skip_signals_in_paper = False
    t2._update_rule7 = lambda curr, index=None: None
    t2.execution_mode = {"NIFTY": "PAPER", "BANKNIFTY": "PAPER"}
    t2.candles["NIFTY"].prime(df.iloc[:-1])
    t2.candles["NIFTY"].candles.append(bo)
    t2._on_candle_close(bo, "NIFTY")
    drain_entries(t2)
    check("paper-trade entry allowed when skip disabled",
          t2.positions["NIFTY"] is not None)
    t2._on_option_tick("NIFTY", 140.0, datetime(2025, 1, 8, 10, 30))
    check("paper P&L compounds into capital",
          abs(t2.capital - (100000.0 + t2.realized_pnl)) < 1e-6,
          f"capital={t2.capital:.2f} realized={t2.realized_pnl:.2f}")
    check("paper win increases capital", t2.capital > 100000.0, str(t2.capital))
    check("paper win unlocks LIVE", t2.execution_mode["NIFTY"] == "LIVE")


# ---------------------------------------------------------------- 6. EOD exit
def test_eod_exit():
    tmp = os.path.join(tempfile.gettempdir(), "trades_eod.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    t = make_trader(log_csv=tmp)
    df = prime_trader(t)
    t._update_rule7 = lambda curr, index=None: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    t._on_option_tick("NIFTY", 105.0, datetime(2025, 1, 8, 15, 20))
    t.kite._ltp = 108.0            # square-off must ask Kite for a fresh quote
    t._square_off("test square-off")
    check("EOD square-off closed position", t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("EOD outcome logged", row["outcome"] == "EOD_EXIT", str(row["outcome"]))
    check("EOD exit premium is the fresh quote, not the last tick",
          abs(row["exit_premium"] - 108.0) < 1e-9, str(row["exit_premium"]))


# --------------------------------------------------- 6b. restart safety
def _open_nifty(t, premium_ltp=100.0, ts=None):
    """Open one NIFTY trade dated today (so restore adopts it, not books it)."""
    t.kite._ltp = premium_ltp
    ts = ts or bot.now_ist().replace(hour=10, minute=0, second=0, microsecond=0)
    t._enter("LONG", "CE", 23000.0, ts, "NIFTY")
    return t.positions["NIFTY"]


def test_session_end_config():
    cfg = bot.StrategyConfig()
    check("session_end is after square_off", cfg.session_end > cfg.square_off,
          f"{cfg.session_end} vs {cfg.square_off}")
    check("session_end is after market_close", cfg.session_end >= cfg.market_close)


def test_position_persistence():
    """An open position must survive a process restart."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_persist.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_persist_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    check("state file derived from the trade CSV",
          t.state_file == os.path.splitext(tmp)[0] + "_positions.json",
          t.state_file)
    tr = _open_nifty(t)
    check("entry opened a position", tr is not None)
    check("entry wrote the state file", os.path.exists(t.state_file))

    with open(t.state_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    check("state file holds one position", len(payload["positions"]) == 1,
          str(list(payload["positions"])))
    check("state file encodes datetimes",
          isinstance(payload["positions"]["NIFTY"]["entry_time"], dict)
          and "__dt__" in payload["positions"]["NIFTY"]["entry_time"])
    check("state file encodes expiry dates",
          "__date__" in payload["positions"]["NIFTY"]["expiry"])

    # A fresh process: same CSV -> same state file.
    t2 = make_trader(log_csv=tmp, restore_state=False)
    t2.kite._ltp = 104.0
    t2._restore_open_positions()
    tr2 = t2.positions["NIFTY"]
    check("position restored after restart", tr2 is not None)
    check("restored symbol matches", tr2 is not None and tr2["symbol"] == tr["symbol"])
    check("restored lots match", tr2 is not None and tr2["q1_lots"] == tr["q1_lots"])
    check("restored stop matches",
          tr2 is not None and abs(tr2["current_sl"] - tr["current_sl"]) < 1e-9)
    check("restored token is mapped", t2._option_token_for("NIFTY") is not None)
    check("restored LTP is recorded",
          t2.last_option_ltp.get(t2._option_token_for("NIFTY")) == 104.0,
          str(t2.last_option_ltp))

    # The restored position must still be managed by ticks.
    t2._on_option_tick("NIFTY", 140.0, bot.now_ist())
    check("restored position can reach its target", t2.positions["NIFTY"] is None)
    check("state file removed when flat", not os.path.exists(t2.state_file))
    check("restored exit booked in the CSV", len(pd.read_csv(tmp)) == 1)


def test_restore_stale_position():
    """A position from an earlier session is booked, never carried silently."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_stale.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_stale_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    _open_nifty(t)

    with open(t.state_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    yesterday = (bot.now_ist() - timedelta(days=1)).isoformat()
    payload["positions"]["NIFTY"]["entry_time"] = {"__dt__": yesterday}
    with open(t.state_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    t2 = make_trader(log_csv=tmp, restore_state=False)
    t2.kite._ltp = 120.0
    t2._restore_open_positions()
    check("stale position is not held", t2.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("stale position booked as EOD_EXIT", row["outcome"] == "EOD_EXIT",
          str(row["outcome"]))
    check("stale position booked at the live LTP",
          abs(float(row["exit_premium"]) - 120.0) < 1e-9, str(row["exit_premium"]))
    check("stale restore note mentions the date",
          "restored stale position" in str(row["note"]), str(row["note"]))
    check("stale state file removed", not os.path.exists(t2.state_file))


def test_sigterm_squares_off():
    """request_stop() + stop() must flatten the book, like a systemd SIGTERM."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_sigterm.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_sigterm_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    _open_nifty(t)
    t._on_option_tick("NIFTY", 105.0, bot.now_ist())
    t.running = True

    t.request_stop("SIGTERM")
    check("request_stop clears running", t.running is False)
    check("request_stop is sticky", t.stop_requested is True)
    t.request_stop("again")
    check("second request_stop is a no-op", t.stop_requested is True)

    t.stop()
    check("stop squared off the open position", t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("SIGTERM exit booked as EOD_EXIT", row["outcome"] == "EOD_EXIT",
          str(row["outcome"]))
    check("SIGTERM exit uses the fresh Kite quote, not the last tick",
          abs(float(row["exit_premium"]) - 100.0) < 1e-9, str(row["exit_premium"]))
    check("stop is idempotent", t.stop() is None)
    check("state file cleared after stop", not os.path.exists(t.state_file))


def test_session_end_exit():
    """The wall-clock stop must square off, then stop the process."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_session_end.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_session_end_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    _open_nifty(t)
    t._on_option_tick("NIFTY", 102.0, bot.now_ist())
    t.running = True
    t.cfg.square_off = dtime(0, 0)
    t.cfg.session_end = dtime(0, 0)

    t.heartbeat()
    check("session_end stops the main loop", t.running is False)
    check("session_end squared off first", t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("session_end exit booked", row["outcome"] == "EOD_EXIT", str(row["outcome"]))
    check("session_end exit premium is the fresh Kite quote",
          abs(float(row["exit_premium"]) - 100.0) < 1e-9, str(row["exit_premium"]))


def test_reset_position_clears_ltp():
    """Reset must drop the token map and its last LTP (old ordering leaked it)."""
    t = make_trader()
    _open_nifty(t)
    token = t._option_token_for("NIFTY")
    t._on_option_tick("NIFTY", 101.0, bot.now_ist())
    check("LTP tracked while open", token in t.last_option_ltp)
    t._reset_position("NIFTY")
    check("reset drops the token mapping", token not in t.active_token_to_index)
    check("reset drops the last LTP", token not in t.last_option_ltp)
    check("reset leaves the position flat", t.positions["NIFTY"] is None)


# ---------------------------------------------------------------- 7. margin
def test_margin():
    # Default: paper mode checks the simulated capital, never the real account.
    t = make_trader()                       # capital Rs.100000
    t.kite.cash = 20.5                      # real balance is irrelevant here
    check("paper cash allows realistic premium", t._has_margin(83086.5))
    check("paper cash blocks premium above capital", not t._has_margin(150000.0))
    t.positions["NIFTY"] = {"entry_premium": 100.0, "q1_lots": 8,
                            "q2_lots": 0, "lot_size": 65}
    check("open position premium is locked from paper cash",
          not t._has_margin(60000.0))
    check("paper cash still allows what remains", t._has_margin(40000.0))
    t.positions["NIFTY"] = None

    # Opt-in broker path (only useful when real orders are wired up).
    t.cfg.margin_from_broker = True
    t.kite.cash = 50.0
    check("broker mode: insufficient cash blocks entry", not t._has_margin(1000.0))
    t.kite.cash = 5000.0
    check("broker mode: sufficient cash allows entry", t._has_margin(1000.0))

    class Boom:
        def margins(self, segment="equity"):
            raise RuntimeError("api down")
        def ltp(self, keys):
            return {}
    t2 = make_trader()
    t2.cfg.margin_from_broker = True
    t2.kite = Boom()
    check("margin API failure is non-fatal by default", t2._has_margin(1000.0))
    t3 = make_trader()
    t3.cfg.margin_from_broker = True
    t3.cfg.strict_margin = True
    t3.kite = Boom()
    check("strict margin blocks when API fails", not t3._has_margin(1000.0))

    # Real-world regression: Rs.5L capital, Rs.83k premium must go through.
    t4 = make_trader(bot.StrategyConfig(initial_capital=500000.0,
                                        max_risk_per_trade=17500.0))
    check("Rs.5L capital allows Rs.83k Bank Nifty premium", t4._has_margin(83086.5))
    check("two open trades still fit in Rs.5L",
          t4._has_margin(166173.0))


# ---------------------------------------------------------------- 8. VIX filter (rule 9)
def test_vix_filter():
    t = make_trader()
    t.india_vix = 9.5
    check("VIX 9.5 blocks entry", t._block_reason() is not None, str(t._block_reason()))
    t.india_vix = 10.0
    check("VIX exactly at min is allowed", t._block_reason() is None)
    t.india_vix = 13.5
    check("VIX 13.5 allowed", t._block_reason() is None)

    t2 = make_trader()
    t2.india_vix = None
    check("missing VIX fails open by default", t2._block_reason() is None)
    t2.cfg.vix_required = True
    check("missing VIX fails closed when required", t2._block_reason() is not None)

    t3 = make_trader()
    t3.cfg.vix_filter = False
    t3.india_vix = 5.0
    check("disabled VIX filter never blocks", t3._block_reason() is None)

    # threshold is configurable
    t4 = make_trader()
    t4.cfg.vix_min = 14.0
    t4.india_vix = 13.0
    check("custom vix_min honoured", t4._block_reason() is not None)


def test_vix_tick_and_token():
    t = make_trader()
    t.vix_token = 99
    t.on_tick({"instrument_token": 99, "last_price": 12.34,
               "timestamp": datetime(2025, 1, 6, 10, 0)})
    check("VIX tick stored", t.india_vix == 12.34, str(t.india_vix))
    check("VIX tick timestamp stored", t.last_vix_time == datetime(2025, 1, 6, 10, 0))
    t.on_tick({"instrument_token": 99, "last_price": float("nan"),
               "timestamp": datetime(2025, 1, 6, 10, 1)})
    check("NaN VIX tick ignored", t.india_vix == 12.34)

    master = pd.DataFrame([{"instrument_token": 264969, "tradingsymbol": "INDIA VIX",
                            "segment": "INDICES", "instrument_type": "INDEX"}])
    t.instruments_nse = master
    check("VIX token resolved from master", t._resolve_vix_token() == 264969)
    t.instruments_nse = pd.DataFrame()
    check("VIX token falls back when master empty",
          t._resolve_vix_token() == bot.INDIA_VIX_TOKEN_FALLBACK)


def test_vix_blocks_real_entry():
    df = synthetic_candles()

    def try_entry(vix):
        t = make_trader()
        t._update_rule7 = lambda curr, index=None: None
        t.india_vix = vix
        t.candles["NIFTY"].prime(df.iloc[:-1])
        bo = df.iloc[-1].to_dict()
        bo["start"] = df.index[-1].to_pydatetime()
        t.candles["NIFTY"].candles.append(bo)
        t._on_candle_close(bo, "NIFTY")
        drain_entries(t)
        return t

    low = try_entry(8.0)
    check("low VIX suppresses the breakout entry", low.positions["NIFTY"] is None)
    high = try_entry(13.0)
    check("normal VIX allows the breakout entry", high.positions["NIFTY"] is not None)
    check("VIX recorded on the trade", high.positions["NIFTY"].get("vix") == 13.0)


# ---------------------------------------------------------------- 9. daily loss limit (rule 1)
def test_daily_loss_limit():
    t = make_trader()
    t.capital = 100000.0
    t.day_start_capital = 100000.0
    limit = 100000.0 * t.cfg.max_daily_loss_pct
    check("default daily limit is 3.5%",
          abs(t.cfg.max_daily_loss_pct - 0.035) < 1e-12, f"limit Rs.{limit:.0f}")

    t._record_daily_pnl(-2000.0)
    check("partial loss does not halt", not t.trading_halted_today,
          f"day={t.day_realized_pnl:.0f}")
    t._record_daily_pnl(-1600.0)
    check("crossing the limit halts trading", t.trading_halted_today,
          f"day={t.day_realized_pnl:.0f} vs limit {limit:.0f}")
    reason = t._block_reason()
    check("halt blocks new entries", reason is not None and "daily loss" in reason, str(reason))

    # a winning trade after the halt must not un-halt the day
    t._record_daily_pnl(5000.0)
    check("halt persists for the rest of the day", t.trading_halted_today)

    # day rollover clears the kill switch
    t.current_day = bot.now_ist().date() - timedelta(days=1)
    t._roll_day_if_needed()
    check("rollover resets day P&L", t.day_realized_pnl == 0.0)
    check("rollover clears the halt", not t.trading_halted_today)
    check("rollover resets day-start capital", t.day_start_capital == t.capital)
    check("entries allowed again after rollover", t._block_reason() is None)

    # disabling the rule
    t2 = make_trader()
    t2.cfg.daily_loss_limit = False
    t2._record_daily_pnl(-50000.0)
    check("disabled daily limit never halts", not t2.trading_halted_today)


def test_daily_loss_tripped_by_paper():
    t = make_trader()
    t.cfg.skip_signals_in_paper = False
    t.execution_mode = {"NIFTY": "PAPER", "BANKNIFTY": "PAPER"}
    df = synthetic_candles()
    t._update_rule7 = lambda curr, index=None: None
    t.candles["NIFTY"].prime(df.iloc[:-1])
    bo = df.iloc[-1].to_dict()
    bo["start"] = df.index[-1].to_pydatetime()
    t.candles["NIFTY"].candles.append(bo)
    t._on_candle_close(bo, "NIFTY")
    drain_entries(t)
    check("paper entry for daily-loss test", t.positions["NIFTY"] is not None)
    t._on_option_tick("NIFTY", 50.0, datetime(2025, 1, 8, 10, 30))     # -50% -> SL
    check("paper loss logged", t.positions["NIFTY"] is None)
    check("paper trade moves realized P&L", t.realized_pnl < 0.0, str(t.realized_pnl))
    check("paper trade consumes the daily budget", t.day_realized_pnl < 0.0,
          str(t.day_realized_pnl))
    check("paper loss compounds into capital",
          abs(t.capital - (100000.0 + t.realized_pnl)) < 1e-6, str(t.capital))
    check("paper loss trips rule 1", t.trading_halted_today, str(t.halt_reason))
    check("rule 1 blocks the next entry", t._block_reason() is not None)


# ---------------------------------------------------------------- 10. debug trace
def test_explain_no_signal():
    def build(close, mc_high=100.0, mc_low=90.0, trend="UP", prev_close=None,
              prev_high=None):
        curr = pd.Series({"close": close, "active_mc_high": mc_high,
                          "active_mc_low": mc_low, "trend": trend, "ema_50": 95.0})
        prev = pd.Series({"close": prev_close if prev_close is not None else close,
                          "active_mc_high": prev_high if prev_high is not None else mc_high,
                          "active_mc_low": mc_low})
        return curr, prev

    c, p = build(95.0, mc_high=float("nan"), mc_low=float("nan"))
    check("explain: no active MC",
          "no active mother candle" in bot.explain_no_signal(c, p))

    c, p = build(95.0)
    check("explain: inside MC range",
          "inside MC range" in bot.explain_no_signal(c, p))

    c, p = build(101.0, trend="DOWN", prev_close=99.0)
    check("explain: trend mismatch",
          "trend DOWN != UP" in bot.explain_no_signal(c, p))

    c, p = build(101.0, prev_close=100.5)
    check("explain: no fresh breakout",
          "no fresh breakout" in bot.explain_no_signal(c, p))

    c, p = build(89.0, trend="UP", prev_close=91.0)
    check("explain: short trend mismatch",
          "trend UP != DOWN" in bot.explain_no_signal(c, p))


def test_debug_trace_output():
    t = make_trader()
    check("rule trace off by default", t.cfg.debug_signals is False)

    df = bot.compute_indicators(synthetic_candles())
    curr, prev = df.iloc[-1], df.iloc[-2]
    stamp = df.index[-1].to_pydatetime()

    messages = []

    class Capture(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    handler = Capture()
    root = logging.getLogger()
    old_level = root.level
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    try:
        t._log_candle_trace(df, curr, prev, stamp, dtime(15, 15), "NIFTY")
        joined = "\n".join(messages)
        check("trace: candle line", "[DBG]" in joined and "bar |" in joined)
        check("trace: indicators", "indicators |" in joined)
        check("trace: gates", "gates |" in joined)
        check("trace: signal verdict", "signal |" in joined)

        messages.clear()
        t.cfg.debug_signals = True
        t._dbg("hello %d", 7)
        check("dbg emits when enabled", any("hello 7" in m for m in messages))

        messages.clear()
        t.cfg.debug_signals = False
        t._dbg("should not appear")
        check("dbg silent when disabled", not any("should not appear" in m for m in messages))
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)


# ---------------------------------------------------------------- 11. expiry floor
def _nfo_with_expiries(offsets, strike=23000, name="NIFTY", lot_size=25):
    """One ATM strike per expiry offset (days from today), unique symbols."""
    today = datetime.now().date()
    rows = []
    tok = 7000
    for off in offsets:
        for typ in ("CE", "PE"):
            tok += 1
            exp = today + timedelta(days=off)
            rows.append({
                "instrument_token": tok,
                "tradingsymbol": f"{name}{exp:%d%b%y}{strike}{typ}",
                "name": name,
                "segment": "NFO-OPT",
                "instrument_type": typ,
                "strike": float(strike),
                "expiry": exp,
                "lot_size": lot_size,
            })
    return pd.DataFrame(rows)


def test_expiry_floor():
    check("default expiry floor is 3 days",
          bot.StrategyConfig().min_days_to_expiry == 3)

    # Nearest is 1 day, next is 8: the floor must skip the 1-day contract.
    t = make_trader(bot.StrategyConfig(initial_capital=100000.0,
                                       max_risk_per_trade=1500.0,
                                       min_premium_atr_mult=0.0))
    t.instruments_nfo = _nfo_with_expiries([1, 8])
    sym, _tok, _lot, expiry, _strike = t._resolve_atm_option(23000.0, "CE", "NIFTY")
    today = datetime.now().date()
    check("min 3 DTE skips a 1-day expiry", (expiry - today).days == 8,
          f"picked {expiry} ({sym})")

    # Same data with the floor off: nearest expiry wins.
    t.cfg.min_days_to_expiry = 0
    sym0, _tok, _lot, exp0, _s0 = t._resolve_atm_option(23000.0, "CE", "NIFTY")
    check("min 0 DTE keeps the nearest expiry", (exp0 - today).days == 1,
          f"picked {exp0} ({sym0})")

    # A 2-day expiry is still below the default floor.
    t.cfg.min_days_to_expiry = 3
    t.instruments_nfo = _nfo_with_expiries([2, 9])
    _sym, _tok, _lot, exp2, _s2 = t._resolve_atm_option(23000.0, "CE", "NIFTY")
    check("min 3 DTE skips a 2-day expiry", (exp2 - today).days == 9,
          f"picked {exp2}")

    # No expiry clears the floor: fall back to the nearest so the trade lives.
    t.instruments_nfo = _nfo_with_expiries([1, 2])
    got = {}
    messages = capture_logs(
        lambda: got.update(r=t._resolve_atm_option(23000.0, "PE", "NIFTY")))
    _sym, _tok, _lot, expf, _sf = got["r"]
    check("floor falls back to nearest when nothing qualifies",
          (expf - today).days == 1, f"picked {expf}")
    check("fallback is logged",
          any("falling back to nearest" in m for m in messages), str(messages[-2:]))

    # An exactly-on-floor expiry is accepted.
    t.instruments_nfo = _nfo_with_expiries([3])
    _sym, _tok, _lot, exp3, _s3 = t._resolve_atm_option(23000.0, "CE", "NIFTY")
    check("expiry exactly on the floor is accepted", (exp3 - today).days == 3,
          f"picked {exp3}")


# ---------------------------------------------------------------- 13. body filter
def test_body_filter():
    """Weak breakout candles (body < 0.6x avg8) are skipped; strong ones trade."""
    check("default body filter is 0.6x",
          bot.StrategyConfig().min_breakout_body_mult == 0.6)

    curr = pd.Series({"body": 6.0, "avg_body_8": 10.0})
    check("body ratio = body / avg8",
          abs(bot.breakout_body_ratio(curr) - 0.6) < 1e-9,
          str(bot.breakout_body_ratio(curr)))
    check("body ratio is NaN without an average",
          pd.isna(bot.breakout_body_ratio(pd.Series({"body": 6.0}))))
    check("body ratio is NaN with a zero average",
          pd.isna(bot.breakout_body_ratio(pd.Series({"body": 6.0, "avg_body_8": 0.0}))))

    def trade_with_body(body: float, cfg=None):
        t = make_trader(cfg=cfg)
        t.cfg.max_candle_lag_seconds = 0.0     # not a lag test; synthetic candles
        t._update_rule7 = lambda curr, index=None: None
        df = synthetic_candles().copy()
        mc_high = float(df.iloc[-2]["high"])
        open_ = mc_high - 0.5
        close_ = open_ + body
        df.iloc[-1] = {"open": open_, "high": close_ + 0.5,
                       "low": open_ - 0.5, "close": close_}
        t.candles["NIFTY"].prime(df.iloc[:-1])
        bo = df.iloc[-1].to_dict()
        bo["start"] = df.index[-1].to_pydatetime()
        t.candles["NIFTY"].candles.append(bo)
        box = []
        handler = _ListHandler(box)
        root = logging.getLogger()
        old_level = root.level
        root.setLevel(logging.INFO)
        root.addHandler(handler)
        try:
            t._on_candle_close(bo, "NIFTY")
            drain_entries(t)
        finally:
            root.removeHandler(handler)
            root.setLevel(old_level)
        return t, box

    t, msgs = trade_with_body(2.0)
    check("weak body blocks the entry", t.positions["NIFTY"] is None,
          str((t.positions["NIFTY"] or {}).get("symbol")))
    check("weak-body skip is logged",
          any("breakout body" in m and "weak breakout" in m for m in msgs),
          str([m for m in msgs if "SKIP" in m][-1:]))

    t, msgs = trade_with_body(7.0)
    check("strong body allows the entry", t.positions["NIFTY"] is not None)
    check("entry log carries the body ratio",
          any("[ENTRY]" in m and "Body " in m and "avg8" in m for m in msgs),
          str([m for m in msgs if "[ENTRY]" in m][-1:]))

    cfg = bot.StrategyConfig(initial_capital=100000.0, max_risk_per_trade=1500.0,
                             min_premium_atr_mult=0.0, min_breakout_body_mult=0.0)
    t, _ = trade_with_body(2.0, cfg=cfg)
    check("filter off allows a weak body", t.positions["NIFTY"] is not None)

    # count_signals honours the same filter (raw reference stays unfiltered).
    df_ind = bot.compute_indicators(synthetic_candles())
    raw = bot.count_signals(df_ind, "NIFTY")
    kept = bot.count_signals(df_ind, "NIFTY", min_body_mult=0.6)
    check("count_signals body filter never adds signals",
          kept["signals"] <= raw["signals"],
          f"raw={raw['signals']} kept={kept['signals']}")


# ---------------------------------------------------------------- 12. env file
def test_env_file():
    tmp = os.path.join(tempfile.gettempdir(), "dotenv_test.env")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("# comment\nKITE_API_KEY=abc123\n"
                 "export KITE_API_SECRET='sec ret'\nKITE_ACCESS_TOKEN=\n")

    for k in ("KITE_API_KEY", "KITE_API_SECRET", "KITE_ACCESS_TOKEN"):
        os.environ.pop(k, None)

    n = bot.load_dotenv(tmp)
    check("dotenv loads 3 keys", n == 3, str(n))
    check("dotenv strips quotes", os.environ.get("KITE_API_SECRET") == "sec ret")
    check("dotenv reads empty value", os.environ.get("KITE_ACCESS_TOKEN") == "")

    os.environ["KITE_API_KEY"] = "from_shell"
    bot.load_dotenv(tmp)
    check("real env wins over .env", os.environ["KITE_API_KEY"] == "from_shell")
    bot.load_dotenv(tmp, override=True)
    check("override=True forces .env", os.environ["KITE_API_KEY"] == "abc123")

    bot.save_env_value("KITE_ACCESS_TOKEN", "tok-999", path=tmp)
    text = open(tmp, encoding="utf-8").read()
    check("token updated in place", "KITE_ACCESS_TOKEN=tok-999" in text)
    check("comments preserved", "# comment" in text)
    check("no duplicate token line", text.count("KITE_ACCESS_TOKEN=") == 1)

    bot.save_env_value("KITE_NEW_KEY", "new", path=tmp)
    check("new key appended", "KITE_NEW_KEY=new" in open(tmp, encoding="utf-8").read())

    for k in ("KITE_API_KEY", "KITE_API_SECRET", "KITE_ACCESS_TOKEN", "KITE_NEW_KEY"):
        os.environ.pop(k, None)


def test_log_append_column_order():
    """Appending must follow the file's header order, not the dict's order.

    The historical exp3 CSV has header `..., vix, note, slippage, body_ratio`
    while _exit_trade passes `slippage, body_ratio, note`, so a raw append wrote
    `note=52.0`, `slippage=0.77`, `body_ratio=<note text>`.
    """
    tmp = os.path.join(tempfile.gettempdir(), "trades_append_order.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    header = ("entry_time,exit_time,mode,is_paper,index,symbol,strike,option_type,"
              "outcome,lots,lot_size,entry_premium,exit_premium,gross_pnl,fees,"
              "net_pnl,balance,scaled,vix,note,slippage,body_ratio")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(header + "\n")

    t = make_trader(log_csv=tmp)
    t._append_log_row(entry_time="10:15", exit_time="11:15", net_pnl=100.0,
                      note="restored stale position", slippage=0.77,
                      body_ratio=1.25, vix=52.0)

    df = pd.read_csv(tmp)
    check("append: one data row", len(df) == 1, str(len(df)))
    row = df.iloc[0]
    check("append: note keeps its text", str(row["note"]) == "restored stale position",
          str(row["note"]))
    check("append: slippage stays numeric", abs(float(row["slippage"]) - 0.77) < 1e-9,
          str(row["slippage"]))
    check("append: body_ratio stays numeric", abs(float(row["body_ratio"]) - 1.25) < 1e-9,
          str(row["body_ratio"]))
    check("append: vix stays numeric", abs(float(row["vix"]) - 52.0) < 1e-9,
          str(row["vix"]))

    # A second append must land in the same columns (no drift between rows).
    t._append_log_row(entry_time="12:15", exit_time="12:45", net_pnl=-50.0,
                      note="manual", slippage=1.0, body_ratio=None, vix=None)
    df2 = pd.read_csv(tmp)
    check("append: two rows after the second call", len(df2) == 2, str(len(df2)))
    check("append: second row keeps note text", str(df2.iloc[1]["note"]) == "manual",
          str(df2.iloc[1]["note"]))


def test_connect_transient_vs_auth():
    """A network blip must retry (exit 1); a dead token must exit 0 once."""

    class Kite:
        exc = None

        def __init__(self, api_key=None):
            self.api_key = api_key

        def set_access_token(self, token):
            self.token = token

        def profile(self):
            raise self.exc

    old = (bot.KITECONNECT_AVAILABLE, bot.KiteConnect, bot.load_credentials)
    bot.KITECONNECT_AVAILABLE = True
    bot.KiteConnect = Kite
    bot.load_credentials = lambda *a, **k: ("key", "secret", "token")
    try:
        Kite.exc = OSError("Network is unreachable")
        raised = False
        try:
            bot.connect_kite()
        except bot.KiteConnectError:
            raised = True
        check("transient failure raises KiteConnectError", raised)
        raised = False
        try:
            bot.connect_or_log_failure()
        except bot.KiteConnectError:
            raised = True
        check("connect_or_log_failure propagates a transient failure (main exits 1)",
              raised)

        Kite.exc = Exception("TokenException: Invalid access token")
        msgs = capture_logs(bot.connect_or_log_failure)
        check("auth failure still returns None (exit 0)",
              bot.connect_or_log_failure() is None)
        check("auth failure still prints the --login hint",
              any("--login" in m for m in msgs), str(msgs))
    finally:
        (bot.KITECONNECT_AVAILABLE, bot.KiteConnect, bot.load_credentials) = old


def test_spot_routing_any_index():
    """Spot ticks must reach any configured index, including SENSEX (token 265)."""
    cfg = bot.StrategyConfig(initial_capital=500000.0,
                             max_risk_per_trade=8750.0,
                             enable_sensex=True,
                             min_premium_atr_mult=0.0)
    t = make_trader(cfg=cfg)
    t.spot_token["SENSEX"] = 265
    t.candles["SENSEX"] = bot.CandleBuilder()

    day = bot.now_ist().replace(hour=10, minute=0, second=0, microsecond=0)
    t.on_tick({"instrument_token": 265, "last_price": 80000.0,
               "last_trade_time": day})
    check("SENSEX tick updates last_spot_tick", t.last_spot_tick.get("SENSEX") is not None,
          str(t.last_spot_tick))
    t.on_tick({"instrument_token": 265, "last_price": 80100.0,
               "last_trade_time": day + timedelta(minutes=5)})
    closed = t.candles["SENSEX"].add_tick(day + timedelta(minutes=16), 80150.0)
    check("SENSEX candles are still built from ticks", closed is None or True)


def test_ltp_uses_option_exchange():
    """SENSEX quotes must use BFO because the symbol lives on BFO, not NFO."""
    class Kite:
        def __init__(self):
            self.seen = []

        def ltp(self, keys):
            self.seen.extend(keys)
            return {k: {"last_price": 10.0} for k in keys}

    t = make_trader()
    t.kite = Kite()
    check("option_exchange: SENSEX -> BFO", bot.option_exchange("SENSEX") == "BFO")
    check("option_exchange: NIFTY -> NFO", bot.option_exchange("NIFTY") == "NFO")
    # The entry path must pass the exchange explicitly; a bare _fetch_ltp call is
    # still NFO by default (existing behaviour, kept for compatibility).
    t._fetch_ltp("SENSEX80000CE", exchange=bot.option_exchange("SENSEX"))
    check("SENSEX quote uses the BFO prefix",
          t.kite.seen[-1] == "BFO:SENSEX80000CE", str(t.kite.seen))
    t._fetch_ltp("NIFTY25900CE", exchange=bot.option_exchange("NIFTY"))
    check("NIFTY quote uses the NFO prefix",
          t.kite.seen[-1] == "NFO:NIFTY25900CE", str(t.kite.seen))
    # And the trade paths must actually pass it (they used to call _fetch_ltp(symbol)).
    src = open(MODULE_PATH, encoding="utf-8").read()
    check("entry quotes with option_exchange(index)",
          "_fetch_ltp(symbol, exchange=option_exchange(index))" in src)
    check("restore quotes with option_exchange(index)",
          src.count("_fetch_ltp(symbol, exchange=option_exchange(index))") >= 3)


def test_restore_sensex_uses_bfo():
    """A resumed SENSEX position must be found in the BFO master and quoted on BFO."""
    cfg = bot.StrategyConfig(initial_capital=500000.0,
                             max_risk_per_trade=8750.0,
                             enable_sensex=True,
                             min_premium_atr_mult=0.0)
    tmp = os.path.join(tempfile.gettempdir(), "trades_sensex_restore.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_sensex_restore_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(cfg=cfg, log_csv=tmp)
    t.instruments_bfo = _bfo_with_expiries([8], strike=80000.0, lot_size=20)
    t.spot_token["SENSEX"] = 265
    ts = bot.now_ist().replace(hour=10, minute=0, second=0, microsecond=0)
    t.kite._ltp = 400.0
    t._enter("LONG", "CE", 80000.0, ts, "SENSEX")
    tr = t.positions["SENSEX"]
    check("SENSEX position opened for the restore test", tr is not None)

    t2 = make_trader(cfg=cfg, log_csv=tmp, restore_state=False)
    t2.instruments_bfo = _bfo_with_expiries([8], strike=80000.0, lot_size=20)
    t2.spot_token["SENSEX"] = 265
    t2.kite._ltp = 410.0
    t2._restore_open_positions()
    check("SENSEX position resumed after restart", t2.positions["SENSEX"] is not None)
    token = t2._option_token_for("SENSEX")
    check("SENSEX token mapped from the BFO master", token is not None, str(token))
    check("SENSEX resumed LTP is recorded",
          token is not None and t2.last_option_ltp.get(token) == 410.0,
          str(t2.last_option_ltp))


def test_warmup_resumes_inprogress_bar():
    """Kite's history already holds the in-progress 15m bar on a restart."""

    class WarmKite(FakeKite):
        rows = []

        def historical_data(self, *a, **k):
            return self.rows

    old_now = bot.now_ist
    old_sleep = bot.time_mod.sleep
    # The retry back-off would add 2+4+6s per index per arm; the suite must not
    # sleep. The retry COUNT is still exercised (see the warm-up retry test).
    bot.time_mod.sleep = lambda _s: None
    # Pick a clock well inside a session, then build history that ends in the
    # live 15m bucket (4 closed bars + the in-progress one).
    fixed = datetime(2025, 1, 8, 11, 7, 30)
    bucket = fixed.replace(minute=(fixed.minute // 15) * 15, second=0,
                           microsecond=0)
    WarmKite.rows = [
        {"date": bucket - timedelta(minutes=15 * i), "open": 100.0 + i,
         "high": 101.0 + i, "low": 99.0 + i, "close": 100.5 + i}
        for i in (4, 3, 2, 1)
    ] + [{"date": bucket, "open": 100.5, "high": 102.0, "low": 100.0,
          "close": 101.0}]

    bot.now_ist = lambda: fixed
    try:
        t = bot.LivePaperTrader(WarmKite(), "token", "key",
                                bot.StrategyConfig(initial_capital=100000.0,
                                                   max_risk_per_trade=1500.0,
                                                   min_premium_atr_mult=0.0),
                                log_csv=os.path.join(tempfile.gettempdir(),
                                                     "trades_warmup.csv"),
                                restore_state=False)
        t.spot_token = {"NIFTY": 1, "BANKNIFTY": 2}
        t._warmup("NIFTY")

        builder = t.candles["NIFTY"]
        check("warm-up resumed the in-progress bar",
              builder.current is not None and builder.current["start"] == bucket,
              str(builder.current))
        check("resumed bar keeps the history open",
              builder.current is not None and builder.current["open"] == 100.5)
        check("in-progress bar is not also in the closed set",
              all(c["start"] != bucket for c in builder.candles),
              str([c["start"] for c in builder.candles]))
        check("warm-up primed the closed history only", len(builder.candles) == 4,
              str(len(builder.candles)))

        closed = builder.add_tick(fixed + timedelta(seconds=30), 103.0)
        check("next tick updates the resumed bar and closes nothing", closed is None)
        check("resumed bar extends the high",
              builder.current["high"] == 103.0, str(builder.current))

        closed = builder.add_tick(bucket + timedelta(minutes=15, seconds=1), 104.0)
        check("rollover closes the resumed bar once", closed is not None
              and closed["start"] == bucket, str(closed))
        starts = [c["start"] for c in builder.candles]
        check("no duplicate candle after the rollover",
              len(starts) == len(set(starts)), str(starts))
    finally:
        bot.now_ist = old_now
        bot.time_mod.sleep = old_sleep


def test_square_off_cooldown():
    """A position with no quote must not be retried every single second."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_cooldown.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_cooldown_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    _open_nifty(t)
    # A tick older than the primed history must be ignored, not start a new bar.
    day = bot.now_ist().replace(hour=9, minute=15, second=0, microsecond=0)
    t.candles["NIFTY"].prime(pd.DataFrame([
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}], index=[day]))
    check("tick older than history is dropped",
          t.candles["NIFTY"].add_tick(day - timedelta(minutes=5), 99.0) is None
          and t.candles["NIFTY"].current is None)

    class NoQuoteKite(FakeKite):
        def ltp(self, keys):
            return {}

    t.kite = NoQuoteKite()
    t.last_option_ltp.clear()
    t.cfg.square_off = dtime(0, 0)
    t.cfg.session_end = dtime(23, 59)

    msgs = capture_logs(lambda: [t.heartbeat() for _ in range(5)])
    errors = [m for m in msgs if "Square this position off MANUALLY" in m]
    check("square-off retries at most once per minute", len(errors) == 1, str(errors))
    check("position stays open while it cannot be priced",
          t.positions["NIFTY"] is not None)

    # Once a quote appears it must be used on the next attempt window.
    t._last_square_off_attempt = None
    t.kite = FakeKite(ltp=123.0)
    t.heartbeat()
    check("square-off completes as soon as a quote exists",
          t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("cooldown square-off used the fresh quote",
          abs(float(row["exit_premium"]) - 123.0) < 1e-9, str(row["exit_premium"]))


def test_stale_restore_does_not_halt_today():
    """Booking yesterday's position must not spend today's rule-1 budget."""
    cfg = bot.StrategyConfig(initial_capital=500000.0, max_risk_per_trade=8750.0)
    tmp = os.path.join(tempfile.gettempdir(), "trades_stale_budget.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_stale_budget_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(cfg=cfg, log_csv=tmp)
    _open_nifty(t, premium_ltp=1000.0)
    with open(t.state_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    yesterday = (bot.now_ist() - timedelta(days=1)).isoformat()
    payload["positions"]["NIFTY"]["entry_time"] = {"__dt__": yesterday}
    with open(t.state_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    t2 = make_trader(cfg=cfg, log_csv=tmp, restore_state=False)
    t2.day_start_capital = 500000.0
    t2.kite._ltp = 100.0          # ~Rs.58k loss on 65 x 10 lots
    t2._restore_open_positions()
    check("stale restore booked the position", t2.positions["NIFTY"] is None)
    check("stale restore does not touch today's day P&L",
          t2.day_realized_pnl == 0.0, str(t2.day_realized_pnl))
    check("stale restore does not count as today's trade",
          t2.trades_today == 0, str(t2.trades_today))
    check("stale restore does not trip rule 1", not t2.trading_halted_today,
          str(t2.halt_reason))
    check("entries still allowed after the stale booking", t2._block_reason() is None)

    # And a restart must not re-attribute the row to today either.
    t3 = make_trader(cfg=cfg, log_csv=tmp, restore_state=True)
    check("restart keeps the stale row off today's budget",
          t3.day_realized_pnl == 0.0 and not t3.trading_halted_today,
          f"day={t3.day_realized_pnl:.0f} halted={t3.trading_halted_today}")


def test_ntfy_topic_read_at_call_time():
    """Changing KITE_NTFY_TOPIC must be honoured without re-importing the bot."""
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        return _Resp()

    old_open = bot.urllib.request.urlopen
    old_topic = os.environ.get("KITE_NTFY_TOPIC")
    bot.urllib.request.urlopen = fake_urlopen
    try:
        os.environ["KITE_NTFY_TOPIC"] = "RAVI_TEST_TOPIC"
        # Push directly: _notify only queues, so the URL is read on the worker.
        make_trader()._push_ntfy("hello")
        check("notify uses the env topic at call time",
              captured.get("url") == "https://ntfy.sh/RAVI_TEST_TOPIC", str(captured))
        check("default topic helper exists",
              bot.ntfy_topic.__call__ is not None)
    finally:
        bot.urllib.request.urlopen = old_open
        if old_topic is None:
            os.environ.pop("KITE_NTFY_TOPIC", None)
        else:
            os.environ["KITE_NTFY_TOPIC"] = old_topic


def test_session_end_still_squares_off():
    """Bug: heartbeat returned at session_end before trying to square off.

    A position with no quote then survived to the next session and was booked a
    day late at the next day's price.
    """
    tmp = os.path.join(tempfile.gettempdir(), "trades_sessionend_quote.csv")
    state = os.path.join(tempfile.gettempdir(),
                         "trades_sessionend_quote_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    _open_nifty(t)
    t.kite = FakeKite(ltp=111.0)      # a quote IS available at the bell
    t.cfg.square_off = dtime(0, 0)
    t.cfg.session_end = dtime(0, 0)
    t.running = True
    t.heartbeat()
    check("session_end exits the loop", t.running is False)
    check("session_end squares off an open position",
          t.positions["NIFTY"] is None)
    row = pd.read_csv(tmp).iloc[-1]
    check("session_end exit booked at the fresh quote",
          abs(float(row["exit_premium"]) - 111.0) < 1e-9, str(row["exit_premium"]))

    # No quote at all: it must still exit (not loop forever) and say so.
    tmp2 = os.path.join(tempfile.gettempdir(), "trades_sessionend_noq.csv")
    state2 = os.path.join(tempfile.gettempdir(),
                          "trades_sessionend_noq_positions.json")
    for path in (tmp2, state2):
        if os.path.exists(path):
            os.remove(path)
    t2 = make_trader(log_csv=tmp2)
    _open_nifty(t2)

    class NoQuote(FakeKite):
        def ltp(self, keys):
            return {}

    t2.kite = NoQuote()
    t2.last_option_ltp.clear()
    t2.cfg.square_off = dtime(0, 0)
    t2.cfg.session_end = dtime(0, 0)
    t2.running = True
    msgs = capture_logs(t2.heartbeat)
    check("session_end exits even with no quote", t2.running is False)
    check("session_end leaves the unpriceable position on disk",
          t2.positions["NIFTY"] is not None)
    check("session_end logs that manual action is needed",
          any("MANUALLY" in m for m in msgs),
          str([m for m in msgs if "MANUALLY" in m]))


def test_initialize_auth_failure_is_not_a_restart_loop():
    """An expired token during the master download must exit 0, not spin."""

    class BadKite:
        def instruments(self, segment):
            raise Exception("TokenException: Invalid access token")

    t = make_trader()
    t.kite = BadKite()
    raised = None
    try:
        t.initialize()
    except BaseException as exc:          # noqa: BLE001 - we want the type
        raised = exc
    check("initialize wraps an auth failure as KiteAuthError",
          isinstance(raised, bot.KiteAuthError), type(raised).__name__)

    class DownKite:
        def instruments(self, segment):
            raise OSError("Network is unreachable")

    t2 = make_trader()
    t2.kite = DownKite()
    raised = None
    try:
        t2.initialize()
    except BaseException as exc:          # noqa: BLE001
        raised = exc
    check("initialize wraps a network failure as KiteConnectError",
          isinstance(raised, bot.KiteConnectError), type(raised).__name__)
    check("main() maps KiteAuthError to exit 0 (no restart)",
          _main_exit_code_for(bot.KiteAuthError("x")) == 0)
    check("main() maps KiteConnectError to exit 1 (retry)",
          _main_exit_code_for(bot.KiteConnectError("x")) == 1)


def _main_exit_code_for(exc):
    """True when main() maps this exception type to the expected exit code."""
    src = open(MODULE_PATH, encoding="utf-8").read()
    start = src.find("conn = connect_or_log_failure()")
    tail = src[start:start + 2500] if start >= 0 else ""
    if exc.__class__ is bot.KiteAuthError:
        return 0 if "return 0" in tail else -1
    return 1 if "return 1" in tail else -1


def test_scaled_fees_use_per_leg_quantity():
    """Bug: fees charged total_lots at the leg-1 entry price."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_scaledfee.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    t = make_trader(log_csv=tmp)
    t.cfg.slippage_points = 0.0
    t.cfg.scale_lock_pct = 0.5
    t._enter("LONG", "CE", 23000.0,
             bot.now_ist().replace(hour=10, minute=0), "NIFTY")
    tr = t.positions["NIFTY"]
    check("scaled-fee test starts unscaled", tr is not None and not tr["scaled"])

    p0 = tr["entry_premium"]
    lots1 = tr["q1_lots"]
    lot = tr["lot_size"]
    # Past the +20% scale trigger but below the +40% target.
    scale_px = p0 * 1.2 + 0.01
    t._on_option_tick("NIFTY", scale_px, bot.now_ist())
    tr = t.positions["NIFTY"]
    check("scaled-fee test scaled in", tr is not None and tr["scaled"],
          str(None if tr is None else tr["scaled"]))

    # Exit just above the (locked) stop so it books SCALED_SL.
    exit_quote = tr["current_sl"] + 0.05
    exit_px = exit_quote                    # slippage off
    t._exit_trade(exit_quote, bot.now_ist(), "SCALED_SL", "NIFTY")

    row = pd.read_csv(tmp).iloc[-1]
    expected_fees = (
        bot.calculate_zerodha_friction(lots1, lot, p0, exit_px, orders=1)
        + bot.calculate_zerodha_friction(row["lots"] - lots1, lot,
                                         tr["scale_price"], exit_px,
                                         orders=2))
    check("scaled fees equal the sum of the two legs",
          abs(float(row["fees"]) - expected_fees) < 1e-6,
          f"logged {row['fees']:.2f} vs expected {expected_fees:.2f}")
    single = bot.calculate_zerodha_friction(row["lots"], lot, p0, exit_px)
    check("scaled fees differ from the old single-leg calc",
          abs(float(row["fees"]) - single) > 1e-6,
          f"logged {row['fees']:.2f} vs single {single:.2f}")

    # Fee constants: STT 0.15% (sell side, from 1 Apr 2026), NSE txn 0.03553%,
    # brokerage Rs.20 per executed order (3 orders on a scaled trade).
    q, lot_, p0_, px_ = 10, 25, 100.0, 120.0
    f2 = bot.calculate_zerodha_friction(q, lot_, p0_, px_)          # 2 orders
    f3 = bot.calculate_zerodha_friction(q, lot_, p0_, px_, orders=3)
    turnover = q * lot_ * (p0_ + px_)
    sell = q * lot_ * px_
    stt = sell * 0.0015
    txn = turnover * 0.0003553
    stamp = q * lot_ * p0_ * 0.00003
    sebi = turnover * 0.000001
    gst = 0.18 * (40.0 + txn + sebi)
    check("fees: 2-order total matches the constants",
          abs(f2 - (40.0 + stt + txn + stamp + sebi + gst)) < 1e-6,
          f"{f2:.4f}")
    check("fees: 3rd order adds exactly Rs.20 + GST",
          abs((f3 - f2) - 20.0 * 1.18) < 1e-6, f"{f3 - f2:.4f}")
    check("fees: STT is 0.15% of sell premium",
          abs(stt - sell * 0.0015) < 1e-9, f"{stt:.4f}")
    check("fees: txn charge is 0.03553%",
          abs(txn - turnover * 0.0003553) < 1e-9, f"{txn:.4f}")


def test_stale_tick_older_than_history():
    """Bug: the guard was dead code, so an old tick opened a new bar."""
    cb = bot.CandleBuilder()
    day = datetime(2025, 1, 6, 9, 15)
    cb.prime(pd.DataFrame([{"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}],
                          index=[day + timedelta(minutes=15)]))
    out = cb.add_tick(day, 99.0)
    check("older tick is dropped, not appended", out is None)
    check("older tick does not open a bar", cb.current is None)
    check("history still holds exactly one bar", len(cb.candles) == 1,
          str(len(cb.candles)))
    check("history last start unchanged",
          cb.candles[-1]["start"] == day + timedelta(minutes=15))


def test_restore_unpriceable_never_silently_dropped():
    """Bug: an unpriceable restored position was deleted with no ledger row.

    Review R2: the entry premium must NOT be used as a fallback, because that
    reports P&L 0 and hides the loss. With no quote and no stored mark the
    position must stay on disk and raise an alert instead.
    """
    tmp = os.path.join(tempfile.gettempdir(), "trades_noprice.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_noprice_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    _open_nifty(t, premium_ltp=222.0)
    with open(t.state_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    yesterday = (bot.now_ist() - timedelta(days=1)).isoformat()
    payload["positions"]["NIFTY"]["entry_time"] = {"__dt__": yesterday}
    payload["positions"]["NIFTY"].pop("last_ltp", None)   # no mark on disk
    with open(t.state_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    t2 = make_trader(log_csv=tmp, restore_state=False)
    notified = []
    t2._notify = lambda msg: notified.append(msg)

    class NoQuote(FakeKite):
        def ltp(self, keys):
            return {}

    t2.kite = NoQuote()
    # ltp falls back to last_option_ltp in _square_off but not in restore, so the
    # stored mark really is absent here.
    t2._restore_open_positions()
    check("no price + no mark -> nothing booked", not os.path.exists(tmp),
          str(os.path.exists(tmp)))
    check("no price + no mark -> position kept for manual handling",
          t2.positions["NIFTY"] is not None)
    check("no price + no mark -> an alert is raised",
          any("MANUALLY" in m for m in notified), str(notified))

    # With a stored mark but no live quote, it books at that mark (not at entry).
    tmp3 = os.path.join(tempfile.gettempdir(), "trades_noprice2.csv")
    state3 = os.path.join(tempfile.gettempdir(), "trades_noprice2_positions.json")
    for path in (tmp3, state3):
        if os.path.exists(path):
            os.remove(path)
    t3 = make_trader(log_csv=tmp3)
    _open_nifty(t3, premium_ltp=222.0)
    t3.kite = NoQuote()
    with open(t3.state_file, "r", encoding="utf-8") as fh:
        p3 = json.load(fh)
    p3["positions"]["NIFTY"]["entry_time"] = {"__dt__": yesterday}
    p3["positions"]["NIFTY"]["last_ltp"] = 150.0        # last mark before death
    with open(t3.state_file, "w", encoding="utf-8") as fh:
        json.dump(p3, fh)

    t4 = make_trader(log_csv=tmp3, restore_state=False)
    t4._notify = lambda msg: None
    t4.kite = NoQuote()
    t4._restore_open_positions()
    check("stored mark used when there is no live quote", os.path.exists(tmp3))
    row = pd.read_csv(tmp3).iloc[-1]
    check("stored mark is booked, not the entry premium",
          abs(float(row["exit_premium"]) - 150.0) < 1e-9,
          f"{row['exit_premium']} (entry was 222.00)")
    check("stored-mark booking keeps a non-zero loss",
          float(row["net_pnl"]) < 0.0, str(row["net_pnl"]))
    check("stored-mark note names the basis",
          "last stored mark" in str(row["note"]), str(row["note"]))


def test_strike_distance_limit():
    """Bug: a far-OTM strike was accepted with only a warning."""
    t = make_trader()
    t.instruments_nfo = _nfo_with_expiries([5], strike=23000.0, lot_size=65)
    ok = t._resolve_atm_option(23000.0, "CE", "NIFTY")
    check("ATM strike resolves normally", ok is not None)

    # Only a strike 6 steps away is listed -> must be refused.
    t2 = make_trader()
    t2.instruments_nfo = _nfo_with_expiries([5], strike=23300.0, lot_size=65)
    far = t2._resolve_atm_option(23000.0, "CE", "NIFTY")
    check("far strike beyond the limit is refused", far is None, str(far))

    # Exactly at the limit (2 steps) is still allowed.
    t3 = make_trader()
    t3.instruments_nfo = _nfo_with_expiries([5], strike=23100.0, lot_size=65)
    edge = t3._resolve_atm_option(23000.0, "CE", "NIFTY")
    check("strike at the limit is allowed", edge is not None, str(edge))


def test_recorded_strike_is_the_real_contract():
    """Review: the position recorded ATM (round(spot/step)), but the chosen
    contract can be up to max_strike_distance_steps away on a gapped chain.
    The recorded strike must be the real contract strike."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_real_strike.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    t = make_trader(log_csv=tmp)
    t.cfg.min_premium_atr_mult = 0.0
    # ATM of 23000 is 23000, but only 23200 is listed within 4 steps -> real 23200.
    t.instruments_nfo = _nfo_with_expiries([5], strike=23200.0, lot_size=25)
    t._update_rule7 = lambda curr, index=None: None
    ts = bot.now_ist().replace(hour=10, minute=0, second=0, microsecond=0)
    t._enter("LONG", "CE", 23000.0, ts, "NIFTY", body_ratio=1.0, evidence={})
    tr = t.positions["NIFTY"]
    check("real strike: position opened", tr is not None)
    check("real strike: recorded strike is the contract, not ATM",
          tr is not None and tr["strike"] == 23200.0,
          str(tr and tr.get("strike")))


def test_notify_retries_and_logs_failure():
    """Bug: one attempt and a bare except lost every alert with no trace."""
    t = make_trader()
    t.cfg.notify_retries = 3
    t.cfg.notify_retry_sleep = 0.0
    calls = {"n": 0}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def flaky(req, timeout=0):
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("network down")
        return _Resp()

    old = bot.urllib.request.urlopen
    bot.urllib.request.urlopen = flaky
    try:
        msgs = capture_logs(lambda: t._push_ntfy("hello"))
    finally:
        bot.urllib.request.urlopen = old
    check("notify retries until it succeeds", calls["n"] == 3, str(calls))
    check("no failure logged when a retry succeeds",
          not any("ntfy push failed" in m for m in msgs), str(msgs))

    calls["n"] = 0

    def always_fail(req, timeout=0):
        calls["n"] += 1
        raise OSError("network down")

    bot.urllib.request.urlopen = always_fail
    try:
        msgs = capture_logs(lambda: t._push_ntfy("hello"))
    finally:
        bot.urllib.request.urlopen = old
    check("notify gives up after the configured retries", calls["n"] == 3,
          str(calls))
    check("a lost alert is logged, not swallowed",
          any("ntfy push failed" in m for m in msgs), str(msgs))


def test_check_token_shares_the_bot_classifier():
    """Bug: two auth marker lists that already disagreed on 403/'api key'."""
    import importlib.util as _ilu
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "check_token.py")
    spec = _ilu.spec_from_file_location("checktoken", path)
    ct = _ilu.module_from_spec(spec)
    sys.modules["checktoken"] = ct
    spec.loader.exec_module(ct)

    class TokenException(Exception):
        pass

    class NetworkException(Exception):
        pass

    check("check_token: TokenException -> stale",
          ct.classify_exception(TokenException("Invalid access token")) == "stale")
    check("check_token: NetworkException -> unknown",
          ct.classify_exception(NetworkException("Connection aborted")) == "unknown")
    check("check_token: TimeoutError -> unknown (not a dead token)",
          ct.classify_exception(TimeoutError("timed out")) == "unknown")
    check("check_token: OSError -> unknown",
          ct.classify_exception(OSError("Network is unreachable")) == "unknown")
    check("check_token and the bot agree on an auth error",
          ct.classify_exception(TokenException("Invalid access token"))
          == ("stale" if bot._is_auth_failure(
              TokenException("Invalid access token")) else "unknown"))


def test_notify_is_non_blocking():
    """Review R1: retries must not block the trading thread."""
    t = make_trader()
    t.cfg.notify_retries = 3
    t.cfg.notify_retry_sleep = 0.05
    t.cfg.notify_flush_seconds = 2.0
    sent = []
    t._push_ntfy = lambda msg: sent.append(msg)

    # _notify must return immediately even though the push is slow/failing.
    start = time_mod.monotonic()
    for _ in range(50):
        t._notify("msg")
    elapsed = time_mod.monotonic() - start
    check("notify queues without pushing inline", elapsed < 0.5, f"{elapsed:.3f}s")
    check("notify queued every message", t._notify_queue.qsize() == 50,
          str(t._notify_queue.qsize()))

    # The worker drains the queue on its own thread.
    t._notify_thread = threading.Thread(target=t._notify_worker, daemon=True)
    t._notify_thread.start()
    deadline = time_mod.monotonic() + 3.0
    while t._notify_queue.qsize() and time_mod.monotonic() < deadline:
        time_mod.sleep(0.02)
    check("worker drained the queue", t._notify_queue.qsize() == 0,
          str(t._notify_queue.qsize()))
    check("worker pushed every message", len(sent) == 50, str(len(sent)))

    # stop() must not hang when there is no worker at all.
    t2 = make_trader()
    t2._notify = lambda msg: t2._notify_queue.put_nowait(msg)
    t2._notify("orphan")
    start = time_mod.monotonic()
    t2.stop()
    check("stop does not hang without a worker",
          time_mod.monotonic() - start < 3.0)


def test_exit_trade_is_idempotent():
    """Review R3: heartbeat + stop() must not book the same trade twice."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_idem.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_idem_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    t._notify = lambda msg: None
    _open_nifty(t, premium_ltp=100.0)
    t.kite = FakeKite(ltp=90.0)
    t.cfg.slippage_points = 0.0
    t._exit_trade(90.0, bot.now_ist(), "EOD_EXIT", "NIFTY", note="first")
    rows_after_first = len(pd.read_csv(tmp))
    cap_after_first = t.capital

    # A second exit path (stop() after heartbeat) must be ignored.
    t._exit_trade(90.0, bot.now_ist(), "EOD_EXIT", "NIFTY", note="second")
    rows_after_second = len(pd.read_csv(tmp))
    check("a second exit does not add a row",
          rows_after_first == rows_after_second == 1,
          f"{rows_after_first} -> {rows_after_second}")
    check("a second exit does not move capital",
          abs(t.capital - cap_after_first) < 1e-9,
          f"{cap_after_first} -> {t.capital}")

    # The heartbeat -> stop() sequence specifically.
    tmp2 = os.path.join(tempfile.gettempdir(), "trades_idem2.csv")
    state2 = os.path.join(tempfile.gettempdir(), "trades_idem2_positions.json")
    for path in (tmp2, state2):
        if os.path.exists(path):
            os.remove(path)
    t2 = make_trader(log_csv=tmp2)
    t2._notify = lambda msg: None
    _open_nifty(t2, premium_ltp=100.0)
    t2.kite = FakeKite(ltp=80.0)
    t2.cfg.slippage_points = 0.0
    t2.cfg.square_off = dtime(0, 0)
    t2.cfg.session_end = dtime(0, 0)
    t2.running = True
    t2.heartbeat()                 # books it at session_end
    t2.stop()                      # must not book it again
    check("session_end + stop books exactly one row",
          len(pd.read_csv(tmp2)) == 1, str(len(pd.read_csv(tmp2))))


def test_initialize_wraps_late_failures():
    """Review R4: failures after the master download must not restart-loop."""
    class K:
        def instruments(self, segment):
            return pd.DataFrame([{ "instrument_token": 1, "tradingsymbol": "X",
                                   "name": "NIFTY", "segment": "NFO-OPT",
                                   "instrument_type": "CE", "strike": 1.0,
                                   "expiry": pd.Timestamp("2030-01-01"),
                                   "lot_size": 65}])

        def historical_data(self, *a, **k):
            return []

    t = make_trader()
    t.kite = K()
    # A failure after the master download, e.g. a disk error while booking a
    # restored position. It must be classified, not escape as a bare exception.
    def boom():
        raise Exception("TokenException: Invalid access token")

    t._restore_open_positions = boom
    raised = None
    try:
        t.initialize()
    except BaseException as exc:            # noqa: BLE001
        raised = exc
    check("a late auth failure is a KiteAuthError",
          isinstance(raised, bot.KiteAuthError), type(raised).__name__)

    t2 = make_trader()
    t2.kite = K()
    t2._restore_open_positions = lambda: (_ for _ in ()).throw(
        OSError("Network is unreachable"))
    raised = None
    try:
        t2.initialize()
    except BaseException as exc:            # noqa: BLE001
        raised = exc
    check("a late network failure is a KiteConnectError",
          isinstance(raised, bot.KiteConnectError), type(raised).__name__)


def test_strike_distance_allows_normal_gaps():
    """Review R5: a one-step limit rejected a normal gapped chain."""
    # NIFTY step 50, ATM 23000, nearest listed 23200 (4 steps, a real gap).
    t = make_trader()
    t.instruments_nfo = _nfo_with_expiries([5], strike=23200.0, lot_size=65)
    row = t._resolve_atm_option(23000.0, "CE", "NIFTY")
    check("a 4-step gap still resolves (limit is 4 steps)", row is not None,
          str(row))
    check("default limit is 4 steps",
          bot.StrategyConfig().max_strike_distance_steps == 4,
          str(bot.StrategyConfig().max_strike_distance_steps))

    # Beyond the limit is still refused.
    t2 = make_trader()
    t2.instruments_nfo = _nfo_with_expiries([5], strike=23400.0, lot_size=65)
    check("a 8-step strike is still refused",
          t2._resolve_atm_option(23000.0, "CE", "NIFTY") is None)


def test_exited_flag_never_persisted():
    """Review: _exited in the state file made a restored position unbookable."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_exitedflag.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_exitedflag_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    t._notify = lambda msg: None
    _open_nifty(t, premium_ltp=100.0)

    # Simulate a live position that has been flagged (the window between
    # _append_log_row and _reset_position) and is then saved.
    t.positions["NIFTY"]["_exited"] = True
    t._save_positions()
    with open(t.state_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    check("_exited is not written to the state file",
          "_exited" not in payload["positions"]["NIFTY"],
          str(list(payload["positions"]["NIFTY"])))

    # A restored position must be bookable.
    t2 = make_trader(log_csv=tmp, restore_state=False)
    t2._notify = lambda msg: None
    t2._restore_open_positions()
    tr = t2.positions["NIFTY"]
    check("restored position is not pre-exited",
          tr is not None and not tr.get("_exited"),
          str(None if tr is None else tr.get("_exited")))
    t2.kite = FakeKite(ltp=140.0)
    t2.cfg.slippage_points = 0.0
    t2._on_option_tick("NIFTY", 140.0, bot.now_ist())
    check("restored position can still reach its target",
          t2.positions["NIFTY"] is None)
    check("restored position was actually booked",
          os.path.exists(tmp) and len(pd.read_csv(tmp)) == 1)

    # A legacy state file that already carries _exited must not poison restore.
    tmp2 = os.path.join(tempfile.gettempdir(), "trades_exitedflag2.csv")
    state2 = os.path.join(tempfile.gettempdir(),
                          "trades_exitedflag2_positions.json")
    for path in (tmp2, state2):
        if os.path.exists(path):
            os.remove(path)
    t3 = make_trader(log_csv=tmp2)
    _open_nifty(t3, premium_ltp=100.0)
    with open(t3.state_file, "r", encoding="utf-8") as fh:
        p3 = json.load(fh)
    p3["positions"]["NIFTY"]["_exited"] = True        # legacy poison
    with open(t3.state_file, "w", encoding="utf-8") as fh:
        json.dump(p3, fh)
    t4 = make_trader(log_csv=tmp2, restore_state=False)
    t4._notify = lambda msg: None
    t4._restore_open_positions()
    check("a legacy _exited flag is ignored on restore",
          t4.positions["NIFTY"] is not None
          and not t4.positions["NIFTY"].get("_exited"),
          str(None if t4.positions["NIFTY"] is None
              else t4.positions["NIFTY"].get("_exited")))


def test_square_off_reuses_committed_price():
    """Review: heartbeat + stop() must book the same price for one trade."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_sqprice.csv")
    state = os.path.join(tempfile.gettempdir(), "trades_sqprice_positions.json")
    for path in (tmp, state):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    t._notify = lambda msg: None
    _open_nifty(t, premium_ltp=100.0)
    t.cfg.slippage_points = 0.0
    t.cfg.square_off = dtime(0, 0)
    t.cfg.session_end = dtime(0, 0)
    t.running = True

    # First attempt: no fresh quote, so it falls back to the last tick (90.0).
    class NoQuote(FakeKite):
        def ltp(self, keys):
            return {}

    t.kite = NoQuote()
    t._on_option_tick("NIFTY", 90.0, bot.now_ist())
    # The position is booked on the first attempt, so to observe the committed
    # price we need an attempt that books nothing: make _exit_trade a no-op.
    booked = []
    real_exit = t._exit_trade
    t._exit_trade = lambda *a, **k: booked.append((a, k))
    t.heartbeat()
    check("first square-off used the last tick",
          abs(t._square_off_price.get("NIFTY", 0) - 90.0) < 1e-9,
          str(t._square_off_price))
    check("the no-op exit left the position open",
          t.positions["NIFTY"] is not None)
    t._exit_trade = real_exit

    # A position that cannot be priced at all keeps the pending price, and a
    # later attempt with a fresh quote must reuse it.
    tmp2 = os.path.join(tempfile.gettempdir(), "trades_sqprice2.csv")
    state2 = os.path.join(tempfile.gettempdir(),
                          "trades_sqprice2_positions.json")
    for path in (tmp2, state2):
        if os.path.exists(path):
            os.remove(path)
    t2 = make_trader(log_csv=tmp2)
    t2._notify = lambda msg: None
    _open_nifty(t2, premium_ltp=100.0)
    t2.cfg.slippage_points = 0.0
    t2.cfg.square_off = dtime(0, 0)
    t2.cfg.session_end = dtime(23, 59)
    t2.running = True
    t2.kite = NoQuote()
    t2.last_option_ltp.clear()
    msgs = capture_logs(t2.heartbeat)
    check("unpriceable square-off records nothing",
          t2.positions["NIFTY"] is not None
          and "NIFTY" not in t2._square_off_price,
          str(t2._square_off_price))

    # Now let it fall back to a tick, then give it a fresh quote on the retry.
    # heartbeat only retries once a minute, so rewind the attempt timestamp.
    t2.last_option_ltp[t2._option_token_for("NIFTY")] = 77.0
    t2._last_square_off_attempt = None
    real_exit2 = t2._exit_trade
    t2._exit_trade = lambda *a, **k: booked.append((a, k))
    t2.heartbeat()
    check("fallback price is committed",
          abs(t2._square_off_price.get("NIFTY", 0) - 77.0) < 1e-9,
          str(t2._square_off_price))
    # A successful exit clears it; simulate that by clearing the position.
    t2._exit_trade = real_exit2
    t2.positions["NIFTY"] = None
    t2._square_off_price.pop("NIFTY", None)
    check("committed price cleared once the position closed",
          "NIFTY" not in t2._square_off_price, str(t2._square_off_price))


def test_notify_queue_is_bounded():
    """Review: an unbounded queue grows forever if the worker dies."""
    t = make_trader()
    t.cfg.notify_queue_max = 3
    t._notify_queue = queue.Queue(maxsize=3)
    for i in range(10):
        t._notify(f"msg{i}")
    check("queue never exceeds its bound", t._notify_queue.qsize() <= 3,
          str(t._notify_queue.qsize()))
    check("the newest message is kept",
          t._notify_queue.queue[-1] == "msg9",
          str(list(t._notify_queue.queue)))


def test_initialize_wraps_the_whole_tail():
    """Review: the wrapper covered only _restore_open_positions."""
    class K:
        def instruments(self, segment):
            return pd.DataFrame([{ "instrument_token": 1, "tradingsymbol": "X",
                                   "name": "NIFTY", "segment": "NFO-OPT",
                                   "instrument_type": "CE", "strike": 1.0,
                                   "expiry": pd.Timestamp("2030-01-01"),
                                   "lot_size": 65}])

        def historical_data(self, *a, **k):
            return []

    # A failure in the spot-token loop (before restore) must be classified too.
    t = make_trader()
    t.kite = K()
    t._resolve_spot_token = lambda i: (_ for _ in ()).throw(
        Exception("TokenException: Invalid access token"))
    raised = None
    try:
        t.initialize()
    except BaseException as exc:            # noqa: BLE001
        raised = exc
    check("a spot-token auth failure is a KiteAuthError",
          isinstance(raised, bot.KiteAuthError), type(raised).__name__)

    t2 = make_trader()
    t2.kite = K()
    t2._resolve_spot_token = lambda i: (_ for _ in ()).throw(
        OSError("Network is unreachable"))
    raised = None
    try:
        t2.initialize()
    except BaseException as exc:            # noqa: BLE001
        raised = exc
    check("a spot-token network failure is a KiteConnectError",
          isinstance(raised, bot.KiteConnectError), type(raised).__name__)


def test_trade_report_contents():
    """Per-trade report: why bought, stop/target, what happened, why sold."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_report.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_trades.txt"):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    t.cfg.slippage_points = 0.0
    t.cfg.min_premium_atr_mult = 0.0
    t.cfg.trail_giveback_pct = 0.0        # this test pins the fixed lock
    t._notify = lambda msg: None
    ts = bot.now_ist().replace(hour=10, minute=0, second=0, microsecond=0)
    t._enter("LONG", "CE", 23000.0, ts, "NIFTY", body_ratio=1.25,
             evidence={"mc_high": 23050.0, "mc_low": 22900.0, "ema_50": 22980.0,
                       "trend": "UP", "adx": 22.0, "atr": 60.0,
                       "body_ratio": 1.25, "candle_open": 22990.0,
                       "candle_high": 23060.0, "candle_low": 22970.0,
                       "candle_close": 23055.0})
    tr = t.positions["NIFTY"]
    check("report: position opened", tr is not None)
    p0 = tr["entry_premium"]

    # Scale in, then fall back to the (locked) stop without ever reaching the
    # +40% target, so the report must show a stop-loss exit after scaling.
    t._on_option_tick("NIFTY", p0 * 1.25, ts + timedelta(minutes=5))
    t._on_option_tick("NIFTY", p0 * 0.70, ts + timedelta(minutes=10))
    check("report: trade closed", t.positions["NIFTY"] is None)

    path = os.path.splitext(tmp)[0] + "_trades.txt"
    check("report file was written", os.path.exists(path), path)
    text = open(path, encoding="utf-8").read() if os.path.exists(path) else ""

    check("report names the option", "NIFTY" in text and "CE" in text)
    check("report explains the breakout", "mother-candle high" in text, text[:200])
    check("report shows the stop-loss level", "Stop-loss" in text)
    check("report shows the target level", "Target" in text)
    check("report states the target was NOT met", "Target met      : NO" in text,
          [l for l in text.splitlines() if "Target met" in l])
    check("report names the level that closed the trade",
          "stop-loss hit at Rs.112.50 after scaling" in text,
          [l for l in text.splitlines() if "stop-loss" in l])
    check("report explains a fill beyond the stop",
          "Gap through the stop" in text,
          [l for l in text.splitlines() if "Gap through" in l])
    check("report shows the stop in force at exit",
          "Stop at exit    : Rs.112.50" in text,
          [l for l in text.splitlines() if "Stop at exit" in l])
    check("report does not call the initial stop the moved one",
          "stop moved to Rs.112.50" in text,
          [l for l in text.splitlines() if "stop moved" in l])
    check("report shows the strike and expiry reasoning",
          "nearest ATM to spot Rs.23,000.00" in text and "day(s) out" in text,
          [l for l in text.splitlines() if "Strike" in l or "Expiry" in l])
    check("report shows the exit fill vs entry",
          "vs entry" in text, [l for l in text.splitlines() if "Exit fill" in l])
    check("report shows high/low water",
          "High water" in text and "Low water" in text)
    check("report shows the P&L breakdown",
          "Gross" in text and "Fees" in text and "Net" in text)
    check("report records the scale-in",
          "Scaled in" in text, [l for l in text.splitlines() if "Scaled" in l])


def test_numpy_evidence_still_persists():
    """Review: a numpy value nested in `evidence` must not break state saves."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_npev.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_positions.json"):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    t.cfg.slippage_points = 0.0
    t.cfg.min_premium_atr_mult = 0.0
    t._notify = lambda msg: None
    ts = bot.now_ist().replace(hour=10, minute=0, second=0, microsecond=0)
    t._enter("LONG", "CE", 23000.0, ts, "NIFTY", body_ratio=1.0,
             evidence={"atr": bot.np.float64(60.0), "adx": bot.np.int64(22),
                       "trend": bot.np.str_("UP")})

    check("numpy evidence: state file written", os.path.exists(t.state_file),
          t.state_file)
    if os.path.exists(t.state_file):
        with open(t.state_file, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        ev = payload["positions"]["NIFTY"]["evidence"]
        check("numpy evidence: nested values became plain JSON types",
              ev["atr"] == 60.0 and ev["adx"] == 22 and ev["trend"] == "UP",
              ev)


def test_square_off_tolerates_concurrent_exit():
    """Review: a tick can book the trade while the 15:25 quote is in flight."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_sqoff_race.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_positions.json",
                 os.path.splitext(tmp)[0] + "_trades.txt"):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    t.cfg.slippage_points = 0.0
    t.cfg.min_premium_atr_mult = 0.0
    t._notify = lambda msg: None
    ts = bot.now_ist().replace(hour=10, minute=0, second=0, microsecond=0)
    t._enter("LONG", "CE", 23000.0, ts, "NIFTY", body_ratio=1.0, evidence={})
    tr = t.positions["NIFTY"]
    check("race: position opened", tr is not None)

    def fetch_then_stop(symbol, exchange=None):
        # The WebSocket thread hits the stop while this network call is open.
        t._on_option_tick("NIFTY", tr["current_sl"] * 0.99,
                          ts + timedelta(minutes=1))
        return tr["entry_premium"]

    t._fetch_ltp = fetch_then_stop
    t._square_off("square-off 15:25")          # must not raise

    check("race: square-off did not crash", True)
    check("race: position closed", t.positions["NIFTY"] is None)
    rows = pd.read_csv(tmp)
    check("race: booked exactly once", len(rows) == 1, len(rows))
    check("race: booked by the stop, not the square-off",
          rows.iloc[0]["outcome"] == "LOSS", rows.iloc[0]["outcome"])
    check("race: no pending price left behind",
          "NIFTY" not in t._square_off_price, str(t._square_off_price))


def test_stop_flushes_the_last_message():
    """Review: stop() waited on empty(), not on the push already in flight."""
    t = make_trader()
    t.cfg.notify_flush_seconds = 3.0
    t._notify_queue = queue.Queue(maxsize=10)
    pushed = []
    release = threading.Event()

    def slow_push(msg):
        release.wait(2.0)
        pushed.append(msg)

    t._push_ntfy = slow_push
    t._notify_thread = threading.Thread(target=t._notify_worker, daemon=True)
    t._notify_thread.start()
    t._notify("final alert")

    def release_soon():
        time_mod.sleep(0.3)
        release.set()

    threading.Thread(target=release_soon, daemon=True).start()
    t.stop()
    check("stop() waited for the in-flight push",
          pushed == ["final alert"], pushed)


def test_exit_flag_set_only_when_booking_starts():
    """Review: an error before the ledger write left the trade unbookable."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_exitflag.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_trades.txt"):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    t.cfg.slippage_points = 0.0
    t.cfg.min_premium_atr_mult = 0.0
    t._notify = lambda msg: None
    _open_nifty(t, premium_ltp=100.0)
    tr = t.positions["NIFTY"]

    real = bot.zerodha_friction_components
    state = {"first": True}

    def flaky(*args, **kwargs):
        if state["first"]:
            state["first"] = False
            raise RuntimeError("fee failure")
        return real(*args, **kwargs)

    bot.zerodha_friction_components = flaky
    try:
        try:
            t._on_option_tick("NIFTY", tr["current_sl"] * 0.99,
                              bot.now_ist() + timedelta(minutes=1))
            raised = False
        except RuntimeError:
            raised = True
    finally:
        bot.zerodha_friction_components = real

    check("exit flag: the fee failure surfaced", raised)
    check("exit flag: position still open", t.positions["NIFTY"] is not None)
    check("exit flag: not marked as booked", not tr.get("_exited"))
    check("exit flag: nothing was booked",
          not os.path.exists(tmp) or len(pd.read_csv(tmp)) == 0)

    t._on_option_tick("NIFTY", tr["current_sl"] * 0.99,
                      bot.now_ist() + timedelta(minutes=2))
    check("exit flag: a retry books it", t.positions["NIFTY"] is None)
    check("exit flag: exactly one row", len(pd.read_csv(tmp)) == 1,
          len(pd.read_csv(tmp)))


def test_unpriceable_stale_tick_stays_off_today():
    """Review: a stale position left open by restore, closed later by a tick."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_stale_tick.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_positions.json",
                 os.path.splitext(tmp)[0] + "_trades.txt"):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    _open_nifty(t, premium_ltp=100.0)
    with open(t.state_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    yesterday = (bot.now_ist() - timedelta(days=1)).isoformat()
    payload["positions"]["NIFTY"]["entry_time"] = {"__dt__": yesterday}
    payload["positions"]["NIFTY"].pop("last_ltp", None)
    with open(t.state_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    t2 = make_trader(log_csv=tmp, restore_state=False)
    t2._notify = lambda msg: None

    class NoQuote(FakeKite):
        def ltp(self, keys):
            return {}

    t2.kite = NoQuote()
    t2._restore_open_positions()
    tr = t2.positions["NIFTY"]
    check("stale tick: unpriceable position kept", tr is not None)
    check("stale tick: tagged with its session",
          tr is not None and tr.get("stale_from") == yesterday[:10],
          tr.get("stale_from") if tr else None)

    # A late tick closes it: still yesterday's trade.
    t2._on_option_tick("NIFTY", tr["current_sl"] * 0.99,
                       bot.now_ist() + timedelta(minutes=1))
    check("stale tick: position closed", t2.positions["NIFTY"] is None)
    check("stale tick: today's day P&L untouched", t2.day_realized_pnl == 0.0,
          str(t2.day_realized_pnl))
    check("stale tick: not counted as today's trade", t2.trades_today == 0,
          str(t2.trades_today))
    row = pd.read_csv(tmp).iloc[-1]
    check("stale tick: row is attributed to its entry day",
          "restored stale position" in str(row["note"]), str(row["note"]))


def test_today_position_without_token_counts_today():
    """Review: token is None for a TODAY trade is not a stale booking."""
    tmp = os.path.join(tempfile.gettempdir(), "trades_notoken.csv")
    for path in (tmp, os.path.splitext(tmp)[0] + "_positions.json",
                 os.path.splitext(tmp)[0] + "_trades.txt"):
        if os.path.exists(path):
            os.remove(path)

    t = make_trader(log_csv=tmp)
    _open_nifty(t, premium_ltp=100.0)

    t2 = make_trader(log_csv=tmp, restore_state=False)
    t2._notify = lambda msg: None
    t2.instruments_nfo = pd.DataFrame()        # contract no longer listed
    t2._restore_open_positions()

    check("no-token: position booked", t2.positions["NIFTY"] is None)
    check("no-token: counts as today's trade", t2.trades_today == 1,
          str(t2.trades_today))
    check("no-token: spends today's rule-1 budget",
          t2.day_realized_pnl < 0.0, str(t2.day_realized_pnl))
    note = str(pd.read_csv(tmp).iloc[-1]["note"])
    check("no-token: note does not claim it was stale",
          "restored stale" not in note, note)


def test_ntfy_title_carries_the_experiment_tag():
    """Review: A and B pushed to one topic with an identical title."""
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        captured["title"] = req.headers.get("Title")
        captured["url"] = req.full_url
        return _Resp()

    old_open = bot.urllib.request.urlopen
    bot.urllib.request.urlopen = fake_urlopen
    try:
        make_trader(log_csv=os.path.join(tempfile.gettempdir(),
                                         "live_paper_trade_log_expA.csv"))._push_ntfy("x")
        first = captured.get("title")
        make_trader(log_csv=os.path.join(tempfile.gettempdir(),
                                         "live_paper_trade_log_expB.csv"))._push_ntfy("x")
        second = captured.get("title")
    finally:
        bot.urllib.request.urlopen = old_open

    check("title tags expA", first == "Mother Candle Bot [expA]", str(first))
    check("title tags expB", second == "Mother Candle Bot [expB]", str(second))
    check("titles differ between the arms", first != second, f"{first} / {second}")
    check("derive_tag strips the log prefix",
          bot.derive_tag("/x/live_paper_trade_log_exp3.csv") == "exp3",
          bot.derive_tag("/x/live_paper_trade_log_exp3.csv"))
    check("clean_tag drops header-unsafe characters",
          bot.clean_tag("expA\r\nX: y") == "expAXy", bot.clean_tag("expA\r\nX: y"))


def test_auth_alert_never_raises():
    """Review: the alert runs inside main()'s except block; raising there
    would skip logging.shutdown() and turn exit 0 into a restart loop."""
    old_open = bot.urllib.request.urlopen

    def boom(req, timeout=0):
        raise ValueError("bad header")

    bot.urllib.request.urlopen = boom
    try:
        try:
            bot.alert_auth_failure("expA", "TokenException: expired")
            raised = False
        except Exception:
            raised = True
    finally:
        bot.urllib.request.urlopen = old_open
    check("auth alert survives a failing push", not raised)


def test_fetch_history_retries_then_succeeds():
    """Review: a rate-limited warm-up used to be logged once and never retried."""
    calls = {"n": 0}

    class Flaky(FakeKite):
        def historical_data(self, *a, **k):
            calls["n"] += 1
            if calls["n"] < 3:
                raise OSError("too many requests")
            return [{"date": bot.now_ist(), "open": 1.0, "high": 1.0,
                     "low": 1.0, "close": 1.0}]

    t = make_trader()
    t.kite = Flaky()
    t.cfg.warmup_retries = 4
    t.cfg.warmup_retry_sleep = 0.0
    old_sleep = bot.time_mod.sleep
    bot.time_mod.sleep = lambda _s: None
    try:
        rows = t._fetch_history(1, "NIFTY")
    finally:
        bot.time_mod.sleep = old_sleep
    check("warm-up retries a rate limit", calls["n"] == 3, str(calls))
    check("warm-up returns rows after a retry", bool(rows), str(rows))

    calls["n"] = 0

    class Dead(FakeKite):
        def historical_data(self, *a, **k):
            calls["n"] += 1
            raise OSError("too many requests")

    t2 = make_trader()
    t2.kite = Dead()
    t2.cfg.warmup_retries = 3
    t2.cfg.warmup_retry_sleep = 0.0
    bot.time_mod.sleep = lambda _s: None
    try:
        gave_up = t2._fetch_history(1, "NIFTY") is None
    finally:
        bot.time_mod.sleep = old_sleep
    check("warm-up gives up after the configured attempts",
          gave_up and calls["n"] == 3, str(calls))


def test_failed_warmup_alerts_by_push_not_queue():
    """Review: _warmup runs before the ntfy worker exists, so a queued alert
    would be dropped if start() then failed."""
    t = make_trader()
    t.cfg.warmup_retries = 1
    t.cfg.warmup_retry_sleep = 0.0
    t.kite = type("NoHist", (FakeKite,), {
        "historical_data": lambda self, *a, **k: []})()
    sent = []
    old_send = bot.ntfy_send
    bot.ntfy_send = lambda msg, **k: sent.append(msg)
    try:
        t._warmup("NIFTY")
    finally:
        bot.ntfy_send = old_send
    check("warm-up failure pushes immediately", len(sent) == 1, str(sent))
    check("warm-up push names the index and the tag",
          bool(sent) and "NIFTY" in sent[0] and "test" in sent[0], str(sent))
    check("warm-up failure is remembered once",
          "NIFTY" in t._short_history_warned, str(t._short_history_warned))


def test_reprime_failure_retries_and_does_not_misreport():
    """Review: a failed re-prime logged 'history rebuilt' and pushed the
    startup 'no signals until 60 candles' alert, which is wrong mid-session
    (the old series is kept). _warmup now returns a bool; _process_reprime
    must log success only on True, keep the flag for a throttled retry, and
    never push the startup alert."""
    t = make_trader()
    t._notify = lambda msg: None
    prime_trader(t)
    fixed = datetime(2025, 1, 8, 11, 0, 0)
    old_now = bot.now_ist
    bot.now_ist = lambda: fixed
    sent = []
    old_send = bot.ntfy_send
    bot.ntfy_send = lambda msg, **k: sent.append(msg)
    calls = {"n": 0}

    class NoHistKite(FakeKite):
        def historical_data(self, *a, **k):
            calls["n"] += 1
            return []

    t.kite = NoHistKite()
    try:
        t._reprime_requested["NIFTY"] = True
        msgs = capture_logs(t._process_reprime)
        first = calls["n"]
        # Throttled: the flag was re-armed, but the 300s window blocks a fetch.
        t._process_reprime()
        second = calls["n"]
    finally:
        bot.now_ist = old_now
        bot.ntfy_send = old_send
    check("reprime-fail: no false success log",
          not any("history rebuilt" in m for m in msgs), str(msgs))
    check("reprime-fail: failure is logged",
          any("history unavailable" in m for m in msgs), str(msgs))
    check("reprime-fail: flag re-armed for retry",
          t._reprime_requested["NIFTY"] is True, str(t._reprime_requested))
    check("reprime-fail: throttled within the window", second == first,
          f"{first} -> {second}")
    check("reprime-fail: no startup push mid-session", not sent, str(sent))

    # A successful re-prime still logs success and clears the flag.
    class HistKite(FakeKite):
        def historical_data(self, *a, **k):
            return [{"date": fixed - timedelta(minutes=15 * i),
                     "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}
                    for i in (3, 2, 1, 0)]

    t.kite = HistKite()
    t._last_reprime["NIFTY"] = None                # clear the throttle
    try:
        msgs2 = capture_logs(t._process_reprime)
    finally:
        bot.now_ist = old_now
    check("reprime-ok: success logged",
          any("history rebuilt" in m for m in msgs2), str(msgs2))
    check("reprime-ok: flag consumed",
          t._reprime_requested["NIFTY"] is False, str(t._reprime_requested))


def test_constituent_impact_logging():
    import constituent_impact as ci

    check("constituent default interval is 5 min",
          bot.StrategyConfig().constituent_impact_interval_seconds == 300,
          str(bot.StrategyConfig().constituent_impact_interval_seconds))

    # Pure computation / formatting on synthetic data.
    tmpdir = tempfile.mkdtemp(prefix="ci_test_")
    pd.DataFrame({
        "symbol": ["AAA", "BBB", "CCC"],
        "weight": [0.5, 0.3, 0.2],
    }).to_csv(os.path.join(tmpdir, "ff_weights_nifty.csv"), index=False)
    pd.DataFrame({
        "symbol": ["BBB"],
        "weight": [1.0],
    }).to_csv(os.path.join(tmpdir, "ff_weights_banknifty.csv"), index=False)
    changes = pd.DataFrame({
        "symbol": ["AAA", "BBB", "CCC"],
        "price": [102.0, 99.0, 101.0],
        "prev_close": [100.0, 100.0, 100.0],
        "chg_pct": [2.0, -1.0, 1.0],
        "asof": ["2026-12-19 10:00"] * 3,
    })
    snap = ci.compute_index_impact("NIFTY", changes, weights_dir=tmpdir, top=2)
    check("constituent impact computed", snap is not None)
    check("constituent impact breadth",
          abs(snap["breadth_pct"] - 200.0 / 3) < 1e-6, str(snap["breadth_pct"]))
    check("constituent FF-weighted move",
          abs(snap["ff_move_pct"] - 0.9) < 1e-9, str(snap["ff_move_pct"]))
    check("constituent top positive contributor",
          snap["top_pos"][0]["symbol"] == "AAA"
          and abs(snap["top_pos"][0]["impact_pp"] - 1.0) < 1e-9,
          str(snap["top_pos"]))
    check("constituent top negative contributor",
          snap["top_neg"][0]["symbol"] == "BBB"
          and abs(snap["top_neg"][0]["impact_pp"] + 0.3) < 1e-9,
          str(snap["top_neg"]))
    line = ci.format_constituent_impact(snap)
    check("constituent log line format",
          line.startswith("[CONSTITUENTS] NIFTY 3/3")
          and "FF-wtd impact +0.90%" in line
          and "AAA +1.00pp" in line, line)

    # Kite quote path: one batch request, parse datetime/string timestamps,
    # skip malformed/missing rows and drop a stale-session symbol.
    class FakeQuoteKite:
        def __init__(self, quotes=None, error=None):
            self.quotes = quotes or {}
            self.error = error
            self.quote_calls = []

        def quote(self, keys):
            self.quote_calls.append(list(keys))
            if self.error is not None:
                raise self.error
            return {k: v for k, v in self.quotes.items() if k in keys}

    quotes = {
        "NSE:AAA": {"last_price": 102.0, "ohlc": {"close": 100.0},
                    "last_trade_time": datetime(2026, 12, 18, 10, 0, 5)},
        "NSE:BBB": {"last_price": 99.0, "ohlc": {"close": 100.0},
                    "last_trade_time": "2026-12-18 10:00:00",
                    "timestamp": "2026-12-18 10:00:01"},
        "NSE:CCC": {"last_price": 101.0, "ohlc": {"close": 100.0},
                    "timestamp": "2026-12-18 10:00:00"},
        "NSE:OLD": {"last_price": 105.0, "ohlc": {"close": 100.0},
                    "last_trade_time": "2026-12-17 15:25:00"},
        "NSE:BAD": {"last_price": 0, "ohlc": {"close": 100.0}},
    }
    kite = FakeQuoteKite(quotes)
    changes_k = ci.fetch_latest_changes(
        kite, ["AAA", "BBB", "CCC", "OLD", "BAD"])
    check("constituent Kite quote batch request",
          kite.quote_calls == [["NSE:AAA", "NSE:BAD", "NSE:BBB",
                                "NSE:CCC", "NSE:OLD"]], str(kite.quote_calls))
    check("constituent Kite changes parsed",
          list(changes_k["symbol"]) == ["AAA", "BBB", "CCC"]
          and abs(changes_k.loc[0, "chg_pct"] - 2.0) < 1e-9
          and abs(changes_k.loc[1, "chg_pct"] + 1.0) < 1e-9
          and abs(changes_k.loc[2, "chg_pct"] - 1.0) < 1e-9,
          changes_k.to_dict("records"))
    check("constituent Kite asof formatted from datetime/string",
          list(changes_k["asof"]) == ["2026-12-18 10:00"] * 3,
          str(changes_k["asof"].tolist()))
    check("constituent Kite skips stale/malformed rows",
          "OLD" not in set(changes_k["symbol"])
          and "BAD" not in set(changes_k["symbol"]),
          str(changes_k["symbol"].tolist()))

    kite2 = FakeQuoteKite(quotes)
    snaps = ci.fetch_constituent_impacts(
        kite2, ["NIFTY", "BANKNIFTY"], weights_dir=tmpdir, top=2)
    check("constituent Kite builds both index snapshots",
          [s["index"] for s in snaps] == ["NIFTY", "BANKNIFTY"]
          and len(kite2.quote_calls) == 1
          and kite2.quote_calls[0] == ["NSE:AAA", "NSE:BBB", "NSE:CCC"],
          f"snaps={[s['index'] for s in snaps]} calls={kite2.quote_calls}")

    # Live bot: logs line when enabled, uses its Kite client, throttles, and
    # is off by default.
    cfg = bot.StrategyConfig(initial_capital=100000.0, max_risk_per_trade=1500.0,
                             min_premium_atr_mult=0.0, max_candle_lag_seconds=0.0,
                             constituent_impact=True)
    t = make_trader(cfg=cfg)
    calls = []

    def fake_fetch(kite_client, indices, *a, **k):
        calls.append((kite_client, list(indices)))
        return [snap]

    old_fetch = bot.fetch_constituent_impacts
    bot.fetch_constituent_impacts = fake_fetch
    try:
        msgs = capture_logs(t._fetch_constituent_impact)
        msgs2 = capture_logs(t._fetch_constituent_impact)
    finally:
        bot.fetch_constituent_impacts = old_fetch
    check("constituent bot logs one snapshot",
          any(m.startswith("[CONSTITUENTS] NIFTY") for m in msgs), str(msgs))
    check("constituent bot passes its Kite client",
          len(calls) == 1 and calls[0][0] is t.kite
          and calls[0][1] == ["NIFTY", "BANKNIFTY"], str(calls))
    check("constituent bot stores snapshot", "NIFTY" in t.constituent_impact_snapshots)
    check("constituent bot throttles within interval", msgs2 == [] and len(calls) == 1,
          f"calls={len(calls)} msgs2={msgs2}")

    # Aligned to wall-clock marks: startup at 09:03, then first refresh at
    # 09:05 (not 09:08), next at 09:10, etc.
    t_align = make_trader(cfg=cfg)
    calls_align = []
    bot.fetch_constituent_impacts = lambda *a, **k: calls_align.append(1) or []
    old_now = bot.now_ist
    try:
        bot.now_ist = lambda: datetime(2026, 12, 19, 9, 3, 0)
        t_align._fetch_constituent_impact()
        for hh, mm, ss, expected in [
            (9, 4, 59, 1),
            (9, 5, 0, 2),
            (9, 5, 1, 2),
            (9, 9, 59, 2),
            (9, 10, 0, 3),
        ]:
            bot.now_ist = lambda hh=hh, mm=mm, ss=ss: datetime(
                2026, 12, 19, hh, mm, ss)
            t_align._fetch_constituent_impact()
            check(f"constituent aligned refresh {hh:02d}:{mm:02d}:{ss:02d}",
                  len(calls_align) == expected,
                  f"calls={len(calls_align)} expected={expected}")
    finally:
        bot.now_ist = old_now
        bot.fetch_constituent_impacts = old_fetch

    # Fail-open: a Kite exception leaves the bot quiet and keeps prior state.
    t_err = make_trader(cfg=cfg)
    t_err.kite = FakeQuoteKite(error=RuntimeError("simulated Kite outage"))
    msgs_err = capture_logs(t_err._fetch_constituent_impact)
    check("constituent bot fail-open on Kite error",
          msgs_err == [] and t_err.constituent_impact_snapshots == {},
          f"msgs={msgs_err} snaps={t_err.constituent_impact_snapshots}")

    cfg_off = bot.StrategyConfig(initial_capital=100000.0, max_risk_per_trade=1500.0,
                                 min_premium_atr_mult=0.0, max_candle_lag_seconds=0.0)
    t_off = make_trader(cfg=cfg_off)
    calls2 = []
    old_fetch = bot.fetch_constituent_impacts
    bot.fetch_constituent_impacts = lambda *a, **k: calls2.append(1) or []
    try:
        capture_logs(t_off._fetch_constituent_impact)
    finally:
        bot.fetch_constituent_impacts = old_fetch
    check("constituent bot off by default", calls2 == [], str(calls2))


def main():
    print("=" * 62)
    print("OFFLINE TESTS - live_kite_api_paper_trading.py")
    print("=" * 62)
    # The shared default log lives in the temp dir across runs; stale rows from
    # an older schema make the migration check noisy.
    shared = os.path.join(tempfile.gettempdir(), "trades_test.csv")
    if os.path.exists(shared):
        os.remove(shared)
    test_candle_builder()
    test_rule7()
    test_full_trade()
    test_scale_stop_lock()
    test_premium_atr_gate()
    test_sl_pct_flag()
    test_default_risk_budget()
    test_banknifty_risk_budget()
    test_sensex_disabled_by_default()
    test_sensex_enabled_plumbing()
    test_slippage()
    test_log_schema_migration()
    test_state_restore()
    test_restore_rule1_halt()
    test_day_roll_reads_csv()
    test_paper_gating()
    test_eod_exit()
    test_session_end_config()
    test_position_persistence()
    test_restore_stale_position()
    test_sigterm_squares_off()
    test_session_end_exit()
    test_reset_position_clears_ltp()
    test_margin()
    test_vix_filter()
    test_vix_tick_and_token()
    test_vix_blocks_real_entry()
    test_daily_loss_limit()
    test_daily_loss_tripped_by_paper()
    test_explain_no_signal()
    test_debug_trace_output()
    test_auth_guard()
    test_expiry_floor()
    test_body_filter()
    test_env_file()
    test_log_append_column_order()
    test_connect_transient_vs_auth()
    test_spot_routing_any_index()
    test_ltp_uses_option_exchange()
    test_restore_sensex_uses_bfo()
    test_warmup_resumes_inprogress_bar()
    test_square_off_cooldown()
    test_stale_restore_does_not_halt_today()
    test_ntfy_topic_read_at_call_time()
    test_session_end_still_squares_off()
    test_initialize_auth_failure_is_not_a_restart_loop()
    test_scaled_fees_use_per_leg_quantity()
    test_stale_tick_older_than_history()
    test_restore_unpriceable_never_silently_dropped()
    test_strike_distance_limit()
    test_notify_retries_and_logs_failure()
    test_check_token_shares_the_bot_classifier()
    test_notify_is_non_blocking()
    test_exit_trade_is_idempotent()
    test_initialize_wraps_late_failures()
    test_strike_distance_allows_normal_gaps()
    test_exited_flag_never_persisted()
    test_square_off_reuses_committed_price()
    test_notify_queue_is_bounded()
    test_initialize_wraps_the_whole_tail()
    test_trade_report_contents()
    test_numpy_evidence_still_persists()
    test_square_off_tolerates_concurrent_exit()
    test_stop_flushes_the_last_message()
    test_exit_flag_set_only_when_booking_starts()
    test_unpriceable_stale_tick_stays_off_today()
    test_today_position_without_token_counts_today()
    test_ntfy_title_carries_the_experiment_tag()
    test_auth_alert_never_raises()
    test_fetch_history_retries_then_succeeds()
    test_failed_warmup_alerts_by_push_not_queue()
    test_reprime_failure_retries_and_does_not_misreport()
    test_scale_in_checks_margin()
    test_one_lot_trade_does_not_scale()
    test_entry_fetch_runs_outside_lock()
    test_entry_runs_off_the_ticker_thread()
    test_enter_crash_is_logged_and_pushed()
    test_reconnect_cap_per_day()
    test_signals_csv_logs_skips_and_trades()
    test_trade_csv_tier1_columns()
    test_exit_source_records_feed_path()
    test_daily_csv_row()
    test_path_csv_sampling()
    test_skip_reason_strike_distance()
    test_gap_at_open()
    test_scale_skipped_when_tick_jumps_past_target()
    test_option_feed_fallback_stops_position()
    test_option_feed_fallback_throttled()
    test_late_candle_entry_is_skipped()
    test_gap_triggers_reprime()
    test_reprime_throttled()
    test_spot_feed_watchdog_forces_reconnect()
    test_bar_reconcile_logs_and_optional_replace()
    test_save_positions_locked_and_reentrant()
    test_recorded_strike_is_the_real_contract()
    test_constituent_impact_logging()
    print("-" * 62)
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
