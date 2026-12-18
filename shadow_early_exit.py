"""Shadow early-exit + Quantsapp indicator tracker for expD (log-only).

While a position is open, every option tick is replayed through:

  A) Hypothetical early-exit rules (never modifies live exits):
     sh_sl6      -6% stop-loss shadow exit
     sh_mc_tick  spot re-enters Mother Candle on raw tick
     sh_mc_1m    spot re-enters Mother Candle at 1-min close (wick filter)
     sh_ts30     30-min underwater time-stop

  B) ATR-normalized scale trigger (pre-entry / in-trade):
     sh_atr_trigger_px / _hit / _min / _vs_20pct

  C) Quantsapp Priority Matrix indicators (log-only features):
     sh_straddle_vwap   ATM straddle (CE+PE) running VWAP at entry
     sh_straddle_slope  straddle VWAP slope over first 15 min (pts/min)
     sh_iv_rank         IV percentile of current IV vs last 60 trading days
     sh_iv              implied volatility at entry (Black-Scholes)

  D) Pre-entry flags:
     sh_premium_atr_cap   premium_atr > cap
     sh_body_ratio_hi     body >= raised threshold
     sh_break_atr_hi      break_atr >= raised threshold
     sh_daily_trade_num   trade number within session day

NOTES / LIMITS (MODE_LTP, no futures subscription):
- Indicator 1 (Built-up Cycle): needs futures ΔOI + Δprice. Not available in
  MODE_LTP. Log sh_builtup_cycle as "n/a" until MODE_FULL/futures added.
- Indicator 3 (Order Book / Bid-Ask Initiative): needs MODE_FULL depth. Not
  available. Log sh_bid_ask_init as "n/a".
- Indicator 4 (Multi-Strike OI Change): needs OI for ATM±3 strikes. Not
  available in MODE_LTP. Log sh_multi_oi as "n/a".
- Indicator 5 (Trap Indicator): composite of 1+2+4. Depends on unavailable
  data. Log sh_trap_indicator as "n/a".

All columns are log-only: no live stop, target, scale or exit is ever changed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
import math


# ------------------------------------------------------------ Black-Scholes IV
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_price(S: float, K: float, T: float, r: float,
                        sigma: float, option_type: str) -> float:
    """European option price via Black-Scholes. T in years."""
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if option_type == "CE" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    disc = math.exp(-r * T)
    if option_type == "CE":
        return S * _norm_cdf(d1) - K * disc * _norm_cdf(d2)
    else:
        return K * disc * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def implied_vol(price: float, S: float, K: float, T: float, r: float,
                option_type: str) -> Optional[float]:
    """Implied volatility via bisection. Returns None if no solution."""
    if price <= 0 or T <= 0:
        return None
    # intrinsic value check
    intrinsic = max(0.0, S - K) if option_type == "CE" else max(0.0, K - S)
    if price <= intrinsic + 1e-6:
        return 0.0001
    lo, hi = 0.0001, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        p = black_scholes_price(S, K, T, r, mid, option_type)
        if p > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-6:
            break
    return (lo + hi) / 2.0


# ------------------------------------------------------------ shadow state
@dataclass
class ShadowHit:
    triggered: bool = False
    ts: Optional[str] = None
    elapsed_min: Optional[float] = None
    premium: Optional[float] = None
    spot: Optional[float] = None
    est_gross_pnl: Optional[float] = None


@dataclass
class TradeShadowState:
    trade_id: str
    entry_dt: datetime
    entry_premium: float
    option_type: str            # "CE" or "PE"
    mc_high: float
    mc_low: float
    q1_lots: int
    lot_size: int
    slippage_per_side: float = 0.10

    # --- ATR-normalized scale trigger ---
    atr_trigger_k: float = 1.0
    atr_trigger_px: Optional[float] = None
    atr_trigger_hit: bool = False
    atr_trigger_min: Optional[float] = None
    atr_trigger_vs_20pct: Optional[float] = None

    # --- hit records (early-exit rules) ---
    mc_tick_hit: ShadowHit = field(default_factory=ShadowHit)
    mc_1m_close_hit: ShadowHit = field(default_factory=ShadowHit)
    sl_6pct_hit: ShadowHit = field(default_factory=ShadowHit)
    ts_30m_red_hit: ShadowHit = field(default_factory=ShadowHit)

    # --- pre-entry flags ---
    premium_atr_cap: bool = False
    body_ratio_hi: bool = False
    break_atr_hi: bool = False
    sh_daily_trade_num: Optional[int] = None

    # --- Quantsapp Indicator 2: Straddle VWAP ---
    straddle_entry_premium: Optional[float] = None   # CE+PE at entry
    straddle_pe_premium: Optional[float] = None      # opposite leg premium
    straddle_vwap_samples: list = field(default_factory=list)  # (ts, prem)
    straddle_vwap: Optional[float] = None            # VWAP at entry
    straddle_slope_15m: Optional[float] = None       # pts/min over first 15m

    # --- Quantsapp Indicator 6: IV Rank ---
    iv: Optional[float] = None                       # IV at entry
    iv_rank: Optional[float] = None                  # percentile vs 60-day history
    iv_history: list = field(default_factory=list)   # daily IV values

    # --- Quantsapp indicators needing MODE_FULL/futures (n/a for now) ---
    sh_builtup_cycle: str = "n/a"    # Indicator 1
    sh_bid_ask_init: str = "n/a"     # Indicator 3
    sh_multi_oi: str = "n/a"         # Indicator 4
    sh_trap_indicator: str = "n/a"   # Indicator 5

    # --- 1-minute spot candle rolling state ---
    _cur_min_key: Optional[tuple] = None
    _last_spot_in_min: Optional[float] = None
    _last_prem_in_min: Optional[float] = None
    _last_ts_in_min: Optional[datetime] = None

    _entry_spot: Optional[float] = None

    def _is_back_in_mc(self, spot: float) -> bool:
        if spot is None:
            return False
        if self.option_type == "CE":
            return spot <= self.mc_high
        return spot >= self.mc_low

    def _record(self, hit: ShadowHit, ts: datetime, prem: float,
                spot: float) -> None:
        if hit.triggered:
            return
        if prem is None:
            return
        hit.triggered = True
        hit.ts = ts.strftime("%Y-%m-%d %H:%M:%S.%f")
        hit.elapsed_min = round((ts - self.entry_dt).total_seconds() / 60.0, 2)
        hit.premium = round(prem, 2)
        hit.spot = round(spot, 2) if spot is not None else None
        hit.est_gross_pnl = round(
            (prem - self.slippage_per_side - self.entry_premium)
            * self.q1_lots * self.lot_size, 2)

    def set_entry_spot(self, spot: float) -> None:
        self._entry_spot = spot

    def set_spot_atr(self, atr: float) -> None:
        if self._entry_spot is not None and atr is not None and atr > 0:
            self.atr_trigger_px = self.entry_premium + \
                self.atr_trigger_k * 0.5 * atr

    def set_straddle_pe(self, pe_premium: float) -> None:
        """Opposite leg (PE for a CE trade, CE for a PE trade) premium."""
        self.straddle_pe_premium = pe_premium
        self._update_straddle()

    def update_straddle_ce(self, ce_premium: float, ts: datetime) -> None:
        """CE leg premium tick (for a PE trade, this is the opposite leg)."""
        self.straddle_pe_premium = ce_premium
        self._update_straddle()
        self._update_straddle_vwap(ts, ce_premium)

    def update_straddle_pe_tick(self, pe_premium: float, ts: datetime) -> None:
        """PE leg premium tick (for a CE trade, this is the opposite leg)."""
        self.straddle_pe_premium = pe_premium
        self._update_straddle()
        self._update_straddle_vwap(ts, pe_premium)

    def _update_straddle(self) -> None:
        if (self.straddle_entry_premium is None
                and self.entry_premium is not None
                and self.straddle_pe_premium is not None):
            self.straddle_entry_premium = self.entry_premium + \
                self.straddle_pe_premium

    def _update_straddle_vwap(self, ts: datetime, premium: float) -> None:
        self.straddle_vwap_samples.append((ts, premium))
        # keep only last 120 samples (~2 hours at 1-min sampling)
        cutoff = ts - timedelta(hours=2)
        self.straddle_vwap_samples = [
            (t, p) for t, p in self.straddle_vwap_samples if t > cutoff]
        if len(self.straddle_vwap_samples) >= 2:
            prem_sum = sum(p for _, p in self.straddle_vwap_samples)
            self.straddle_vwap = prem_sum / len(self.straddle_vwap_samples)
            # slope over first 15 minutes
            if len(self.straddle_vwap_samples) >= 2:
                t0, p0 = self.straddle_vwap_samples[0]
                t1, p1 = self.straddle_vwap_samples[-1]
                dt = (t1 - t0).total_seconds() / 60.0
                if dt > 0:
                    self.straddle_slope_15m = (p1 - p0) / dt

    def set_iv(self, iv: float, iv_rank: Optional[float] = None) -> None:
        self.iv = iv
        self.iv_rank = iv_rank

    def add_iv_history(self, iv: float) -> None:
        """Add a daily IV value for IV rank computation."""
        self.iv_history.append(iv)
        # keep last 60 days
        self.iv_history = self.iv_history[-60:]
        if self.iv is not None and len(self.iv_history) > 1:
            below = sum(1 for v in self.iv_history if v < self.iv)
            self.iv_rank = below / len(self.iv_history) * 100.0

    def compute_iv_rank(self) -> Optional[float]:
        if self.iv is None or len(self.iv_history) < 2:
            return None
        below = sum(1 for v in self.iv_history if v < self.iv)
        return below / len(self.iv_history) * 100.0

    def on_tick(self, ts: datetime, spot: float, prem: float) -> None:
        elapsed_min = (ts - self.entry_dt).total_seconds() / 60.0
        if self.entry_premium is None or self.entry_premium == 0:
            ret_pct = 0.0
        else:
            ret_pct = (prem - self.entry_premium) / self.entry_premium * 100.0

        # --- ATR-normalized scale trigger (price-based) ---
        if (not self.atr_trigger_hit and self.atr_trigger_px is not None
                and prem >= self.atr_trigger_px):
            self.atr_trigger_hit = True
            self.atr_trigger_min = round(elapsed_min, 2)

        # 1. Spot re-enters Mother Candle on raw tick.
        if (not self.mc_tick_hit.triggered
                and self._is_back_in_mc(spot)):
            self._record(self.mc_tick_hit, ts, prem, spot)

        # 2. Spot re-enters at 1-minute close (wick filter).
        min_key = (ts.year, ts.month, ts.day, ts.hour, ts.minute)
        if (self._cur_min_key is not None and min_key != self._cur_min_key
                and not self.mc_1m_close_hit.triggered
                and self._is_back_in_mc(self._last_spot_in_min)):
            self._record(self.mc_1m_close_hit, self._last_ts_in_min,
                         self._last_prem_in_min, self._last_spot_in_min)
        self._cur_min_key = min_key
        self._last_spot_in_min = spot
        self._last_prem_in_min = prem
        self._last_ts_in_min = ts

        # 3. Tighter -6% stop-loss.
        if not self.sl_6pct_hit.triggered and ret_pct <= -6.0:
            self._record(self.sl_6pct_hit, ts, prem, spot)

        # 4. 30-minute time-stop while underwater.
        if (not self.ts_30m_red_hit.triggered
                and elapsed_min >= 30.0 and ret_pct < 0.0):
            self._record(self.ts_30m_red_hit, ts, prem, spot)

    def to_csv_fields(self) -> dict:
        out: dict = {}
        # ATR trigger
        out["sh_atr_trigger_px"] = (round(self.atr_trigger_px, 2)
                                    if self.atr_trigger_px is not None else "")
        out["sh_atr_trigger_hit"] = self.atr_trigger_hit
        out["sh_atr_trigger_min"] = self.atr_trigger_min
        out["sh_atr_trigger_vs_20pct"] = self.atr_trigger_vs_20pct
        # Hit records
        for prefix, h in [
                ("sh_mc_tick", self.mc_tick_hit),
                ("sh_mc_1m", self.mc_1m_close_hit),
                ("sh_sl6", self.sl_6pct_hit),
                ("sh_ts30", self.ts_30m_red_hit)]:
            out[f"{prefix}_hit"] = h.triggered
            out[f"{prefix}_ts"] = h.ts
            out[f"{prefix}_min"] = h.elapsed_min
            out[f"{prefix}_prem"] = h.premium
            out[f"{prefix}_spot"] = h.spot
            out[f"{prefix}_gross_pnl"] = h.est_gross_pnl
        # Quantsapp Indicator 2: Straddle VWAP
        out["sh_straddle_entry_prem"] = (round(self.straddle_entry_premium, 2)
                                         if self.straddle_entry_premium
                                         is not None else "")
        out["sh_straddle_vwap"] = (round(self.straddle_vwap, 2)
                                   if self.straddle_vwap is not None else "")
        out["sh_straddle_slope_15m"] = (round(self.straddle_slope_15m, 4)
                                        if self.straddle_slope_15m
                                        is not None else "")
        # Quantsapp Indicator 6: IV Rank
        out["sh_iv"] = round(self.iv, 4) if self.iv is not None else ""
        out["sh_iv_rank"] = round(self.iv_rank, 2) if self.iv_rank \
            is not None else ""
        # Indicators needing MODE_FULL/futures (n/a)
        out["sh_builtup_cycle"] = self.sh_builtup_cycle
        out["sh_bid_ask_init"] = self.sh_bid_ask_init
        out["sh_multi_oi"] = self.sh_multi_oi
        out["sh_trap_indicator"] = self.sh_trap_indicator
        # Pre-entry flags
        out["sh_premium_atr_cap"] = self.premium_atr_cap
        out["sh_body_ratio_hi"] = self.body_ratio_hi
        out["sh_break_atr_hi"] = self.break_atr_hi
        out["sh_daily_trade_num"] = self.sh_daily_trade_num
        return out


class ShadowEarlyExitTracker:
    def __init__(self, slippage_per_side: float = 0.10,
                 atr_trigger_k: float = 1.0,
                 risk_free_rate: float = 0.07):
        self.slippage_per_side = slippage_per_side
        self.atr_trigger_k = atr_trigger_k
        self.risk_free_rate = risk_free_rate
        self._active: dict[str, TradeShadowState] = {}
        # Daily IV history (date -> iv) for IV rank
        self._daily_iv: dict[str, float] = {}

    def _daily_iv_rank(self, iv: float, asof: datetime) -> Optional[float]:
        """IV percentile vs last 60 trading days (stored in _daily_iv)."""
        vals = list(self._daily_iv.values())
        if len(vals) < 2:
            return None
        below = sum(1 for v in vals if v < iv)
        return below / len(vals) * 100.0

    def add_daily_iv(self, date_str: str, iv: float) -> None:
        """Store a daily IV value (call once per session end)."""
        self._daily_iv[date_str] = iv
        self._daily_iv = dict(sorted(self._daily_iv.items())[-60:])

    def register(
        self,
        trade_id: str,
        entry_dt: datetime,
        entry_premium: float,
        option_type: str,
        mc_high: float,
        mc_low: float,
        q1_lots: int,
        lot_size: int,
        entry_spot: Optional[float] = None,
        spot_atr: Optional[float] = None,
        premium_atr_cap: bool = False,
        body_ratio_hi: bool = False,
        break_atr_hi: bool = False,
        strike: Optional[float] = None,
        expiry=None,
    ) -> None:
        st = TradeShadowState(
            trade_id=trade_id,
            entry_dt=entry_dt,
            entry_premium=entry_premium,
            option_type=option_type,
            mc_high=mc_high,
            mc_low=mc_low,
            q1_lots=q1_lots,
            lot_size=lot_size,
            slippage_per_side=self.slippage_per_side,
            atr_trigger_k=self.atr_trigger_k,
            premium_atr_cap=premium_atr_cap,
            body_ratio_hi=body_ratio_hi,
            break_atr_hi=break_atr_hi,
        )
        st.set_entry_spot(entry_spot)
        st.set_spot_atr(spot_atr)

        # --- Indicator 6: IV at entry ---
        if (entry_premium and entry_premium > 0 and entry_spot
                and strike and expiry and entry_dt):
            try:
                exp = expiry if isinstance(expiry, datetime) \
                    else datetime.combine(expiry, datetime.min.time())
                T = max((exp - entry_dt).total_seconds(), 1) / (365 * 24 * 3600)
                iv = implied_vol(entry_premium, entry_spot, float(strike), T,
                                 self.risk_free_rate, option_type)
                if iv is not None:
                    st.set_iv(iv, self._daily_iv_rank(iv, entry_dt))
            except Exception:
                pass

        self._active[trade_id] = st

    def on_tick(self, trade_id: str, ts: datetime, spot: float,
                prem: float) -> None:
        st = self._active.get(trade_id)
        if st is not None:
            st.on_tick(ts, spot, prem)

    def pop_summary(self, trade_id: str) -> dict:
        st = self._active.pop(trade_id, None)
        return st.to_csv_fields() if st is not None else {}

    def active_count(self) -> int:
        return len(self._active)

    def set_atr_trigger_vs_20pct(self, trade_id: str,
                                 v20_min: Optional[float]) -> None:
        st = self._active.get(trade_id)
        if st is not None:
            st.atr_trigger_vs_20pct = v20_min

    def set_daily_trade_num(self, trade_id: str, num: int) -> None:
        st = self._active.get(trade_id)
        if st is not None:
            st.sh_daily_trade_num = num

    def set_straddle_entry(self, trade_id: str,
                           ce_premium: float, pe_premium: float,
                           ts: datetime) -> None:
        """Set both legs of the straddle at entry (CE + PE premiums)."""
        st = self._active.get(trade_id)
        if st is not None:
            st.straddle_entry_premium = ce_premium + pe_premium
            # Store the opposite leg for future updates
            st.straddle_pe_premium = (pe_premium
                                      if st.option_type == "CE"
                                      else ce_premium)
            st._update_straddle_vwap(ts, st.straddle_entry_premium)

    def update_straddle_tick(self, trade_id: str, traded_leg_premium: float,
                             ts: datetime) -> None:
        """Update straddle VWAP on each tick of the traded leg.

        Straddle premium = traded leg (current tick) + opposite leg
        (last known from entry, since MODE_LTP has no opposite-leg
        subscription).
        """
        st = self._active.get(trade_id)
        if st is not None:
            # straddle = traded leg current + opposite leg entry price
            straddle_prem = traded_leg_premium + (
                st.straddle_pe_premium if st.straddle_pe_premium
                else 0.0)
            st._update_straddle_vwap(ts, straddle_prem)


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    from datetime import timedelta

    tr = ShadowEarlyExitTracker()
    entry = datetime(2026, 12, 15, 10, 0)
    tr.register("t1", entry, 200.0, "PE", 25953.0, 25892.0, 6, 65,
                entry_spot=25850.0, spot_atr=52.0,
                premium_atr_cap=False, body_ratio_hi=True, break_atr_hi=False,
                strike=25850.0, expiry=datetime(2026, 12, 17))
    tr.set_straddle_entry("t1", 200.0, 180.0, entry)
    tr.on_tick("t1", entry + timedelta(minutes=10), 25900.0, 186.0)
    tr.on_tick("t1", entry + timedelta(minutes=20), 25940.0, 188.0)
    print(tr.pop_summary("t1"))
