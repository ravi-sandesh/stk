#!/usr/bin/env python3
"""Offline tests for log-only arbitrage/basis, basket-hedge and whiplash logic."""
import importlib.util
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

import soft_observability as so
from constituent_impact import compute_index_impact

FAILS = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} | {name}"
          + (f" | {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def test_option_movement_and_flow():
    pos = {"pcr_oi": 0.8, "gex_proxy_cr": 1000.0, "call_oi": 1000,
           "put_oi": 800, "atm_straddle_pct": 1.2, "spot": 25000}
    prev = {"pcr_oi": 0.9, "gex_proxy_cr": 500.0, "call_oi": 900,
            "put_oi": 700, "atm_straddle_pct": 1.0, "spot": 24900}
    mv = so.compute_option_movement(pos, prev)
    check("straddle change computed", mv.get("option_straddle_chg_pct") == 20.0, str(mv))
    check("OI change computed", mv.get("option_oi_chg_pct") == 12.5, str(mv))
    check("major option move flagged", mv.get("option_move_major") is True)
    check("straddle expansion direction",
          mv.get("option_straddle_direction") == "expansion")
    check("option movement fail-open empty", so.compute_option_movement(None, prev) == {})
    pos.update(mv)
    check("bullish option flow", so.classify_option_flow(pos) == "bullish")
    check("bearish option flow",
          so.classify_option_flow({"pcr_oi": 1.2, "gex_proxy_cr": -200}) == "bearish")
    check("neutral option flow",
          so.classify_option_flow({"pcr_oi": 1.0, "gex_proxy_cr": 0}) == "neutral")
    check("unknown option flow", so.classify_option_flow({}) == "unknown")


def test_basis_arbitrage():
    snap = {"breadth_pct": 60.0, "ff_move_pct": 0.4, "dispersion_pct": 1.6,
            "weight_coverage": 95.0, "asof": "2026-12-23 10:00"}
    pos = {"pcr_oi": 0.8, "gex_proxy_cr": 1000.0, "call_oi": 1000,
           "put_oi": 800, "atm_straddle_pct": 1.2, "oi_buildup": "long_build_up"}
    arb = so.compute_basis_arbitrage(
        "NIFTY", snap, pos, index_spot=25100, index_day_chg_pct=0.1,
        vix_pct=13.5)
    check("basis computed", arb is not None and arb["basis_pp"] == -0.3, str(arb))
    check("basis points scale", arb["basis_pts"] == -75.3, str(arb["basis_pts"]))
    check("basis alert index cheap",
          arb["basis_alert"] is True and arb["basis_direction"] == "index_cheap")
    check("basis opportunity label",
          arb["arb_opportunity"] == "long_index_short_basket_review")
    check("option flow aligned", arb["option_vs_basket_divergence"]
          == "option_flow_basket_aligned")
    check("realized/implied ratio computed",
          arb["realized_vs_implied_ratio"] is not None)
    # Low weight coverage suppresses the basis alert.
    low_cov = dict(snap, weight_coverage=40.0)
    arb_low = so.compute_basis_arbitrage(
        "NIFTY", low_cov, pos, index_day_chg_pct=0.1)
    check("low coverage suppresses alert", arb_low["basis_alert"] is False)
    # Missing inputs fail open.
    check("basis fail-open empty", so.compute_basis_arbitrage("NIFTY", None) is None)
    check("basis fail-open no ff", so.compute_basis_arbitrage("NIFTY", {}) is None)
    # Option flow vs weak basket divergence.
    weak = dict(snap, ff_move_pct=-0.2)
    div = so.compute_basis_arbitrage(
        "NIFTY", weak, pos, index_day_chg_pct=0.1)
    check("option-basket divergence flagged",
          div["option_vs_basket_divergence"] == "option_bullish_basket_weak")


def test_hedge_cost_and_basket_verdict():
    cost = so.estimate_hedge_cost("NIFTY", 25000, 15.0, side="long")
    check("put hedge cost proxy positive", cost.get("hedge_cost_pct", 0) > 0, str(cost))
    check("put strike below spot", cost.get("hedge_strike", 0) < 25000)
    call = so.estimate_hedge_cost("NIFTY", 25000, 15.0, side="short")
    check("call strike above spot", call.get("hedge_strike", 0) > 25000)
    check("hedge cost fail-open", so.estimate_hedge_cost("NIFTY", None, None) == {})

    snap = {"breadth_pct": 60.0, "ff_move_pct": 0.4, "dispersion_pct": 1.6,
            "weight_coverage": 95.0}
    pos = {"pcr_oi": 0.8, "gex_proxy_cr": 1000.0, "call_oi": 1000,
           "put_oi": 800, "atm_straddle_pct": 1.2, "spot": 25000,
           "option_move_major": True, "option_move_reasons": "straddle_up",
           "option_straddle_chg_pct": 20.0, "option_straddle_direction": "expansion"}
    arb = {"option_flow_bias": "bullish", "index_spot": 25000}
    hedge = so.evaluate_basket_hedge(
        "NIFTY", snap, pos=pos, arb=arb, spot=25000, vix_pct=13.5)
    check("long basket actionable",
          hedge is not None and hedge["basket_signal"] == "long_constituents")
    check("hedge uses index put", hedge["hedge_instrument"] == "index_put")
    check("option move propagated", hedge["option_move_major"] is True)
    check("option move verdict",
          hedge["hedge_verdict"] == "hedged_basket_makes_sense_on_option_move_proxy",
          str(hedge.get("hedge_verdict")))
    check("hedged basket makes sense",
          hedge["hedged_basket_makes_sense"] is True)

    # Major option move without confirmed basket direction must not be actionable.
    no_confirm = dict(snap, breadth_pct=40.0, ff_move_pct=0.1)
    h2 = so.evaluate_basket_hedge(
        "NIFTY", no_confirm, pos=pos, arb=arb, spot=25000, vix_pct=13.5)
    check("unconfirmed move waits",
          h2["hedge_verdict"] == "major_option_move_wait_basket_confirmation",
          str(h2.get("hedge_verdict")))
    check("unconfirmed move not actionable",
          h2["hedged_basket_makes_sense"] is False)

    # High dispersion is basis risk.
    high_disp = dict(snap, dispersion_pct=3.0)
    h3 = so.evaluate_basket_hedge(
        "NIFTY", high_disp, pos=pos, arb=arb, spot=25000, vix_pct=13.5)
    check("high dispersion blocks hedge verdict",
          h3["hedge_verdict"] == "hedge_basis_risk_high"
          and h3["hedged_basket_makes_sense"] is False)

    # Cost proxy unavailable must fail safe (no formatting crash / None return).
    h4 = so.evaluate_basket_hedge(
        "NIFTY", snap, pos=pos, arb=arb, spot=None, vix_pct=None)
    check("missing cost proxy returns verdict",
          h4 is not None and h4["hedge_verdict"] == "candidate_cost_unavailable",
          str(h4))
    check("basket hedge fail-open empty",
          so.evaluate_basket_hedge("NIFTY", None, None) is None)


def test_whiplash_risk():
    low = so.compute_whiplash_risk(
        "NIFTY", snap={"breadth_pct": 55.0, "ff_move_pct": 0.2,
                       "breadth_gap_pct": 1.0, "dispersion_pct": 0.8},
        pos={}, arb={"index_day_chg_pct": 0.1, "basis_pp": 0.05},
        gap={"gap_pct": 0.1, "gap_dir": "up"}, global_bias="NEUTRAL",
        vix_pct=13.0, expiry={"is_expiry_day": False})
    check("calm whiplash LOW", low["whiplash_level"] == "LOW", str(low))
    check("calm suggests standard stop",
          low["hedge_tier"] == "standard_stop_no_extra_hedge")

    snap = {"breadth_pct": 30.0, "ff_move_pct": -0.5,
            "breadth_gap_pct": 15.0, "dispersion_pct": 3.2}
    pos = {"pcr_oi": 1.25, "gex_proxy_cr": -500.0, "option_move_major": True,
           "option_move_reasons": "straddle_up"}
    arb = so.compute_basis_arbitrage(
        "NIFTY", snap, pos, index_spot=25000, index_day_chg_pct=0.6, vix_pct=26)
    hedge = so.evaluate_basket_hedge(
        "NIFTY", snap, pos=pos, arb=arb, spot=25000, vix_pct=26)
    high = so.compute_whiplash_risk(
        "NIFTY", snap=snap, pos=pos, arb=arb,
        gap={"gap_pct": 1.5, "gap_dir": "up"}, global_bias="BEARISH",
        vix_pct=26.0, expiry={"is_expiry_day": True},
        idx_corr={"regime": "diverged"}, hedge=hedge)
    check("stressed conditions HIGH", high["whiplash_level"] == "HIGH", str(high))
    check("breadth divergence factor",
          any("breadth_divergence" in f for f in high["whiplash_factors"]))
    check("option conflict factor",
          any("option_flow_conflict" in f for f in high["whiplash_factors"]))
    check("insurance cost surfaced",
          high["insurance_cost_pct"] is not None
          and high["put_insurance_cost_pct"] is not None
          and high["call_insurance_cost_pct"] is not None)
    check("protective action suggested",
          "protective_index_option" in high["whiplash_actions"])

    # Formatting helpers tolerate missing data.
    check("format arb unavailable",
          "unavailable" in so.format_basis_arbitrage("NIFTY", None))
    check("format hedge unavailable",
          "unavailable" in so.format_basket_hedge("NIFTY", None))
    check("format whiplash unavailable",
          "unavailable" in so.format_whiplash("NIFTY", None))


def test_constituent_dispersion():
    changes = pd.DataFrame({
        "symbol": ["A", "B", "C", "D"],
        "price": [101.0, 99.0, 102.0, 98.0],
        "prev_close": [100.0, 100.0, 100.0, 100.0],
        "chg_pct": [1.0, -1.0, 2.0, -2.0],
        "asof": ["2026-12-23 10:00"] * 4,
    })
    weights = pd.DataFrame({
        "symbol": ["A", "B", "C", "D"],
        "weight": [0.4, 0.3, 0.2, 0.1],
    })
    snap = compute_index_impact("TEST", changes, weights=weights,
                                industries={"A": "X", "B": "X", "C": "Y", "D": "Y"})
    check("snapshot dispersion computed",
          abs(snap["dispersion_pct"] - pd.Series([1, -1, 2, -2]).std(ddof=0)) < 1e-9,
          str(snap["dispersion_pct"]))
    check("ff breadth gap computed",
          abs(snap["ff_breadth_pct"] - 60.0) < 1e-9
          and abs(snap["breadth_pct"] - 50.0) < 1e-9
          and abs(snap["breadth_gap_pct"] - 10.0) < 1e-9,
          f"{snap['ff_breadth_pct']} vs {snap['breadth_pct']}")


def test_shadow_hedge_accounting():
    now = datetime(2026, 12, 23, 10, 0)
    hedge = {
        "hedged_basket_makes_sense": True,
        "hedge_instrument": "index_put",
        "basket_signal": "long_constituents",
        "hedge_verdict": "hedged_basket_makes_sense_on_option_move_proxy",
        "basis_risk": "moderate",
        "option_move_major": True,
    }
    pos = so.open_shadow_hedge(
        "NIFTY", hedge, spot=25000.0, vix_pct=15.0,
        notional_rupees=250000.0, now=now)
    check("shadow put opens", pos is not None and pos["status"] == "ACTIVE",
          str(pos))
    check("shadow put uses PE and strike below spot",
          pos["option_type"] == "PE" and pos["strike"] < 25000.0)
    check("shadow put notional scaling",
          abs(pos["units"] - 10.0) < 1e-6
          and pos["entry_premium_rupees"] > 0.0
          and abs(pos["entry_premium_rupees"]
                  - pos["units"] * pos["entry_premium_pts"]) < 0.05,
          str(pos))

    call_hedge = dict(hedge, hedge_instrument="index_call",
                      basket_signal="short_constituents")
    call_pos = so.open_shadow_hedge(
        "NIFTY", call_hedge, spot=25000.0, vix_pct=15.0,
        notional_rupees=250000.0, now=now)
    check("shadow call opens above spot",
          call_pos is not None and call_pos["option_type"] == "CE"
          and call_pos["strike"] > 25000.0
          and call_pos["side"] == "long_call", str(call_pos))

    # Time decay: same spot later -> option loses value, no intrinsic benefit.
    decayed = so.mark_shadow_hedge(
        pos, spot=25000.0, vix_pct=15.0, now=now + timedelta(days=3))
    check("shadow hedge marks theta decay",
          decayed is not None and decayed["hedge_pnl_rupees"] < 0.0
          and decayed["hedge_benefit_rupees"] == 0.0,
          str(decayed))

    # Adverse move through the 5% OTM strike -> intrinsic protection pays.
    marked = so.mark_shadow_hedge(
        pos, spot=23000.0, vix_pct=20.0, now=now + timedelta(days=3))
    check("shadow put pays on adverse move",
          marked is not None and marked["underlying_move_pct"] == -8.0
          and marked["hedge_benefit_rupees"] > 0.0
          and marked["hedge_pnl_rupees"] > 0.0,
          str(marked))
    closed = so.close_shadow_hedge(
        marked, spot=23000.0, vix_pct=20.0, now=now + timedelta(days=3),
        reason="test_close")
    check("shadow hedge closes and freezes P&L",
          closed is not None and closed["status"] == "CLOSED"
          and closed["realized_pnl_rupees"] is not None
          and closed["realized_benefit_rupees"] is not None
          and closed["close_reason"] == "test_close", str(closed))

    # Failed-open edge cases.
    check("shadow open ignores non-actionable hedge",
          so.open_shadow_hedge(
              "NIFTY", dict(hedge, hedged_basket_makes_sense=False),
              spot=25000.0, vix_pct=15.0, notional_rupees=250000.0) is None)
    check("shadow open fails without spot/vix",
          so.open_shadow_hedge(
              "NIFTY", hedge, spot=None, vix_pct=15.0,
              notional_rupees=250000.0) is None
          and so.open_shadow_hedge(
              "NIFTY", hedge, spot=25000.0, vix_pct=None,
              notional_rupees=250000.0) is None)
    check("shadow mark/close fail-open on None",
          so.mark_shadow_hedge(None, spot=25000.0) is None
          and so.close_shadow_hedge(None, spot=25000.0) is None)

    active_now = so.mark_shadow_hedge(
        pos, spot=25500.0, vix_pct=15.0, now=now + timedelta(days=1))
    impact = so.compute_hedge_overlay_impact(
        [active_now], [closed], actual_day_pnl=1234.0,
        actual_total_pnl=5000.0, day_start_capital=500000.0)
    expected_net = (active_now["hedge_pnl_rupees"]
                    + closed["realized_pnl_rupees"])
    expected_cost = (active_now["entry_premium_rupees"]
                     + closed["entry_premium_rupees"])
    expected_benefit = (active_now["hedge_benefit_rupees"]
                        + closed["realized_benefit_rupees"])
    check("overlay aggregates cost/benefit/net",
          abs(impact["shadow_hedge_cost_rupees"] - expected_cost) < 0.05
          and abs(impact["shadow_hedge_benefit_rupees"] - expected_benefit) < 0.05
          and abs(impact["shadow_hedge_net_pnl_rupees"] - expected_net) < 0.05,
          str(impact))
    check("overlay computes total/day P&L with hedge",
          abs(impact["shadow_hedge_day_pnl_with_hedge_rupees"]
              - (1234.0 + expected_net)) < 0.05
          and abs(impact["shadow_hedge_total_pnl_with_hedge_rupees"]
                  - (5000.0 + expected_net)) < 0.05
          and impact["shadow_hedge_net_pnl_pct_capital"] is not None
          and impact["shadow_hedge_cost_pct_capital"] is not None
          and impact["shadow_hedge_benefit_pct_capital"] is not None,
          str(impact))
    empty = so.compute_hedge_overlay_impact([])
    check("overlay empty is neutral",
          empty.get("shadow_hedge_cost_rupees") == 0.0
          and empty.get("shadow_hedge_net_pnl_rupees") == 0.0
          and empty.get("shadow_hedge_day_pnl_with_hedge_rupees") == 0.0,
          str(empty))


def test_expE_soft_signal_fields_integration():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading_expE.py")
    spec = importlib.util.spec_from_file_location("expE_test_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["expE_test_mod"] = mod
    spec.loader.exec_module(mod)

    class _Dummy:
        pass

    d = _Dummy()
    d.cfg = mod.StrategyConfig(soft_observability=True)
    d.indices = ["NIFTY"]
    d.constituent_impact_snapshots = {"NIFTY": {
        "breadth_pct": 60.0, "ff_move_pct": 0.4, "ff_breadth_pct": 55.0,
        "breadth_gap_pct": -5.0, "breadth_weight_divergence": False,
        "breadth_ex_top5_pct": 58.0, "ff_move_ex_top5_pct": 0.1,
        "dispersion_pct": 1.6, "weight_coverage": 95.0,
        "top5_weight_pct": 70.0, "top5_impact_pp": 0.3, "rest_impact_pp": 0.1,
        "sectors": [], "daily_regime": {}, "asof": "2026-12-23 10:00",
    }}
    d.soft_latest = {"NIFTY": {
        "index_day_chg_pct": 0.1, "breadth_divergence": "aligned_up",
        "breadth_ma3": 58.0, "breadth_ma5": 57.0, "alerts": ["base_alert"],
    }}
    d.option_positioning = {"NIFTY": {
        "pcr_oi": 0.8, "gex_proxy_cr": 1000.0, "call_oi": 1000, "put_oi": 800,
        "expiry": "2026-12-24", "oi_buildup": "long_build_up",
        "oi_change_pct": 12.5, "spot_change_pct": 0.4,
        "atm_straddle_pct": 1.2, "option_straddle_chg_pct": 20.0,
        "option_oi_chg_pct": 12.5, "option_spot_chg_pct": 0.4,
        "option_move_major": True, "option_move_reasons": "straddle_up",
        "option_straddle_direction": "expansion",
    }}
    d.flow_snapshot = {}
    d.global_index_asia_pct = 0.1
    d.global_index_asia_prob = 55.0
    d.global_index_asia_bias = "NEUTRAL"
    d.arbitrage_latest = {"NIFTY": {
        "basis_pp": -0.3, "basis_pts": -75.0, "basis_direction": "index_cheap",
        "basis_alert": True, "arb_opportunity": "long_index_short_basket_review",
        "basket_ff_move_pct": 0.4, "weight_coverage_pct": 95.0,
        "option_flow_bias": "bullish",
        "option_vs_basket_divergence": "option_flow_basket_aligned",
        "option_straddle_pct": 1.2, "option_implied_daily_pct": 0.85,
        "realized_vs_implied_ratio": 0.47,
    }}
    d.basket_hedge_latest = {"NIFTY": {
        "basket_signal": "long_constituents", "hedge_instrument": "index_put",
        "hedge_ratio_proxy": 1.0, "hedge_cost_pct": 0.01,
        "hedge_cost_vs_expected": 0.01, "put_hedge_cost_pct": 0.01,
        "call_hedge_cost_pct": 0.03, "hedge_verdict":
        "hedged_basket_makes_sense_on_option_move_proxy",
        "hedged_basket_makes_sense": True, "basis_risk": "moderate",
        "basis_risk_dispersion_pct": 1.6, "hedge_plan": "plan",
        "option_move_major": True, "option_move_reasons": "straddle_up",
    }}
    d.whiplash_latest = {"NIFTY": {
        "whiplash_score": 35.0, "whiplash_level": "ELEVATED",
        "whiplash_factors": ["major_option_move+5"],
        "whiplash_actions": ["half_size"],
        "hedge_tier": "half_size_plus_protective_index_option",
        "insurance_summary": "summary", "insurance_cost_pct": 0.01,
        "put_insurance_cost_pct": 0.01, "call_insurance_cost_pct": 0.03,
    }}
    d.constituent_breakouts = {"NIFTY": {}}
    d._daily_closes_cache = {"NIFTY": None}
    d._today_open = {"NIFTY": 25000.0}
    d._prev_close = {"NIFTY": 24980.0}
    d.last_spot_price = {"NIFTY": 22500.0}
    d.india_vix = 20.0
    d.day_start_capital = 500000.0
    d.day_realized_pnl = 1234.0
    d.realized_pnl = 5000.0
    d.shadow_hedge_active = {"NIFTY": None}
    d.shadow_hedge_closed_history = []
    d.shadow_hedge_latest = {"NIFTY": {}}
    for _m in ("_update_shadow_hedge", "_shadow_hedge_notional",
               "_shadow_hedge_context", "_close_shadow_hedges"):
        setattr(d, _m, mod.LivePaperTrader.__dict__[_m].__get__(d, mod.LivePaperTrader))
    opened = d._update_shadow_hedge(
        "NIFTY", d.basket_hedge_latest["NIFTY"], spot=25000.0,
        vix_pct=13.5, log=False, now=datetime(2026, 12, 23, 10, 0))
    check("expE opens shadow hedge on candidate",
          opened is not None and opened.get("status") == "ACTIVE"
          and d.shadow_hedge_active["NIFTY"] is not None, str(opened))
    marked = d._update_shadow_hedge(
        "NIFTY", None, spot=22500.0, vix_pct=20.0, log=False,
        now=datetime(2026, 12, 25, 10, 0))
    check("expE marks shadow hedge to market",
          marked is not None and marked.get("status") == "ACTIVE"
          and marked.get("hedge_benefit_rupees", 0.0) > 0.0
          and marked.get("hedge_pnl_rupees", 0.0) > 0.0, str(marked))
    d._calendar_context = lambda idx: {
        "nearest_expiry": "2026-12-24", "days_to_expiry": 1,
        "is_expiry_day": False, "is_monthly_expiry": False,
        "days_to_monthly_expiry": 1, "rebalance_window": False,
        "rebalance_phase": "", "rebalance_days": None, "rebalance_date": "",
    }
    # Avoid reading cache for correlation in this unit test.
    orig_corr = mod.compute_index_correlation
    mod.compute_index_correlation = lambda *a, **k: {
        "corr": 0.85, "window": 20, "regime": "aligned", "n_obs": 30}
    try:
        fields = mod.LivePaperTrader._soft_signal_fields(d, "NIFTY")
    finally:
        mod.compute_index_correlation = orig_corr
    check("soft fields include base alerts",
          "base_alert" in fields.get("soft_alerts", ""), fields.get("soft_alerts"))
    check("soft fields include basis",
          fields.get("arb_basis_pp") == -0.3)
    check("soft fields include hedge verdict",
          fields.get("hedge_verdict")
          == "hedged_basket_makes_sense_on_option_move_proxy")
    check("soft fields include whiplash",
          fields.get("whiplash_level") == "ELEVATED"
          and fields.get("whiplash_score") == 35.0)
    check("soft fields include shadow hedge cost/benefit/P&L",
          fields.get("shadow_hedge_status") == "ACTIVE"
          and fields.get("shadow_hedge_cost_rupees", 0.0) > 0.0
          and fields.get("shadow_hedge_benefit_rupees", 0.0) > 0.0
          and fields.get("shadow_hedge_net_pnl_rupees", 0.0) > 0.0
          and fields.get("shadow_hedge_cost_total_rupees", 0.0) > 0.0
          and fields.get("shadow_hedge_day_pnl_unhedged_rupees") == 1234.0
          and fields.get("shadow_hedge_day_pnl_with_hedge_rupees", 0.0) > 1234.0,
          str({k: v for k, v in fields.items() if "shadow" in k}))
    check("soft alerts include basis/hedge/whiplash/major/shadow move",
          all(part in fields["soft_alerts"] for part in (
              "basis_index_cheap", "hedged_basket_candidate",
              "whiplash_ELEVATED", "option_move_major",
              "shadow_hedge_active", "shadow_hedge_profitable")),
          fields.get("soft_alerts"))
    # Also ensure the per-day CSV summary exposes the new fields.
    d.option_positioning = {"NIFTY": d.option_positioning["NIFTY"]}
    d.soft_observability_off = True
    row = mod.LivePaperTrader._soft_daily_row(d)
    check("daily row includes basis/hedge/whiplash",
          row.get("soft_nifty_basis_pp") == -0.3
          and row.get("soft_nifty_hedge_verdict")
          == "hedged_basket_makes_sense_on_option_move_proxy"
          and row.get("soft_nifty_whiplash_level") == "ELEVATED",
          str({k: v for k, v in row.items() if "basis_pp" in k or "whiplash" in k}))
    check("daily row includes shadow cost/benefit/P&L and account impact",
          row.get("soft_nifty_shadow_hedge_status") == "ACTIVE"
          and row.get("soft_nifty_shadow_hedge_cost_rupees", 0.0) > 0.0
          and row.get("soft_nifty_shadow_hedge_benefit_rupees", 0.0) > 0.0
          and row.get("soft_shadow_hedge_cost_rupees", 0.0) > 0.0
          and row.get("soft_shadow_hedge_net_pnl_rupees", 0.0) > 0.0
          and row.get("soft_shadow_hedge_day_pnl_unhedged_rupees") == 1234.0
          and row.get("soft_shadow_hedge_day_pnl_with_hedge_rupees", 0.0) > 1234.0
          and row.get("soft_shadow_hedge_cost_pct_capital") is not None
          and row.get("soft_shadow_hedge_benefit_cost_ratio") is not None,
          str({k: v for k, v in row.items() if "shadow" in k}))
    # Session-end close must not double-count active + closed in the overlay.
    d._close_shadow_hedges("test_close", now=datetime(2026, 12, 23, 15, 40))
    closed_row = mod.LivePaperTrader._soft_daily_row(d)
    check("expE closes shadow hedge at session end without double count",
          d.shadow_hedge_active["NIFTY"] is None
          and len(d.shadow_hedge_closed_history) == 1
          and d.shadow_hedge_latest["NIFTY"].get("status") == "CLOSED"
          and closed_row.get("soft_shadow_hedge_active_count") == 0
          and closed_row.get("soft_shadow_hedge_closed_count") == 1
          and abs(closed_row.get("soft_shadow_hedge_cost_rupees", 0.0)
                  - row.get("soft_shadow_hedge_cost_rupees", 0.0)) < 0.05,
          str({k: v for k, v in closed_row.items() if "shadow" in k}))


def test_daily_row_upsert_bool_soft_fields():
    for label, fname in [
        ("expE", "live_kite_api_paper_trading_expE.py"),
        ("base", "live_kite_api_paper_trading.py"),
    ]:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
        modname = f"{label}_daily_test_mod"
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)

        class _Dummy:
            pass

        d = _Dummy()
        d.cfg = mod.StrategyConfig(soft_observability=True)
        d.tag = label
        d.indices = ["NIFTY"]
        tmpdir = tempfile.mkdtemp(prefix=f"{label}_daily_")
        d._daily_csv_path = str(Path(tmpdir) / f"{label}_daily.csv")
        d._signals_csv_path = str(Path(tmpdir) / f"{label}_signals.csv")
        d._day_stats = lambda day: (0, 0.0)
        d.trades_today = 0
        d.day_realized_pnl = 0.0
        d._day_session_start = datetime(2026, 12, 23, 9, 15)
        d._day_session_end = None
        d._day_reconnects = 0
        d._force_reconnects_today = 0
        d._day_rest_fallbacks = 0
        d._day_reprimes = 0
        d._day_warmup_misses = 0
        d._warmup_ok = {"NIFTY": True}
        d._day_missed_candles = 0
        d._day_drift_bars = 0
        d._day_drift_dhigh = 0.0
        d._day_drift_dlow = 0.0
        d._day_reconcile_bars = 0
        d._day_reconcile_misses = 0
        d._day_max_dd = 0.0
        d._day_max_dd_pct = 0.0
        d.capital = 500000.0
        d.trading_halted_today = False
        d.halt_reason = ""
        d._day_open_gap = {"NIFTY": None}
        d._global_index_daily_row = lambda: {}
        soft_rows = [{}]
        d._soft_daily_row = lambda: soft_rows[0]
        import threading
        d._csv_lock = threading.Lock()
        d._write_daily_row = (
            mod.LivePaperTrader.__dict__["_write_daily_row"].__get__(
                d, mod.LivePaperTrader))

        # First write has no soft columns; second adds bool columns (the schema
        # migration path that failed with "Invalid value 'False' for float64").
        d._write_daily_row("2026-12-23")
        soft_rows[0] = {
            "soft_nifty_basis_alert": False,
            "soft_nifty_hedged_basket_makes_sense": True,
            "soft_nifty_option_move_major": False,
        }
        d._write_daily_row("2026-12-23")
        df = pd.read_csv(d._daily_csv_path)
        check(f"daily upsert widens new bool soft columns ({label})",
              len(df) == 1
              and bool(df.iloc[0]["soft_nifty_hedged_basket_makes_sense"]) is True
              and bool(df.iloc[0]["soft_nifty_basis_alert"]) is False,
              str(df[[c for c in df.columns if "soft_" in c]].to_dict("records")))


def test_reviewed_soft_signal_helpers():
    check("gex regime positive", so.classify_gex_regime(123.0) == "positive")
    check("gex regime negative", so.classify_gex_regime(-1.0) == "negative")
    check("gex regime neutral", so.classify_gex_regime(0.0) == "neutral")
    check("gex regime unavailable", so.classify_gex_regime(None) == "")
    check("vix change pct",
          abs((so.compute_vix_change_pct(22.0, 20.0) or 0.0) - 10.0) < 1e-6)
    check("vix change unavailable",
          so.compute_vix_change_pct(None, 20.0) is None)
    v1 = so.compute_vix1d_proxy(vix_pct=13.0, straddle_pct=1.2, dte_days=4.0)
    check("vix1d prefers scaled straddle",
          abs(v1["vix1d_proxy"] - 0.6) < 1e-6
          and v1["vix1d_source"] == "atm_straddle_daily_scaled", str(v1))
    v2 = so.compute_vix1d_proxy(vix_pct=15.75, straddle_pct=None, dte_days=None)
    check("vix1d falls back to vix/sqrt252",
          abs(v2["vix1d_proxy"] - 15.75 / (252 ** 0.5)) < 0.001
          and v2["vix1d_source"] == "vix_sqrt252", str(v2))
    v3 = so.compute_vix1d_proxy()
    check("vix1d fail-open",
          v3["vix1d_proxy"] is None and v3["vix1d_source"] == "")
    df = pd.DataFrame(
        {"high": [25010.0, 25050.0], "low": [24990.0, 25010.0],
         "close": [25000.0, 25040.0]},
        index=pd.to_datetime(["2026-12-28 09:15", "2026-12-28 09:30"]))
    vw = so.compute_vwap_proxy(df, spot=25100.0)
    twap = ((25010 + 24990 + 25000) / 3.0
            + (25050 + 25010 + 25040) / 3.0) / 2.0
    expected = (25100.0 - twap) / twap * 100.0
    check("vwap proxy distance and label",
          vw["vwap_proxy"] == "spot_twap_15m_session"
          and vw["vwap_side"] == "above"
          and abs(vw["spot_vs_vwap_pct"] - round(expected, 4)) < 1e-6
          and abs(vw["vwap_proxy_value"] - round(twap, 2)) < 0.02, str(vw))
    vw_none = so.compute_vwap_proxy(None, 25100.0)
    check("vwap proxy fail-open",
          vw_none["spot_vs_vwap_pct"] is None and vw_none["vwap_side"] == "")
    long_wick = so.compute_wick_rejection_ratio(
        25000, 25060, 24980, 25020, "LONG")
    short_wick = so.compute_wick_rejection_ratio(
        25000, 25020, 24940, 24980, "SHORT")
    check("wick rejection long/short",
          long_wick == 0.5 and short_wick == 0.5,
          f"{long_wick} / {short_wick}")
    check("wick rejection fail-open",
          so.compute_wick_rejection_ratio(
              25000, 25000, 25000, 25000, "LONG") is None)
    check("volume ratio", so.compute_volume_ratio(3000, 1500) == 2.0)
    check("volume ratio fail-open",
          so.compute_volume_ratio(None, 1500) is None)
    f1 = so.compute_confirmation_flags(2, True)
    f0 = so.compute_confirmation_flags(1, False)
    f_none = so.compute_confirmation_flags(None, None)
    check("confirmation flags",
          f1["would_pass_second_close"] is True
          and f1["would_pass_retest"] is True
          and f0["would_pass_second_close"] is False
          and f0["would_pass_retest"] is False
          and f_none["would_pass_second_close"] is None
          and f_none["would_pass_retest"] is None,
          str((f1, f0, f_none)))


def _load_soft_test_module(name, filename):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_reviewed_soft_dummy(mod, bar_ts):
    class _Dummy:
        pass

    d = _Dummy()
    d.cfg = mod.StrategyConfig(soft_observability=True)
    d.indices = ["NIFTY"]
    d.tag = "test"
    d.constituent_impact_snapshots = {"NIFTY": {
        "breadth_pct": 60.0, "ff_move_pct": 0.4, "ff_breadth_pct": 55.0,
        "breadth_gap_pct": -5.0, "breadth_weight_divergence": False,
        "breadth_ex_top5_pct": 58.0, "ff_move_ex_top5_pct": 0.1,
        "dispersion_pct": 1.6, "weight_coverage": 95.0,
        "top5_weight_pct": 70.0, "top5_impact_pp": 0.3, "rest_impact_pp": 0.1,
        "sectors": [], "daily_regime": {}, "asof": "2026-12-28 10:00",
    }}
    d.soft_latest = {"NIFTY": {
        "index_day_chg_pct": 0.1, "breadth_divergence": "aligned_up",
        "breadth_ma3": 58.0, "breadth_ma5": 57.0, "alerts": [],
    }}
    d.soft_signal_latest = {}
    d.option_positioning = {"NIFTY": {
        "pcr_oi": 0.8, "gex_proxy_cr": -500.0, "call_oi": 1000,
        "put_oi": 800, "expiry": "2026-12-31", "oi_buildup": "neutral",
        "oi_change_pct": 2.5, "spot_change_pct": 0.1,
        "atm_straddle_pct": 1.2, "dte_days": 4.0,
        "option_straddle_chg_pct": 5.0, "option_oi_chg_pct": 2.5,
        "option_spot_chg_pct": 0.1, "option_pcr_chg": -0.12,
        "option_gex_chg_cr": -220.0, "option_move_major": False,
        "option_move_reasons": "", "option_straddle_direction": "expansion",
    }}
    d.arbitrage_latest = {"NIFTY": {}}
    d.basket_hedge_latest = {"NIFTY": {}}
    d.whiplash_latest = {"NIFTY": {}}
    d.shadow_hedge_latest = {"NIFTY": {}}
    d.flow_snapshot = {}
    d.constituent_breakouts = {"NIFTY": {}}
    d._daily_closes_cache = {"NIFTY": None}
    d._today_open = {"NIFTY": 25000.0}
    d._prev_close = {"NIFTY": 24980.0}
    d.last_spot_price = {"NIFTY": 25100.0}
    d.india_vix = 20.0
    d.vix_prev_close = 18.75
    d.global_index_asia_pct = 0.1
    d.global_index_asia_prob = 55.0
    d.global_index_asia_bias = "NEUTRAL"
    d.indicator_df = {"NIFTY": pd.DataFrame(
        {"high": [25010.0, 25050.0], "low": [24990.0, 25010.0],
         "close": [25000.0, 25040.0]},
        index=pd.to_datetime(["2026-12-28 09:15", "2026-12-28 09:30"]))}
    d._fut_vol_cache = {"NIFTY": {
        bar_ts - timedelta(minutes=30): 1000.0,
        bar_ts - timedelta(minutes=15): 2000.0,
        bar_ts: 3000.0,
    }}
    d._futures_volume = lambda idx, ts: d._fut_vol_cache[idx].get(ts)
    d._breakout_level = {"NIFTY": 25000.0}
    d._breakout_side = {"NIFTY": "LONG"}
    d._breakout_close_count = {"NIFTY": 2}
    d._breakout_retest_seen = {"NIFTY": True}
    d._calendar_context = lambda idx: {
        "nearest_expiry": "2026-12-31", "days_to_expiry": 3,
        "is_expiry_day": False, "is_monthly_expiry": False,
        "days_to_monthly_expiry": 3, "rebalance_window": False,
        "rebalance_phase": "", "rebalance_days": None, "rebalance_date": "",
    }
    d._shadow_hedge_context = lambda: {}
    return d


def test_reviewed_soft_fields_on_both_bots():
    bar_ts = datetime(2026, 12, 28, 10, 15)
    ev = {"candle_open": 25000.0, "candle_high": 25060.0,
          "candle_low": 24980.0, "candle_close": 25020.0}
    for label, mod in (
        ("expE", _load_soft_test_module(
            "expE_reviewed_soft_test", "live_kite_api_paper_trading_expE.py")),
        ("expC/expD", _load_soft_test_module(
            "base_reviewed_soft_test", "live_kite_api_paper_trading.py")),
    ):
        d = _make_reviewed_soft_dummy(mod, bar_ts)
        orig_corr = mod.compute_index_correlation
        mod.compute_index_correlation = lambda *a, **k: {
            "corr": 0.5, "window": 20, "regime": "aligned", "n_obs": 30}
        try:
            fields = mod.LivePaperTrader._soft_signal_fields(
                d, "NIFTY", side="LONG", ev=ev, candle_start=bar_ts)
        finally:
            mod.compute_index_correlation = orig_corr
        check(f"{label} reviewed signal soft fields",
              fields.get("option_pcr_chg") == -0.12
              and fields.get("option_gex_chg_cr") == -220.0
              and fields.get("gex_regime") == "negative"
              and abs(fields.get("vix_change_pct", 0.0) - 6.667) < 1e-6
              and fields.get("vix1d_proxy") == 0.6
              and fields.get("vix1d_source") == "atm_straddle_daily_scaled"
              and fields.get("vwap_proxy") == "spot_twap_15m_session"
              and fields.get("vwap_side") == "above"
              and fields.get("spot_vs_vwap_pct") is not None
              and fields.get("wick_rejection_ratio") == 0.5
              and fields.get("volume_ratio") == 2.0
              and fields.get("would_pass_second_close") is True
              and fields.get("would_pass_retest") is True
              and fields.get("vol_timing_signal") == "POSITIVE"
              and fields.get("vol_timing_score") == 1.0
              and "straddle_iv_adequate" in str(
                  fields.get("vol_timing_reasons")),
              str({k: fields.get(k) for k in (
                  "option_pcr_chg", "option_gex_chg_cr", "gex_regime",
                  "vix_change_pct", "vix1d_proxy", "vix1d_source",
                  "vwap_proxy", "vwap_side", "spot_vs_vwap_pct",
                  "wick_rejection_ratio", "volume_ratio",
                  "would_pass_second_close", "would_pass_retest",
                  "vol_timing_signal", "vol_timing_score",
                  "vol_timing_reasons")}))
        # Daily summary exposes the same fields with the per-index prefix.
        d.soft_signal_latest = {"NIFTY": {
            "wick_rejection_ratio": 0.5, "volume_ratio": 2.0,
            "would_pass_second_close": True, "would_pass_retest": True,
        }}
        row = mod.LivePaperTrader._soft_daily_row(d)
        check(f"{label} reviewed daily soft fields",
              row.get("soft_nifty_option_pcr_chg") == -0.12
              and row.get("soft_nifty_option_gex_chg_cr") == -220.0
              and row.get("soft_nifty_gex_regime") == "negative"
              and abs(row.get("soft_nifty_vix_change_pct", 0.0) - 6.667) < 1e-6
              and row.get("soft_nifty_vix1d_proxy") == 0.6
              and row.get("soft_nifty_vix1d_source")
              == "atm_straddle_daily_scaled"
              and row.get("soft_nifty_vwap_proxy") == "spot_twap_15m_session"
              and row.get("soft_nifty_vwap_side") == "above"
              and row.get("soft_nifty_spot_vs_vwap_pct") is not None
              and row.get("soft_nifty_wick_rejection_ratio") == 0.5
              and row.get("soft_nifty_volume_ratio") == 2.0
              and row.get("soft_nifty_would_pass_second_close") is True
              and row.get("soft_nifty_would_pass_retest") is True
              and row.get("soft_nifty_vol_timing_signal") == "POSITIVE"
              and row.get("soft_nifty_vol_timing_score") == 1.0,
              str({k: row.get(k) for k in (
                  "soft_nifty_option_pcr_chg",
                  "soft_nifty_option_gex_chg_cr",
                  "soft_nifty_gex_regime", "soft_nifty_vix_change_pct",
                  "soft_nifty_vix1d_proxy", "soft_nifty_vix1d_source",
                  "soft_nifty_vwap_proxy", "soft_nifty_vwap_side",
                  "soft_nifty_spot_vs_vwap_pct",
                  "soft_nifty_wick_rejection_ratio",
                  "soft_nifty_volume_ratio",
                  "soft_nifty_would_pass_second_close",
                  "soft_nifty_would_pass_retest",
                  "soft_nifty_vol_timing_signal",
                  "soft_nifty_vol_timing_score")}))


def test_base_option_positioning_port():
    mod = _load_soft_test_module(
        "base_option_pos_test", "live_kite_api_paper_trading.py")
    check("base bot has option positioning and flows hooks",
          hasattr(mod.LivePaperTrader, "_fetch_option_positioning")
          and hasattr(mod.LivePaperTrader, "_maybe_fetch_flows"))

    class _Dummy:
        pass

    d = _Dummy()
    d.cfg = mod.StrategyConfig(
        soft_observability=True, option_positioning_strikes=2)
    d.indices = ["NIFTY"]
    d._last_option_positioning_fetch = None
    d.last_spot_price = {"NIFTY": 25050.0}
    d.india_vix = 15.0
    d.option_positioning = {}
    d.oi_history = {}
    rows = []
    for strike in (25000, 25100):
        for typ in ("CE", "PE"):
            rows.append({
                "name": "NIFTY", "segment": "NFO-OPT",
                "expiry": pd.Timestamp("2026-12-31"),
                "strike": float(strike), "instrument_type": typ,
                "lot_size": 75,
                "tradingsymbol": f"NIFTY{strike}{typ}",
            })
    d.instruments_nfo = pd.DataFrame(rows)
    state = {"call_oi": 1200.0, "put_oi": 800.0}

    class _Kite:
        def quote(self, keys):
            return {
                k: {
                    "oi": (state["call_oi"] if k.endswith("CE")
                           else state["put_oi"]),
                    "last_price": 100.0 if k.endswith("CE") else 80.0,
                }
                for k in keys
            }

    d.kite = _Kite()
    orig_now = mod.now_ist
    try:
        mod.now_ist = lambda: datetime(2026, 12, 28, 10, 0)
        mod.LivePaperTrader._fetch_option_positioning(d)
        first = dict(d.option_positioning.get("NIFTY") or {})
        state["call_oi"] = 1500.0
        state["put_oi"] = 1100.0
        mod.now_ist = lambda: datetime(2026, 12, 28, 10, 16)
        mod.LivePaperTrader._fetch_option_positioning(d)
        second = dict(d.option_positioning.get("NIFTY") or {})
    finally:
        mod.now_ist = orig_now
    check("base option positioning populates movement fields",
          bool(first) and bool(second)
          and second.get("option_pcr_chg") is not None
          and second.get("option_gex_chg_cr") is not None
          and second.get("oi_buildup") is not None,
          str(second))


def test_adaptive_body_threshold():
    mod = _load_soft_test_module(
        "base_adaptive_body_test", "live_kite_api_paper_trading.py")
    fn = mod.adaptive_body_threshold
    eff, reasons = fn(1.0)
    check("adaptive body no inputs = base", eff == 1.0 and reasons == [])
    eff, reasons = fn(1.0, whiplash_level="LOW")
    check("adaptive body LOW lowers by step", eff == 0.8,
          str((eff, reasons)))
    eff, reasons = fn(1.0, whiplash_level="ELEVATED")
    check("adaptive body ELEVATED raises by step", eff == 1.2,
          str((eff, reasons)))
    eff, reasons = fn(1.0, whiplash_level="HIGH", realized_vs_implied=1.2,
                      breadth_gap_pct=-10.5)
    check("adaptive body HIGH + realized>1 + gap>=10",
          eff == 1.2 and len(reasons) == 3, str((eff, reasons)))
    eff, reasons = fn(1.0, whiplash_level="LOW", realized_vs_implied=1.5,
                      breadth_gap_pct=-3.0)
    check("adaptive body LOW + realized>1 lowers to 0.6", eff == 0.6,
          str((eff, reasons)))
    eff, reasons = fn(1.0, whiplash_level="ELEVATED", breadth_gap_pct=12.0)
    check("adaptive body clamp max 1.4", eff == 1.4, str((eff, reasons)))
    eff, reasons = fn(0.4, whiplash_level="LOW", realized_vs_implied=2.0)
    check("adaptive body clamp min 0.2", eff == 0.2, str((eff, reasons)))
    eff, reasons = fn(0.0, whiplash_level="ELEVATED")
    check("adaptive body off stays off", eff == 0.0 and reasons == [])

    class _Dummy:
        pass

    d = _Dummy()
    d.cfg = mod.StrategyConfig(soft_observability=True,
                               min_breakout_body_mult=1.0,
                               body_min_adaptive=True)
    d.whiplash_latest = {"NIFTY": {"whiplash_level": "ELEVATED"}}
    d.arbitrage_latest = {"NIFTY": {"realized_vs_implied_ratio": 0.3}}
    d.constituent_impact_snapshots = {"NIFTY": {"breadth_gap_pct": 9.3}}
    eff, reasons = mod.LivePaperTrader._effective_body_mult(d, "NIFTY")
    check("adaptive body method reads live regime fields",
          eff == 1.2 and "whiplash_ELEVATED(+0.20)" in reasons,
          str((eff, reasons)))
    d.cfg.body_min_adaptive = False
    eff, reasons = mod.LivePaperTrader._effective_body_mult(d, "NIFTY")
    check("adaptive body disabled returns base", eff == 1.0 and reasons == [])


def test_vol_timing_soft_signal():
    vt = so.classify_vol_timing(realized_vs_implied=1.2, option_straddle_pct=1.5)
    check("vol timing favorable inputs -> POSITIVE",
          vt["vol_timing_signal"] == "POSITIVE"
          and vt["vol_timing_score"] == 2.0
          and "realized_ge_implied" in vt["vol_timing_reasons"]
          and "straddle_iv_adequate" in vt["vol_timing_reasons"], str(vt))
    vt = so.classify_vol_timing(realized_vs_implied=0.3,
                                option_straddle_pct=0.4)
    check("vol timing headwind inputs -> NEGATIVE",
          vt["vol_timing_signal"] == "NEGATIVE"
          and vt["vol_timing_score"] == -2.0
          and "realized_lt_implied" in vt["vol_timing_reasons"]
          and "straddle_iv_compressed" in vt["vol_timing_reasons"], str(vt))
    vt = so.classify_vol_timing(realized_vs_implied=0.7,
                                option_straddle_pct=1.2)
    check("vol timing mixed inputs -> POSITIVE score +1",
          vt["vol_timing_signal"] == "POSITIVE"
          and vt["vol_timing_score"] == 1.0, str(vt))
    vt = so.classify_vol_timing(realized_vs_implied=0.7,
                                option_straddle_pct=0.4)
    check("vol timing mixed inputs -> NEGATIVE score -1",
          vt["vol_timing_signal"] == "NEGATIVE"
          and vt["vol_timing_score"] == -1.0, str(vt))
    vt = so.classify_vol_timing(realized_vs_implied=None,
                                option_straddle_pct=None)
    check("vol timing missing inputs fail-open NEUTRAL",
          vt["vol_timing_signal"] == "NEUTRAL"
          and vt["vol_timing_score"] == 0.0
          and vt["vol_timing_reasons"] == "none", str(vt))
    vt = so.classify_vol_timing(realized_vs_implied=1.0,
                                option_straddle_pct=1.0)
    check("vol timing threshold boundaries inclusive favorable",
          vt["vol_timing_signal"] == "POSITIVE"
          and vt["vol_timing_score"] == 2.0, str(vt))


def test_backtest_short_simulation():
    import numpy as np
    from backtest_breadth_2y import simulate_trade

    def _sim(side, bars, *, target=0.30, scale=0.20):
        # bars are the post-signal bars as (high, low, close) tuples; prepend
        # the signal bar itself (not traded by simulate_trade).
        highs = [100.0] + [b[0] for b in bars]
        lows = [100.0] + [b[1] for b in bars]
        closes = [100.0] + [b[2] for b in bars]
        idx = pd.date_range("2026-12-01 10:00", periods=len(highs),
                            freq="15min")
        df = pd.DataFrame({"High": highs, "Low": lows, "Close": closes},
                          index=idx)
        sig = {"side": side, "entry_spot": 100.0, "datetime": idx[0]}
        return simulate_trade(df, sig, len(df) - 1, 60.0, 0.08,
                              target, scale, 0.5)

    out = _sim(1, [(110.0, 100.0, 105.0)], scale=0.0)
    check("backtest LONG target on High", out["exit"] == "TARGET"
          and abs(out["r"] - 3.75) < 1e-9, str(out))
    out = _sim(1, [(101.0, 98.5, 99.0)], scale=0.0)
    check("backtest LONG stop on Low", out["exit"] == "STOP"
          and abs(out["r"] + 1.0) < 1e-9, str(out))

    out = _sim(-1, [(100.0, 90.0, 95.0)], scale=0.0)
    check("backtest SHORT target on Low", out["exit"] == "TARGET"
          and abs(out["r"] - 3.75) < 1e-9 and out["mfe"] > 0, str(out))
    out = _sim(-1, [(102.0, 99.0, 101.0)], scale=0.0)
    check("backtest SHORT stop on High", out["exit"] == "STOP"
          and abs(out["r"] + 1.0) < 1e-9, str(out))
    out = _sim(-1, [(100.0, 99.7, 100.0), (100.5, 99.9, 100.2)],
               target=0.50, scale=0.10)
    check("backtest SHORT scale then SCALED_SL",
          out["exit"] == "SCALED_SL" and out["scaled"] is True
          and abs(out["r"] - 0.3125) < 1e-9, str(out))
    out = _sim(-1, [(100.05, 99.8, 99.9), (100.0, 99.8, 99.9)])
    check("backtest SHORT EOD close move",
          out["exit"] == "EOD" and abs(out["r"] - 0.75) < 1e-9, str(out))


def test_daily_report_quality_helpers():
    import daily_report as dr
    sig = pd.DataFrame({
        "signal_id": ["s1", "s2", "s3", "s4"],
        "signal_quality": ["POSITIVE", "POSITIVE", "NEGATIVE", "NEUTRAL"],
    })
    trd = pd.DataFrame({
        "signal_id": ["s1", "s2", "s3"],
        "net_r": [2.0, -1.0, -1.0],
        "net_pnl": [2000.0, -1000.0, -1000.0],
        "outcome": ["TARGET", "STOP", "STOP"],
    })
    merged = sig.merge(
        trd.rename(columns={"net_r": "_net_r", "net_pnl": "_net_pnl",
                            "outcome": "_outcome"}),
        on="signal_id", how="left")
    stats = dr._quality_bucket_stats(merged, "signal_quality")
    check("quality bucket stats POSITIVE",
          stats["POSITIVE"]["signals"] == 2
          and stats["POSITIVE"]["traded"] == 2
          and abs(stats["POSITIVE"]["avg_r"] - 0.5) < 1e-9
          and abs(stats["POSITIVE"]["total_r"] - 1.0) < 1e-9
          and abs(stats["POSITIVE"]["win_rate"] - 50.0) < 1e-9,
          str(stats.get("POSITIVE")))
    check("quality bucket stats NEGATIVE",
          stats["NEGATIVE"]["signals"] == 1
          and stats["NEGATIVE"]["traded"] == 1
          and abs(stats["NEGATIVE"]["avg_r"] + 1.0) < 1e-9,
          str(stats.get("NEGATIVE")))
    check("quality bucket stats NEUTRAL untraded",
          stats["NEUTRAL"]["signals"] == 1
          and stats["NEUTRAL"]["traded"] == 0
          and stats["NEUTRAL"]["avg_r"] is None,
          str(stats.get("NEUTRAL")))


def test_daily_report_market_retrospective():
    import daily_report as dr

    bars = pd.DataFrame({
        "bar_start": pd.to_datetime([
            "2026-12-29 09:15", "2026-12-29 09:30", "2026-12-29 09:45",
            "2026-12-29 10:00", "2026-12-29 10:15"]),
        "open": [100.5, 100.5, 100.0, 99.0, 97.5],
        "high": [101.0, 101.0, 100.2, 99.2, 97.8],
        "low": [99.8, 99.5, 98.8, 96.5, 96.0],
        "close": [100.5, 100.0, 99.0, 97.0, 96.5],
    })
    cands = dr._scan_mc_breakdown(bars, "NIFTY")
    short = [c for c in cands if c["side"] == "SHORT"]
    check("retro mc breakdown detects short",
          len(short) == 1 and short[0]["template"] == "mc_breakdown"
          and short[0]["entry"] == 99.0 and short[0]["stop"] == 101.0,
          str(short))
    check("retro mc breakdown computes EOD move/R",
          abs(short[0]["move_pts"] - 2.5) < 1e-9
          and abs(short[0]["r_multiple"] - 1.25) < 1e-9,
          str(short[0]))

    stop_bars = pd.DataFrame({
        "bar_start": pd.to_datetime(["2026-12-29 09:15", "2026-12-29 09:30"]),
        "open": [100.0, 100.0], "high": [100.5, 103.0],
        "low": [99.5, 99.0], "close": [100.0, 102.0],
    })
    stopped = dr._eval_retro_trade(stop_bars, "NIFTY", "test", "SHORT", 0, 102.0)
    check("retro stop hits and returns -1R",
          stopped is not None and stopped["exit_reason"] == "STOP"
          and abs(stopped["r_multiple"] + 1.0) < 1e-9,
          str(stopped))

    stats = dr._retro_session_stats(bars, 100.0)
    check("retro session gap/range stats",
          abs(stats["gap_pct"] - 0.5) < 1e-9
          and abs(stats["range_pts"] - 5.0) < 1e-9
          and stats["high_time"].strftime("%H:%M") == "09:15",
          str(stats))

    top_cands = [
        {"index": "BANKNIFTY", "template": "mc_breakdown", "side": "SHORT",
         "move_pct": 2.0, "r_multiple": 2.0, "move_pts": 2.0},
        {"index": "BANKNIFTY", "template": "opening_range", "side": "SHORT",
         "move_pct": 1.8, "r_multiple": 1.8, "move_pts": 1.8},
        {"index": "NIFTY", "template": "mc_breakdown", "side": "SHORT",
         "move_pct": 1.5, "r_multiple": 1.5, "move_pts": 1.5},
    ]
    top = dr._pick_top_retro_opportunities(top_cands, 2)
    check("retro top2 prefers distinct indices",
          len(top) == 2 and {c["index"] for c in top} == {"BANKNIFTY", "NIFTY"},
          str([(c["index"], c["move_pct"]) for c in top]))
    suggestion = dr._retro_strategy_suggestion(short[0])
    check("retro suggestion is paper-only",
          "paper-only" in suggestion.lower(), suggestion)


def _bind_fg_option_helpers(d, mod):
    """Bind failed-gap option helpers onto lightweight test dummies."""
    import types
    cls = mod.LivePaperTrader
    for name in (
        "_fg_option_blank_fields", "_fg_option_ltp",
        "_fg_option_open_plan", "_fg_option_complete_plan",
        "_fg_option_quote", "_fg_option_plan_for_bar",
        "_fg_option_exit_fields", "_fg_option_premium_stop_hit",
        "_fg_option_slot_get", "_fg_option_slot_set",
        "_fg_prefetch_shadow_quotes",
        "_fg_quote_pool_get",
        "_fg_option_from_ledger_row", "_fg_history_eod_close",
        "_fg_log_shadow_entry", "_fg_log_shadow_exit",
    ):
        setattr(d, name, types.MethodType(getattr(cls, name), d))
    return d


def _fg_make_dummy(mod):
    """Minimal in-memory trader for failed-gap shadow state-machine tests."""
    import threading
    from types import SimpleNamespace

    d = SimpleNamespace()
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=__import__("datetime").time(13, 0))
    d.indices = ["NIFTY"]
    d._fg_state = {"NIFTY": None}
    d._fg_day_open = {"NIFTY": None}
    d._fg_gap_pct = {"NIFTY": None}
    d._fg_morning_high = {"NIFTY": None}
    d._fg_mc_low = {"NIFTY": None}
    d._fg_failure_time = {"NIFTY": None}
    d._fg_signal_time = {"NIFTY": None}
    d._fg_signal_close = {"NIFTY": None}
    d._fg_stop = {"NIFTY": None}
    d._fg_entry_price = {"NIFTY": None}
    d._fg_entry_time = {"NIFTY": None}
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.last_spot_price = {"NIFTY": None}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._csv_lock = threading.Lock()
    d._fg_soft_fields = lambda index: {}
    d._fg_log_signal = lambda *a: None
    d._fg_log_trade = lambda *a: None
    d._fg_log_trade_exit = lambda *a: None
    _bind_fg_option_helpers(d, mod)
    return d


def _fgd_make_dummy(mod, tmpdir=None, **cfg_overrides):
    """Minimal in-memory trader for failed-gap-down long shadow tests."""
    import tempfile
    import threading
    from pathlib import Path
    from types import SimpleNamespace

    cfg_kwargs = dict(
        failed_gap_down_shadow=True,
        fg_gap_min_pct=0.10,
        fg_last_signal_time=__import__("datetime").time(13, 0),
    )
    cfg_kwargs.update(cfg_overrides)
    d = SimpleNamespace()
    d.cfg = mod.StrategyConfig(**cfg_kwargs)
    d.indices = ["NIFTY"]
    for name in (
        "_fgd_state", "_fgd_day_open", "_fgd_gap_pct", "_fgd_morning_low",
        "_fgd_mc_high", "_fgd_failure_time", "_fgd_signal_time",
        "_fgd_signal_close", "_fgd_stop", "_fgd_entry_price",
        "_fgd_entry_time",
    ):
        setattr(d, name, {"NIFTY": None})
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.last_spot_price = {"NIFTY": None}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._csv_lock = threading.Lock()
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="fgd_test_")
    d._fgd_signals_csv_path = str(Path(tmpdir) / "fgd_signals.csv")
    d._fgd_trades_csv_path = str(Path(tmpdir) / "fgd.csv")

    def _append(path, row):
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8")

    d._append_csv_row = _append
    d._fg_soft_fields = lambda index: {}
    d._fgd_log_signal = lambda *a: mod.LivePaperTrader._fgd_log_signal(d, *a)
    d._fgd_log_trade = lambda *a: mod.LivePaperTrader._fgd_log_trade(d, *a)
    d._fgd_log_trade_exit = lambda *a: mod.LivePaperTrader._fgd_log_trade_exit(d, *a)
    _bind_fg_option_helpers(d, mod)
    return d


def _fg_option_dummy(mod, arm="fg", tmpdir=None, quotes=None,
                     fetch_none=False, resolve_none=False, **cfg_overrides):
    """Minimal trader with fake ATM resolution and REST LTP for option sim."""
    import tempfile
    import threading
    import types
    from datetime import date, time as dtime
    from types import SimpleNamespace

    cfg_kwargs = dict(
        failed_gap_shadow=(arm == "fg"),
        failed_gap_down_shadow=(arm == "fgd"),
        fg_gap_min_pct=0.10,
        fg_last_signal_time=dtime(13, 0),
        sl_pct=0.20,
        slippage_points=0.5,
        max_risk_per_trade=6000.0,
        fg_quote_wait_seconds=1.0,
    )
    cfg_kwargs.update(cfg_overrides)
    d = SimpleNamespace()
    d.cfg = mod.StrategyConfig(**cfg_kwargs)
    d.indices = ["NIFTY"]
    for prefix in ("_fg", "_fgd"):
        for suffix in (
            "_state", "_day_open", "_gap_pct", "_morning_high",
            "_morning_low", "_mc_low", "_mc_high", "_failure_time",
            "_signal_time", "_signal_close", "_stop", "_entry_price",
            "_entry_time", "_option",
        ):
            setattr(d, prefix + suffix, {"NIFTY": None})
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.last_spot_price = {"NIFTY": None}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._fg_quote_cache = {"NIFTY": {}}
    d._fg_plan_cache = {"NIFTY": {}}
    d._fg_prefetch_bar = {"NIFTY": None}
    d._csv_lock = threading.RLock()
    d.quotes = quotes if quotes is not None else {}
    d.fetch_calls = []
    d.resolve_calls = []

    tmpdir = tmpdir or tempfile.mkdtemp(prefix="fg_opt_")
    d._fg_signals_csv_path = str(Path(tmpdir) / "fg_signals.csv")
    d._fg_trades_csv_path = str(Path(tmpdir) / "fg.csv")
    d._fgd_signals_csv_path = str(Path(tmpdir) / "fgd_signals.csv")
    d._fgd_trades_csv_path = str(Path(tmpdir) / "fgd.csv")

    def _append(path, row):
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8")

    d._append_csv_row = _append
    d._fg_soft_fields = lambda index: {}
    cls = mod.LivePaperTrader
    for name in ("_fg_log_signal", "_fg_log_trade", "_fg_log_trade_exit",
                 "_fgd_log_signal", "_fgd_log_trade", "_fgd_log_trade_exit"):
        setattr(d, name, types.MethodType(getattr(cls, name), d))
    _bind_fg_option_helpers(d, mod)

    def _resolve(spot, option_type, index, with_reason=False):
        d.resolve_calls.append((float(spot), option_type, index))
        if resolve_none:
            return (None, "no_contract") if with_reason else None
        symbol = f"NIFTY26DEC25000{option_type}"
        token = 5001 if option_type == "CE" else 5000
        value = (symbol, token, 25, date(2026, 12, 31), 25000.0)
        return (value, "") if with_reason else value

    d._resolve_atm_option = _resolve

    def _fetch_ltp(symbol, exchange="NFO", attempts=None):
        d.fetch_calls.append((symbol, exchange, attempts))
        if fetch_none:
            return None
        return d.quotes[symbol]

    d._fetch_ltp = _fetch_ltp
    return d


def _fg_option_step(d, mod, arm, hh, mm, op, hi, lo, cl, quote=None,
                    prefetch=True):
    """Send one closed 15m bar through option prefetch + shadow handler."""
    symbol = ("NIFTY26DEC25000PE" if arm == "fg"
              else "NIFTY26DEC25000CE")
    if quote is not None:
        d.quotes[symbol] = quote
    bar = _fg_bar(hh, mm, op, hi, lo, cl)
    before = len(d.fetch_calls)
    if prefetch:
        d._fg_prefetch_shadow_quotes(bar, "NIFTY")
    prefetch_calls = len(d.fetch_calls) - before
    before_handler = len(d.fetch_calls)
    if arm == "fg":
        mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    else:
        mod.LivePaperTrader._on_failed_gap_down_shadow_candle(
            d, bar, "NIFTY")
    handler_calls = len(d.fetch_calls) - before_handler
    return prefetch_calls, handler_calls


def _fg_bar(hh, mm, op, hi, lo, cl):
    return {"start": datetime(2026, 12, 29, hh, mm),
            "open": op, "high": hi, "low": lo, "close": cl}


def test_failed_gap_shadow_gap_below_threshold():
    """Gap below 0.10% should not arm the shadow arm."""
    import importlib.util, os, tempfile, threading
    from datetime import datetime, time as dtime, timedelta
    from pathlib import Path
    import pandas as pd

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod"] = mod
    spec.loader.exec_module(mod)

    class _Dummy:
        pass
    d = _Dummy()
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=dtime(13, 0))
    d.indices = ["NIFTY"]
    d._fg_state = {"NIFTY": None}
    d._fg_day_open = {"NIFTY": None}
    d._fg_gap_pct = {"NIFTY": None}
    d._fg_morning_high = {"NIFTY": None}
    d._fg_mc_low = {"NIFTY": None}
    d._fg_failure_time = {"NIFTY": None}
    d._fg_signal_time = {"NIFTY": None}
    d._fg_signal_close = {"NIFTY": None}
    d._fg_stop = {"NIFTY": None}
    d._fg_entry_price = {"NIFTY": None}
    d._fg_entry_time = {"NIFTY": None}
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._csv_lock = threading.Lock()
    d._append_csv_row = lambda path, row: (
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8"))
    # Use production logging methods so serialization is covered too.
    d._fg_soft_fields = lambda index: {}
    d._fg_log_signal = lambda *a: mod.LivePaperTrader._fg_log_signal(d, *a)
    d._fg_log_trade = lambda *a: mod.LivePaperTrader._fg_log_trade(d, *a)
    d._fg_log_trade_exit = lambda *a: mod.LivePaperTrader._fg_log_trade_exit(d, *a)
    _bind_fg_option_helpers(d, mod)
    tmpdir = tempfile.mkdtemp(prefix="fg_test_")
    d._fg_signals_csv_path = str(Path(tmpdir) / "fg_signals.csv")
    d._fg_trades_csv_path = str(Path(tmpdir) / "fg.csv")

    # 09:15 bar: gap up only 0.05% (below threshold) -> should not arm.
    bar = {"start": datetime(2026, 12, 29, 9, 15),
           "open": 25012.5, "high": 25020.0, "low": 25010.0, "close": 25015.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: gap below threshold does not arm",
          d._fg_state["NIFTY"] is None or d._fg_state["NIFTY"] == "idle",
          str(d._fg_state["NIFTY"]))


def test_failed_gap_shadow_gap_down_no_signal():
    """Gap-down day should not arm the shadow arm (short only on gap-up)."""
    import importlib.util, os, tempfile, threading
    from datetime import datetime, time as dtime
    from pathlib import Path

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod2"] = mod
    spec.loader.exec_module(mod)

    class _Dummy:
        pass
    d = _Dummy()
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=dtime(13, 0))
    d.indices = ["NIFTY"]
    d._fg_state = {"NIFTY": None}
    d._fg_day_open = {"NIFTY": None}
    d._fg_gap_pct = {"NIFTY": None}
    d._fg_morning_high = {"NIFTY": None}
    d._fg_mc_low = {"NIFTY": None}
    d._fg_failure_time = {"NIFTY": None}
    d._fg_signal_time = {"NIFTY": None}
    d._fg_signal_close = {"NIFTY": None}
    d._fg_stop = {"NIFTY": None}
    d._fg_entry_price = {"NIFTY": None}
    d._fg_entry_time = {"NIFTY": None}
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._csv_lock = threading.Lock()
    d._append_csv_row = lambda path, row: (
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8"))
    # Minimal fg shadow logging methods on the dummy (real ones live on
    # LivePaperTrader; the state machine calls them via self).
    d._fg_soft_fields = lambda index: {}
    d._fg_log_signal = lambda *a: d._append_csv_row(
        d._fg_signals_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "signal_time": a[1], "gap_pct": a[2], "day_open": a[3],
         "mc_low": a[4], "morning_high": a[5], "failure_time": None,
         "entry_spot": None, "stop_spot": a[5], "risk_pts": None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    d._fg_log_trade = lambda *a: d._append_csv_row(
        d._fg_trades_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "entry_time": a[1], "entry_spot": a[2], "stop_spot": a[3],
         "risk_pts": (a[3] - a[2]) if a[2] is not None and a[3] is not None else None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    def _fg_log_trade_exit_dummy(index, exit_time, exit_price, exit_reason):
        path = d._fg_trades_csv_path
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return
        df = pd.read_csv(path)
        mask = (df["index"] == index) & df["exit_reason"].isna()
        if not mask.any():
            return
        idx = df.index[mask][-1]
        entry = float(df.loc[idx, "entry_spot"])
        stop = float(df.loc[idx, "stop_spot"])
        move_pts = entry - float(exit_price)
        risk_pts = stop - entry
        r_multiple = (move_pts / risk_pts) if risk_pts > 0 else None
        df.at[idx, "exit_time"] = exit_time
        df.at[idx, "exit_spot"] = float(exit_price)
        df.at[idx, "exit_reason"] = exit_reason
        df.at[idx, "move_pts"] = move_pts
        df.at[idx, "r_multiple"] = r_multiple
        df.to_csv(path, index=False, encoding="utf-8")
    d._fg_log_trade_exit = _fg_log_trade_exit_dummy
    _bind_fg_option_helpers(d, mod)
    tmpdir = tempfile.mkdtemp(prefix="fg_test_")
    d._fg_signals_csv_path = str(Path(tmpdir) / "fg_signals.csv")
    d._fg_trades_csv_path = str(Path(tmpdir) / "fg.csv")

    # 09:15 bar: gap down -0.20% -> should not arm (short only on gap-up).
    bar = {"start": datetime(2026, 12, 29, 9, 15),
           "open": 24950.0, "high": 24960.0, "low": 24940.0, "close": 24955.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: gap-down does not arm",
          d._fg_state["NIFTY"] is None or d._fg_state["NIFTY"] == "idle",
          str(d._fg_state["NIFTY"]))


def test_failed_gap_shadow_full_short_trade():
    """Gap up -> failure -> close below mc_low -> short, stop hit, -1R."""
    import importlib.util, os, tempfile, threading
    from datetime import datetime, time as dtime
    from pathlib import Path

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod3", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod3"] = mod
    spec.loader.exec_module(mod)

    class _Dummy:
        pass
    d = _Dummy()
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=dtime(13, 0))
    d.indices = ["NIFTY"]
    d._fg_state = {"NIFTY": None}
    d._fg_day_open = {"NIFTY": None}
    d._fg_gap_pct = {"NIFTY": None}
    d._fg_morning_high = {"NIFTY": None}
    d._fg_mc_low = {"NIFTY": None}
    d._fg_failure_time = {"NIFTY": None}
    d._fg_signal_time = {"NIFTY": None}
    d._fg_signal_close = {"NIFTY": None}
    d._fg_stop = {"NIFTY": None}
    d._fg_entry_price = {"NIFTY": None}
    d._fg_entry_time = {"NIFTY": None}
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._csv_lock = threading.Lock()
    d._append_csv_row = lambda path, row: (
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8"))
    # Minimal fg shadow logging methods on the dummy (real ones live on
    # LivePaperTrader; the state machine calls them via self).
    d._fg_soft_fields = lambda index: {}
    d._fg_log_signal = lambda *a: d._append_csv_row(
        d._fg_signals_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "signal_time": a[1], "gap_pct": a[2], "day_open": a[3],
         "mc_low": a[4], "morning_high": a[5], "failure_time": None,
         "entry_spot": None, "stop_spot": a[5], "risk_pts": None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    d._fg_log_trade = lambda *a: d._append_csv_row(
        d._fg_trades_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "entry_time": a[1], "entry_spot": a[2], "stop_spot": a[3],
         "risk_pts": (a[3] - a[2]) if a[2] is not None and a[3] is not None else None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    def _fg_log_trade_exit_dummy(index, exit_time, exit_price, exit_reason):
        path = d._fg_trades_csv_path
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return
        df = pd.read_csv(path)
        mask = (df["index"] == index) & df["exit_reason"].isna()
        if not mask.any():
            return
        idx = df.index[mask][-1]
        entry = float(df.loc[idx, "entry_spot"])
        stop = float(df.loc[idx, "stop_spot"])
        move_pts = entry - float(exit_price)
        risk_pts = stop - entry
        r_multiple = (move_pts / risk_pts) if risk_pts > 0 else None
        df.at[idx, "exit_time"] = exit_time
        df.at[idx, "exit_spot"] = float(exit_price)
        df.at[idx, "exit_reason"] = exit_reason
        df.at[idx, "move_pts"] = move_pts
        df.at[idx, "r_multiple"] = r_multiple
        df.to_csv(path, index=False, encoding="utf-8")
    d._fg_log_trade_exit = _fg_log_trade_exit_dummy
    _bind_fg_option_helpers(d, mod)
    tmpdir = tempfile.mkdtemp(prefix="fg_test_")
    d._fg_signals_csv_path = str(Path(tmpdir) / "fg_signals.csv")
    d._fg_trades_csv_path = str(Path(tmpdir) / "fg.csv")

    # 09:15: gap up 0.20% -> arm.
    bar = {"start": datetime(2026, 12, 29, 9, 15),
           "open": 25050.0, "high": 25060.0, "low": 25040.0, "close": 25050.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: armed on gap up", d._fg_state["NIFTY"] == "armed",
          str(d._fg_state["NIFTY"]))

    # 09:30: mother bar low = 25040.
    bar = {"start": datetime(2026, 12, 29, 9, 30),
           "open": 25050.0, "high": 25070.0, "low": 25040.0, "close": 25060.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: mc_low captured", d._fg_mc_low["NIFTY"] == 25040.0,
          str(d._fg_mc_low["NIFTY"]))
    check("fg: still armed after mc bar", d._fg_state["NIFTY"] == "armed",
          str(d._fg_state["NIFTY"]))

    # 09:45: close below day open (25050) -> failure.
    bar = {"start": datetime(2026, 12, 29, 9, 45),
           "open": 25040.0, "high": 25050.0, "low": 25030.0, "close": 25035.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: failed on close below day open",
          d._fg_state["NIFTY"] == "failed", str(d._fg_state["NIFTY"]))

    # 10:00: close still above mc_low (25040) -> still failed.
    bar = {"start": datetime(2026, 12, 29, 10, 0),
           "open": 25035.0, "high": 25045.0, "low": 25030.0, "close": 25042.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: still failed (close above mc_low)",
          d._fg_state["NIFTY"] == "failed", str(d._fg_state["NIFTY"]))

    # 10:15: close below mc_low (25040) -> signal. Stop = morning high (25070).
    bar = {"start": datetime(2026, 12, 29, 10, 15),
           "open": 25040.0, "high": 25050.0, "low": 25030.0, "close": 25038.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: signaled on close below mc_low",
          d._fg_state["NIFTY"] == "signaled", str(d._fg_state["NIFTY"]))
    check("fg: stop = morning high", d._fg_stop["NIFTY"] == 25070.0,
          str(d._fg_stop["NIFTY"]))

    # 10:30: entry at next bar open (25040).
    bar = {"start": datetime(2026, 12, 29, 10, 30),
           "open": 25040.0, "high": 25060.0, "low": 25030.0, "close": 25050.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: in_trade after entry", d._fg_state["NIFTY"] == "in_trade",
          str(d._fg_state["NIFTY"]))
    check("fg: entry price = next bar open", d._fg_entry_price["NIFTY"] == 25040.0,
          str(d._fg_entry_price["NIFTY"]))

    # 10:45: high hits stop (25070) -> STOP, -1R.
    bar = {"start": datetime(2026, 12, 29, 10, 45),
           "open": 25050.0, "high": 25075.0, "low": 25040.0, "close": 25060.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: done after stop hit", d._fg_state["NIFTY"] == "done",
          str(d._fg_state["NIFTY"]))

    # Verify in-memory trade values (CSV writing exercised by
    # test_failed_gap_shadow_daily_report).
    check("fg: stop was morning high", d._fg_stop["NIFTY"] == 25070.0,
          str(d._fg_stop["NIFTY"]))
    check("fg: entry price was next bar open",
          d._fg_entry_price["NIFTY"] == 25040.0,
          str(d._fg_entry_price["NIFTY"]))


def test_failed_gap_shadow_eod_exit():
    """Gap up -> failure -> signal -> entry -> EOD exit (no stop hit)."""
    import importlib.util, os, tempfile, threading
    from datetime import datetime, time as dtime
    from pathlib import Path

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod4", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod4"] = mod
    spec.loader.exec_module(mod)

    class _Dummy:
        pass
    d = _Dummy()
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=dtime(13, 0))
    d.indices = ["NIFTY"]
    d._fg_state = {"NIFTY": None}
    d._fg_day_open = {"NIFTY": None}
    d._fg_gap_pct = {"NIFTY": None}
    d._fg_morning_high = {"NIFTY": None}
    d._fg_mc_low = {"NIFTY": None}
    d._fg_failure_time = {"NIFTY": None}
    d._fg_signal_time = {"NIFTY": None}
    d._fg_signal_close = {"NIFTY": None}
    d._fg_stop = {"NIFTY": None}
    d._fg_entry_price = {"NIFTY": None}
    d._fg_entry_time = {"NIFTY": None}
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._csv_lock = threading.Lock()
    d._append_csv_row = lambda path, row: (
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8"))
    # Use the real logging methods (including the CSV exit rewrite) so this
    # test covers the all-open-ledger dtype transition as well as EOD timing.
    d._fg_soft_fields = lambda index: {}
    d._fg_log_signal = lambda *a: mod.LivePaperTrader._fg_log_signal(d, *a)
    d._fg_log_trade = lambda *a: mod.LivePaperTrader._fg_log_trade(d, *a)
    d._fg_log_trade_exit = lambda *a: mod.LivePaperTrader._fg_log_trade_exit(d, *a)
    _bind_fg_option_helpers(d, mod)
    tmpdir = tempfile.mkdtemp(prefix="fg_test_")
    d._fg_signals_csv_path = str(Path(tmpdir) / "fg_signals.csv")
    d._fg_trades_csv_path = str(Path(tmpdir) / "fg.csv")

    # 09:15: gap up 0.20%.
    bar = {"start": datetime(2026, 12, 29, 9, 15),
           "open": 25050.0, "high": 25060.0, "low": 25040.0, "close": 25050.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")

    # 09:30: mother bar low = 25040, morning high = 25060.
    bar = {"start": datetime(2026, 12, 29, 9, 30),
           "open": 25050.0, "high": 25060.0, "low": 25040.0, "close": 25055.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")

    # 09:45: close below day open -> failure.
    bar = {"start": datetime(2026, 12, 29, 9, 45),
           "open": 25040.0, "high": 25050.0, "low": 25020.0, "close": 25030.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")

    # 10:00: close below mc_low -> signal, stop = 25060.
    bar = {"start": datetime(2026, 12, 29, 10, 0),
           "open": 25035.0, "high": 25040.0, "low": 25025.0, "close": 25038.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    assert d._fg_state["NIFTY"] == "signaled"

    # 10:15: entry at open 25035.
    bar = {"start": datetime(2026, 12, 29, 10, 15),
           "open": 25035.0, "high": 25040.0, "low": 25030.0, "close": 25038.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    assert d._fg_state["NIFTY"] == "in_trade"

    # Bars 10:30 through 15:15: no stop hit (high stays below 25060).
    for hh in ["10:30", "10:45", "11:00", "11:15", "11:30",
               "11:45", "12:00", "12:15", "12:30", "12:45",
               "13:00", "13:15", "13:30", "13:45", "14:00",
               "14:15", "14:30", "14:45", "15:00"]:
        h, m = hh.split(":")
        bar = {"start": datetime(2026, 12, 29, int(h), int(m)),
               "open": 25030.0, "high": 25040.0, "low": 25025.0, "close": 25030.0}
        mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")

    # 15:15 bar: last regular session bar; EOD exit at its close (25025).
    # A 15:30-start bar never forms live (15:15 is the final bar start).
    bar = {"start": datetime(2026, 12, 29, 15, 15),
           "open": 25025.0, "high": 25035.0, "low": 25020.0, "close": 25025.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: done after EOD at 15:15 bar", d._fg_state["NIFTY"] == "done",
          str(d._fg_state["NIFTY"]))
    # SHORT: entry 25035, exit 25025 -> +10 pts. Risk = 25060 - 25035 = 25.
    # R = 10/25 = 0.4.
    trd = pd.read_csv(d._fg_trades_csv_path)
    check("fg: EOD trade written with EOD reason and 0.4R",
          len(trd) == 1 and trd.iloc[0]["exit_reason"] == "EOD"
          and abs(float(trd.iloc[0]["r_multiple"]) - 0.4) < 1e-9,
          trd.to_string(index=False))



def test_failed_gap_shadow_entry_bar_stop_uses_signal_stop():
    """Stop is evaluated on the entry bar, and logging uses the signal-time stop."""
    import importlib.util, sys
    from datetime import time as dtime

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod_entry_stop", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod_entry_stop"] = mod
    spec.loader.exec_module(mod)

    d = _fg_make_dummy(mod)
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=dtime(13, 0))
    logged = {}
    d._fg_log_trade = lambda idx, t, entry, stop: logged.update(
        entry=entry, stop=stop)
    d._fg_log_trade_exit = lambda idx, t, price, reason: logged.update(
        exit_price=price, exit_reason=reason)

    for bar in [
        _fg_bar(9, 15, 25050.0, 25060.0, 25040.0, 25050.0),  # gap up -> armed
        _fg_bar(9, 30, 25050.0, 25070.0, 25040.0, 25060.0),  # mc low 25040
        _fg_bar(9, 45, 25040.0, 25050.0, 25030.0, 25035.0),  # failure
        _fg_bar(10, 0, 25040.0, 25050.0, 25030.0, 25038.0),  # signal, stop 25070
        # Entry bar opens 25040 and trades to 25080, above the 25070 stop.
        _fg_bar(10, 30, 25040.0, 25080.0, 25030.0, 25050.0),
    ]:
        mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")

    check("fg: stop hit on entry bar -> done",
          d._fg_state["NIFTY"] == "done", str(d._fg_state["NIFTY"]))
    check("fg: logged stop is signal-time stop, not entry-bar high",
          logged.get("stop") == 25070.0, str(logged))
    check("fg: entry-bar stop exit logged at stop",
          logged.get("exit_reason") == "STOP"
          and logged.get("exit_price") == 25070.0, str(logged))


def test_failed_gap_shadow_failure_on_0915_bar():
    """A gap-up 09:15 bar closing below day open establishes failure immediately."""
    import importlib.util, sys
    from datetime import time as dtime

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod_0915_fail", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod_0915_fail"] = mod
    spec.loader.exec_module(mod)

    d = _fg_make_dummy(mod)
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=dtime(13, 0))
    d._fg_log_signal = lambda *a: None

    # Gap +0.2% (open 25050 vs prev close 25000), closes below day open 25050.
    mod.LivePaperTrader._on_failed_gap_shadow_candle(
        d, _fg_bar(9, 15, 25050.0, 25060.0, 25030.0, 25045.0), "NIFTY")
    check("fg: 09:15 close below open -> failed immediately",
          d._fg_state["NIFTY"] == "failed", str(d._fg_state["NIFTY"]))
    check("fg: 09:15 failure_time recorded",
          d._fg_failure_time["NIFTY"] == datetime(2026, 12, 29, 9, 15),
          str(d._fg_failure_time["NIFTY"]))

    # 09:30 mother-bar low captured while already failed.
    mod.LivePaperTrader._on_failed_gap_shadow_candle(
        d, _fg_bar(9, 30, 25050.0, 25070.0, 25040.0, 25060.0), "NIFTY")
    check("fg: mother-bar low captured after 09:15 failure",
          d._fg_mc_low["NIFTY"] == 25040.0, str(d._fg_mc_low["NIFTY"]))

    # First close below mc_low signals (no need for another close below open).
    mod.LivePaperTrader._on_failed_gap_shadow_candle(
        d, _fg_bar(9, 45, 25045.0, 25050.0, 25030.0, 25038.0), "NIFTY")
    check("fg: signal after 09:15 failure on first mc_low break",
          d._fg_state["NIFTY"] == "signaled", str(d._fg_state["NIFTY"]))


def test_failed_gap_backtest_morning_high_export():
    """Backtest trade rows must export the signal-time morning high (the stop)."""
    import importlib.util, sys
    from datetime import time as dtime

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "backtest_failed_gap.py")
    spec = importlib.util.spec_from_file_location("fg_bt_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_bt_mod"] = mod
    spec.loader.exec_module(mod)

    bars = [
        (datetime(2026, 12, 28, 15, 15), 100.0, 101.0, 99.5, 100.0),  # prev close
        (datetime(2026, 12, 29, 9, 15), 101.0, 102.0, 100.5, 100.8),
        (datetime(2026, 12, 29, 9, 30), 100.8, 103.0, 100.2, 101.5),
        (datetime(2026, 12, 29, 9, 45), 101.0, 101.5, 99.5, 100.0),
        (datetime(2026, 12, 29, 10, 0), 100.0, 100.5, 98.0, 98.5),
        # Last bar makes a new full-day high (110) above the signal-time stop 103.
        (datetime(2026, 12, 29, 15, 15), 98.5, 110.0, 98.0, 105.0),
    ]
    df = pd.DataFrame(bars, columns=["bar_start", "open", "high", "low", "close"])
    res = mod.backtest_failed_gap(df, "NIFTY", gap_min_pct=0.10,
                                  last_signal_time=dtime(13, 0))
    check("fg backtest: synthetic day produces one trade", len(res) == 1, str(res))
    if res:
        row = res[0]
        check("fg backtest: morning_high export equals signal-time stop",
              row["morning_high"] == row["stop_spot"] == 103.0,
              f"morning_high={row['morning_high']} stop_spot={row['stop_spot']}")


def test_failed_gap_shadow_one_signal_per_day():
    """Only one signal per index per day; no re-entry after stop."""
    import importlib.util, os, tempfile, threading
    from datetime import datetime, time as dtime
    from pathlib import Path

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod5", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod5"] = mod
    spec.loader.exec_module(mod)

    class _Dummy:
        pass
    d = _Dummy()
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=dtime(13, 0))
    d.indices = ["NIFTY"]
    d._fg_state = {"NIFTY": None}
    d._fg_day_open = {"NIFTY": None}
    d._fg_gap_pct = {"NIFTY": None}
    d._fg_morning_high = {"NIFTY": None}
    d._fg_mc_low = {"NIFTY": None}
    d._fg_failure_time = {"NIFTY": None}
    d._fg_signal_time = {"NIFTY": None}
    d._fg_signal_close = {"NIFTY": None}
    d._fg_stop = {"NIFTY": None}
    d._fg_entry_price = {"NIFTY": None}
    d._fg_entry_time = {"NIFTY": None}
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._csv_lock = threading.Lock()
    d._append_csv_row = lambda path, row: (
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8"))
    # Minimal fg shadow logging methods on the dummy (real ones live on
    # LivePaperTrader; the state machine calls them via self).
    d._fg_soft_fields = lambda index: {}
    d._fg_log_signal = lambda *a: d._append_csv_row(
        d._fg_signals_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "signal_time": a[1], "gap_pct": a[2], "day_open": a[3],
         "mc_low": a[4], "morning_high": a[5], "failure_time": None,
         "entry_spot": None, "stop_spot": a[5], "risk_pts": None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    d._fg_log_trade = lambda *a: d._append_csv_row(
        d._fg_trades_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "entry_time": a[1], "entry_spot": a[2], "stop_spot": a[3],
         "risk_pts": (a[3] - a[2]) if a[2] is not None and a[3] is not None else None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    def _fg_log_trade_exit_dummy(index, exit_time, exit_price, exit_reason):
        path = d._fg_trades_csv_path
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return
        df = pd.read_csv(path)
        mask = (df["index"] == index) & df["exit_reason"].isna()
        if not mask.any():
            return
        idx = df.index[mask][-1]
        entry = float(df.loc[idx, "entry_spot"])
        stop = float(df.loc[idx, "stop_spot"])
        move_pts = entry - float(exit_price)
        risk_pts = stop - entry
        r_multiple = (move_pts / risk_pts) if risk_pts > 0 else None
        df.at[idx, "exit_time"] = exit_time
        df.at[idx, "exit_spot"] = float(exit_price)
        df.at[idx, "exit_reason"] = exit_reason
        df.at[idx, "move_pts"] = move_pts
        df.at[idx, "r_multiple"] = r_multiple
        df.to_csv(path, index=False, encoding="utf-8")
    d._fg_log_trade_exit = _fg_log_trade_exit_dummy
    _bind_fg_option_helpers(d, mod)
    tmpdir = tempfile.mkdtemp(prefix="fg_test_")
    d._fg_signals_csv_path = str(Path(tmpdir) / "fg_signals.csv")
    d._fg_trades_csv_path = str(Path(tmpdir) / "fg.csv")

    # Run through a full stop-hit trade (as in test_failed_gap_shadow_full_short_trade).
    bars = [
        (9, 15, 25050.0, 25060.0, 25040.0, 25050.0),   # gap up -> armed
        (9, 30, 25050.0, 25070.0, 25040.0, 25060.0),   # mc low = 25040
        (9, 45, 25040.0, 25050.0, 25030.0, 25035.0),   # close below day open -> failed
        (10, 15, 25040.0, 25050.0, 25030.0, 25038.0),  # close below mc_low -> signaled
        (10, 30, 25040.0, 25060.0, 25030.0, 25050.0),  # entry at 25040
        (10, 45, 25050.0, 25075.0, 25040.0, 25060.0),  # stop hit -> done
    ]
    for hh, mm, op, hi, lo, cl in bars:
        bar = {"start": datetime(2026, 12, 29, hh, mm),
               "open": op, "high": hi, "low": lo, "close": cl}
        mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")

    # After done, more bars should not create new signals.
    bar = {"start": datetime(2026, 12, 29, 11, 0),
           "open": 25060.0, "high": 25080.0, "low": 25050.0, "close": 25055.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: stays done after trade complete", d._fg_state["NIFTY"] == "done",
          str(d._fg_state["NIFTY"]))
    # CSV writing exercised by test_failed_gap_shadow_daily_report


def test_failed_gap_shadow_cutoff():
    """Signal at/after cutoff (14:00) should not create a signal."""
    import importlib.util, os, tempfile, threading
    from datetime import datetime, time as dtime
    from pathlib import Path

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod6", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod6"] = mod
    spec.loader.exec_module(mod)

    class _Dummy:
        pass
    d = _Dummy()
    d.cfg = mod.StrategyConfig(failed_gap_shadow=True,
                               fg_gap_min_pct=0.10,
                               fg_last_signal_time=dtime(13, 0))
    d.indices = ["NIFTY"]
    d._fg_state = {"NIFTY": None}
    d._fg_day_open = {"NIFTY": None}
    d._fg_gap_pct = {"NIFTY": None}
    d._fg_morning_high = {"NIFTY": None}
    d._fg_mc_low = {"NIFTY": None}
    d._fg_failure_time = {"NIFTY": None}
    d._fg_signal_time = {"NIFTY": None}
    d._fg_signal_close = {"NIFTY": None}
    d._fg_stop = {"NIFTY": None}
    d._fg_entry_price = {"NIFTY": None}
    d._fg_entry_time = {"NIFTY": None}
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d.whiplash_latest = {"NIFTY": {}}
    d.arbitrage_latest = {"NIFTY": {}}
    d.option_positioning = {"NIFTY": {}}
    d.constituent_impact_snapshots = {"NIFTY": {}}
    d._csv_lock = threading.Lock()
    d._append_csv_row = lambda path, row: (
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8"))
    # Minimal fg shadow logging methods on the dummy (real ones live on
    # LivePaperTrader; the state machine calls them via self).
    d._fg_soft_fields = lambda index: {}
    d._fg_log_signal = lambda *a: d._append_csv_row(
        d._fg_signals_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "signal_time": a[1], "gap_pct": a[2], "day_open": a[3],
         "mc_low": a[4], "morning_high": a[5], "failure_time": None,
         "entry_spot": None, "stop_spot": a[5], "risk_pts": None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    d._fg_log_trade = lambda *a: d._append_csv_row(
        d._fg_trades_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "entry_time": a[1], "entry_spot": a[2], "stop_spot": a[3],
         "risk_pts": (a[3] - a[2]) if a[2] is not None and a[3] is not None else None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    def _fg_log_trade_exit_dummy(index, exit_time, exit_price, exit_reason):
        path = d._fg_trades_csv_path
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return
        df = pd.read_csv(path)
        mask = (df["index"] == index) & df["exit_reason"].isna()
        if not mask.any():
            return
        idx = df.index[mask][-1]
        entry = float(df.loc[idx, "entry_spot"])
        stop = float(df.loc[idx, "stop_spot"])
        move_pts = entry - float(exit_price)
        risk_pts = stop - entry
        r_multiple = (move_pts / risk_pts) if risk_pts > 0 else None
        df.at[idx, "exit_time"] = exit_time
        df.at[idx, "exit_spot"] = float(exit_price)
        df.at[idx, "exit_reason"] = exit_reason
        df.at[idx, "move_pts"] = move_pts
        df.at[idx, "r_multiple"] = r_multiple
        df.to_csv(path, index=False, encoding="utf-8")
    d._fg_log_trade_exit = _fg_log_trade_exit_dummy
    _bind_fg_option_helpers(d, mod)
    tmpdir = tempfile.mkdtemp(prefix="fg_test_")
    d._fg_signals_csv_path = str(Path(tmpdir) / "fg_signals.csv")
    d._fg_trades_csv_path = str(Path(tmpdir) / "fg.csv")

    # Setup: gap up, failure, close below mc_low at 14:00 (at cutoff).
    bars = [
        (9, 15, 25050.0, 25060.0, 25040.0, 25050.0),
        (9, 30, 25050.0, 25070.0, 25040.0, 25060.0),
        (9, 45, 25040.0, 25050.0, 25030.0, 25035.0),   # failure
    ]
    for hh, mm, op, hi, lo, cl in bars:
        bar = {"start": datetime(2026, 12, 29, hh, mm),
               "open": op, "high": hi, "low": lo, "close": cl}
        mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    assert d._fg_state["NIFTY"] == "failed"

    # 14:00: close below mc_low but at cutoff -> no signal, state goes to done.
    bar = {"start": datetime(2026, 12, 29, 14, 0),
           "open": 25040.0, "high": 25045.0, "low": 25030.0, "close": 25038.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: cutoff blocks signal -> done",
          d._fg_state["NIFTY"] == "done", str(d._fg_state["NIFTY"]))
    # No signal should have been logged (cutoff blocks before logging)
    sig_exists = os.path.exists(d._fg_signals_csv_path) and \
        os.path.getsize(d._fg_signals_csv_path) > 0
    check("fg: no signal logged after cutoff", not sig_exists,
          f"file_exists={sig_exists}")


def test_failed_gap_shadow_disabled_by_default():
    """failed_gap_shadow=False should be a no-op."""
    import importlib.util, os, tempfile, threading
    from datetime import datetime, time as dtime
    from pathlib import Path

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("fg_test_mod7", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_test_mod7"] = mod
    spec.loader.exec_module(mod)

    class _Dummy:
        pass
    d = _Dummy()
    d.cfg = mod.StrategyConfig()  # failed_gap_shadow defaults to False
    d.indices = ["NIFTY"]
    d._fg_state = {"NIFTY": None}
    d._fg_morning_high = {"NIFTY": None}
    d._fg_day_open = {"NIFTY": None}
    d._fg_gap_pct = {"NIFTY": None}
    d._prev_close = {"NIFTY": 25000.0}
    d._today_open = {"NIFTY": None}
    d._day_open_gap = {"NIFTY": None}
    d._csv_lock = threading.Lock()
    d._append_csv_row = lambda path, row: (
        pd.DataFrame([row]).to_csv(
            path, mode="a",
            header=(not os.path.exists(path)
                    or os.path.getsize(path) == 0),
            index=False, encoding="utf-8"))
    # Minimal fg shadow logging methods on the dummy (real ones live on
    # LivePaperTrader; the state machine calls them via self).
    d._fg_soft_fields = lambda index: {}
    d._fg_log_signal = lambda *a: d._append_csv_row(
        d._fg_signals_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "signal_time": a[1], "gap_pct": a[2], "day_open": a[3],
         "mc_low": a[4], "morning_high": a[5], "failure_time": None,
         "entry_spot": None, "stop_spot": a[5], "risk_pts": None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    d._fg_log_trade = lambda *a: d._append_csv_row(
        d._fg_trades_csv_path,
        {"date": a[1].date().isoformat() if hasattr(a[1], "date") else str(a[1]),
         "index": a[0], "strategy": "failed_gap_short",
         "entry_time": a[1], "entry_spot": a[2], "stop_spot": a[3],
         "risk_pts": (a[3] - a[2]) if a[2] is not None and a[3] is not None else None,
         "exit_time": None, "exit_spot": None, "exit_reason": None,
         "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None})
    def _fg_log_trade_exit_dummy(index, exit_time, exit_price, exit_reason):
        path = d._fg_trades_csv_path
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return
        df = pd.read_csv(path)
        mask = (df["index"] == index) & df["exit_reason"].isna()
        if not mask.any():
            return
        idx = df.index[mask][-1]
        entry = float(df.loc[idx, "entry_spot"])
        stop = float(df.loc[idx, "stop_spot"])
        move_pts = entry - float(exit_price)
        risk_pts = stop - entry
        r_multiple = (move_pts / risk_pts) if risk_pts > 0 else None
        df.at[idx, "exit_time"] = exit_time
        df.at[idx, "exit_spot"] = float(exit_price)
        df.at[idx, "exit_reason"] = exit_reason
        df.at[idx, "move_pts"] = move_pts
        df.at[idx, "r_multiple"] = r_multiple
        df.to_csv(path, index=False, encoding="utf-8")
    d._fg_log_trade_exit = _fg_log_trade_exit_dummy
    _bind_fg_option_helpers(d, mod)
    tmpdir = tempfile.mkdtemp(prefix="fg_test_")
    d._fg_signals_csv_path = str(Path(tmpdir) / "fg_signals.csv")
    d._fg_trades_csv_path = str(Path(tmpdir) / "fg.csv")

    bar = {"start": datetime(2026, 12, 29, 9, 15),
           "open": 25100.0, "high": 25110.0, "low": 25090.0, "close": 25100.0}
    mod.LivePaperTrader._on_failed_gap_shadow_candle(d, bar, "NIFTY")
    check("fg: disabled = no state change",
          d._fg_state["NIFTY"] is None, str(d._fg_state["NIFTY"]))


def test_failed_gap_shadow_daily_report():
    """fg_shadow_daily aggregation in daily_report."""
    import importlib.util, os, tempfile
    from datetime import date
    from pathlib import Path
    import pandas as pd

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "daily_report.py")
    spec = importlib.util.spec_from_file_location("fg_dr_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_dr_mod"] = mod
    spec.loader.exec_module(mod)

    target = date(2026, 12, 29)
    tmpdir = tempfile.mkdtemp(prefix="fg_dr_")
    sig_path = Path(tmpdir) / "fg_signals.csv"
    trd_path = Path(tmpdir) / "fg.csv"

    # Missing files -> zeros.
    res = mod.fg_shadow_daily(sig_path, trd_path, target)
    check("fg report: missing files -> 0 signals",
          res["signals"] == 0 and res["entries"] == 0, str(res))

    # Write a signal and trade.
    sig_df = pd.DataFrame([{
        "date": "2026-12-29", "index": "NIFTY", "strategy": "failed_gap_short",
        "signal_time": "2026-12-29 10:15:00", "gap_pct": 0.20,
        "day_open": 25050.0, "mc_low": 25040.0, "morning_high": 25070.0,
        "entry_spot": None, "stop_spot": 25070.0, "risk_pts": 30.0,
        "exit_time": None, "exit_spot": None, "exit_reason": None,
        "move_pts": None, "r_multiple": None, "mfe_pts": None, "mae_pts": None,
    }])
    sig_df.to_csv(sig_path, index=False)

    trd_df = pd.DataFrame([{
        "date": "2026-12-29", "index": "NIFTY", "strategy": "failed_gap_short",
        "entry_time": "2026-12-29 10:30:00", "entry_spot": 25040.0,
        "stop_spot": 25070.0, "risk_pts": 30.0,
        "exit_time": "2026-12-29 10:45:00", "exit_spot": 25070.0,
        "exit_reason": "STOP", "move_pts": -30.0, "r_multiple": -1.0,
        "mfe_pts": 0.0, "mae_pts": 30.0,
    }])
    trd_df.to_csv(trd_path, index=False)

    res = mod.fg_shadow_daily(sig_path, trd_path, target)
    check("fg report: 1 signal, 1 entry, 1 stop",
          res["signals"] == 1 and res["entries"] == 1 and res["stops"] == 1,
          str(res))
    check("fg report: net_r = -1.0",
          res["net_r"] is not None and abs(res["net_r"] + 1.0) < 0.01,
          str(res["net_r"]))
    check("fg report: 1 loss, 0 wins",
          res["losses"] == 1 and res["wins"] == 0, str(res))


def _fgd_load_main(test_name):
    import importlib.util, sys
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location(test_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[test_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fgd_feed(d, mod, rows):
    for hh, mm, op, hi, lo, cl in rows:
        mod.LivePaperTrader._on_failed_gap_down_shadow_candle(
            d, _fg_bar(hh, mm, op, hi, lo, cl), "NIFTY")


def _fgd_setup_bars():
    # prev close 25000 -> gap down -0.20% (day open 24950)
    return [
        (9, 15, 24950.0, 24970.0, 24930.0, 24950.0),  # armed
        (9, 30, 24950.0, 24965.0, 24940.0, 24948.0),  # mc_high 24965
        (9, 45, 24948.0, 24962.0, 24944.0, 24955.0),  # failure > day open
        (10, 0, 24955.0, 24980.0, 24950.0, 24970.0),  # signal > mc_high
    ]


def test_failed_gap_down_shadow_full_long_trade():
    """Gap-down fade LONG: arm, fail, signal, enter, stop out at -1R."""
    mod = _fgd_load_main("fgd_test_full_long")
    d = _fgd_make_dummy(mod)
    _fgd_feed(d, mod, _fgd_setup_bars())
    check("fgd: signaled on close above mc_high",
          d._fgd_state["NIFTY"] == "signaled", str(d._fgd_state["NIFTY"]))
    check("fgd: stop = morning low", d._fgd_stop["NIFTY"] == 24930.0,
          str(d._fgd_stop["NIFTY"]))
    check("fgd: mc_high captured", d._fgd_mc_high["NIFTY"] == 24965.0,
          str(d._fgd_mc_high["NIFTY"]))

    # 10:15 enters at next bar open; 10:30 low hits the 24930 stop.
    _fgd_feed(d, mod, [
        (10, 15, 24975.0, 24990.0, 24960.0, 24985.0),
        (10, 30, 24980.0, 24985.0, 24925.0, 24940.0),
    ])
    check("fgd: done after stop hit", d._fgd_state["NIFTY"] == "done",
          str(d._fgd_state["NIFTY"]))
    check("fgd: entry = next bar open",
          d._fgd_entry_price["NIFTY"] == 24975.0,
          str(d._fgd_entry_price["NIFTY"]))

    sig = pd.read_csv(d._fgd_signals_csv_path)
    sig_row = sig.iloc[0]
    check("fgd: signal strategy is failed_gap_long",
          sig_row["strategy"] == "failed_gap_long", str(sig_row["strategy"]))
    check("fgd: signal logs gap-down and mc_high/morning_low",
          float(sig_row["gap_pct"]) < -0.15
          and float(sig_row["mc_high"]) == 24965.0
          and float(sig_row["morning_low"]) == 24930.0,
          sig_row.to_dict())

    trd = pd.read_csv(d._fgd_trades_csv_path)
    row = trd.iloc[0]
    check("fgd: stop trade logged with -1R",
          len(trd) == 1 and row["strategy"] == "failed_gap_long"
          and row["exit_reason"] == "STOP"
          and abs(float(row["risk_pts"]) - 45.0) < 1e-9
          and abs(float(row["move_pts"]) + 45.0) < 1e-9
          and abs(float(row["r_multiple"]) + 1.0) < 1e-9,
          row.to_dict())


def test_failed_gap_down_shadow_eod_exit():
    """Gap-down fade LONG holds to the 15:15 close when stop is not hit."""
    mod = _fgd_load_main("fgd_test_eod")
    d = _fgd_make_dummy(mod)
    _fgd_feed(d, mod, _fgd_setup_bars())
    _fgd_feed(d, mod, [
        (10, 15, 24975.0, 24990.0, 24960.0, 24985.0),
        (15, 15, 25000.0, 25020.0, 24990.0, 25010.0),
    ])
    check("fgd: done after EOD", d._fgd_state["NIFTY"] == "done",
          str(d._fgd_state["NIFTY"]))
    trd = pd.read_csv(d._fgd_trades_csv_path)
    row = trd.iloc[0]
    # entry 24975, stop 24930 (risk 45), exit 25010 -> move +35, R 0.777...
    check("fgd: EOD long trade logged with positive R",
          len(trd) == 1 and row["exit_reason"] == "EOD"
          and abs(float(row["move_pts"]) - 35.0) < 1e-9
          and abs(float(row["r_multiple"]) - 35.0 / 45.0) < 1e-9,
          row.to_dict())


def test_failed_gap_down_shadow_entry_bar_stop_uses_signal_stop():
    """Stop can trigger on the entry bar; logging keeps signal-time morning low."""
    mod = _fgd_load_main("fgd_test_entry_bar_stop")
    d = _fgd_make_dummy(mod)
    _fgd_feed(d, mod, _fgd_setup_bars())
    _fgd_feed(d, mod, [
        (10, 15, 24975.0, 24990.0, 24920.0, 24970.0),
    ])
    check("fgd: entry-bar stop -> done",
          d._fgd_state["NIFTY"] == "done", str(d._fgd_state["NIFTY"]))
    check("fgd: signal stop retained despite entry-bar low",
          d._fgd_stop["NIFTY"] == 24930.0, str(d._fgd_stop["NIFTY"]))
    trd = pd.read_csv(d._fgd_trades_csv_path)
    row = trd.iloc[0]
    check("fgd: entry-bar stop exits at signal stop, not entry-bar low",
          row["exit_reason"] == "STOP"
          and abs(float(row["stop_spot"]) - 24930.0) < 1e-9
          and abs(float(row["exit_spot"]) - 24930.0) < 1e-9,
          row.to_dict())


def test_failed_gap_down_shadow_wrong_direction_or_threshold():
    """Gap-up and sub-threshold gap-down days must not arm the LONG arm."""
    mod = _fgd_load_main("fgd_test_threshold_direction")
    d = _fgd_make_dummy(mod)
    # Gap up +0.20% -> short arm's setup, not long.
    _fgd_feed(d, mod, [(9, 15, 25050.0, 25060.0, 25040.0, 25050.0)])
    check("fgd: gap-up does not arm long",
          d._fgd_state["NIFTY"] is None, str(d._fgd_state["NIFTY"]))

    d2 = _fgd_make_dummy(mod)
    # Gap down only -0.05% -> below 0.10% threshold.
    _fgd_feed(d2, mod, [(9, 15, 24987.5, 24995.0, 24980.0, 24985.0)])
    check("fgd: gap below threshold does not arm long",
          d2._fgd_state["NIFTY"] is None, str(d2._fgd_state["NIFTY"]))


def test_failed_gap_down_shadow_0915_failure_and_cutoff():
    """A 09:15 gap-down close above open fails immediately; 13:00 blocks signals."""
    import tempfile
    from datetime import time as dtime
    mod = _fgd_load_main("fgd_test_0915_cutoff")
    tmpdir = tempfile.mkdtemp(prefix="fgd_cutoff_")
    d = _fgd_make_dummy(mod, tmpdir=tmpdir)
    d.cfg = mod.StrategyConfig(
        failed_gap_down_shadow=True, fg_gap_min_pct=0.10,
        fg_last_signal_time=dtime(13, 0))
    # 09:15 gap down -0.20% but closes above day open 24950 -> failed.
    _fgd_feed(d, mod, [(9, 15, 24950.0, 24970.0, 24930.0, 24960.0)])
    check("fgd: 09:15 close above open -> failed immediately",
          d._fgd_state["NIFTY"] == "failed", str(d._fgd_state["NIFTY"]))
    check("fgd: 09:15 failure_time recorded",
          d._fgd_failure_time["NIFTY"] == datetime(2026, 12, 29, 9, 15),
          str(d._fgd_failure_time["NIFTY"]))
    # 09:30 mother bar high captured while already failed.
    _fgd_feed(d, mod, [(9, 30, 24950.0, 24980.0, 24940.0, 24960.0)])
    check("fgd: mother-bar high captured after 09:15 failure",
          d._fgd_mc_high["NIFTY"] == 24980.0,
          str(d._fgd_mc_high["NIFTY"]))
    # 13:00 close above mc_high is blocked by cutoff.
    _fgd_feed(d, mod, [(13, 0, 24970.0, 24995.0, 24965.0, 24990.0)])
    check("fgd: cutoff blocks signal -> done",
          d._fgd_state["NIFTY"] == "done", str(d._fgd_state["NIFTY"]))
    sig_exists = (os.path.exists(d._fgd_signals_csv_path)
                  and os.path.getsize(d._fgd_signals_csv_path) > 0)
    check("fgd: no long signal logged after cutoff", not sig_exists,
          f"file_exists={sig_exists}")


def test_failed_gap_down_shadow_disabled_by_default():
    """failed_gap_down_shadow is independent and off by default."""
    mod = _fgd_load_main("fgd_test_disabled")
    d = _fgd_make_dummy(mod, failed_gap_down_shadow=False,
                        failed_gap_shadow=True)
    _fgd_feed(d, mod, [(9, 15, 24950.0, 24970.0, 24930.0, 24950.0)])
    check("fgd: disabled = no state change",
          d._fgd_state["NIFTY"] is None, str(d._fgd_state["NIFTY"]))


def test_failed_gap_down_backtest_long():
    """Offline LONG backtest mirrors gap-down fade rule and stop = morning low."""
    import importlib.util
    from datetime import time as dtime
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "backtest_failed_gap.py")
    spec = importlib.util.spec_from_file_location("fgd_bt_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fgd_bt_mod"] = mod
    spec.loader.exec_module(mod)

    bars = [
        (datetime(2026, 12, 28, 15, 15), 100.0, 100.1, 99.9, 100.0),
        (datetime(2026, 12, 29, 9, 15), 99.8, 100.0, 99.5, 99.7),
        (datetime(2026, 12, 29, 9, 30), 99.7, 99.9, 99.4, 99.6),
        (datetime(2026, 12, 29, 9, 45), 99.6, 99.85, 99.55, 99.82),
        (datetime(2026, 12, 29, 10, 0), 99.82, 100.0, 99.75, 99.95),
        (datetime(2026, 12, 29, 10, 15), 99.98, 100.2, 99.9, 100.1),
        (datetime(2026, 12, 29, 15, 15), 100.1, 100.4, 100.0, 100.3),
    ]
    df = pd.DataFrame(bars, columns=["bar_start", "open", "high", "low", "close"])
    res = mod.backtest_failed_gap(df, "NIFTY", gap_min_pct=0.10,
                                  last_signal_time=dtime(13, 0),
                                  direction="long")
    check("fgd backtest: synthetic gap-down produces one long trade",
          len(res) == 1, str(res))
    if res:
        row = res[0]
        check("fgd backtest: direction and stop = morning low",
              row["direction"] == "long"
              and row["morning_low"] == row["stop_spot"] == 99.4
              and row["exit_reason"] == "EOD"
              and abs(row["r_multiple"] - 0.32 / 0.58) < 0.001,
              str(row))
    short = mod.backtest_failed_gap(df, "NIFTY", gap_min_pct=0.10,
                                    last_signal_time=dtime(13, 0),
                                    direction="short")
    check("fgd backtest: gap-down day ignored by short backtest",
          short == [], str(short))


def test_failed_gap_down_shadow_daily_report():
    """fg_shadow_daily aggregates the separate failed-gap-down long ledger."""
    import importlib.util
    from datetime import date
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "daily_report.py")
    spec = importlib.util.spec_from_file_location("fgd_dr_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fgd_dr_mod"] = mod
    spec.loader.exec_module(mod)

    target = date(2026, 12, 29)
    tmpdir = tempfile.mkdtemp(prefix="fgd_dr_")
    sig_path = Path(tmpdir) / "fgd_signals.csv"
    trd_path = Path(tmpdir) / "fgd.csv"
    pd.DataFrame([{
        "date": "2026-12-29", "index": "NIFTY",
        "strategy": "failed_gap_long",
        "signal_time": "2026-12-29 10:00:00", "gap_pct": -0.20,
        "day_open": 24950.0, "mc_high": 24965.0, "morning_low": 24930.0,
        "entry_spot": None, "stop_spot": 24930.0, "risk_pts": 40.0,
        "exit_time": None, "exit_spot": None, "exit_reason": None,
        "move_pts": None, "r_multiple": None, "mfe_pts": None,
        "mae_pts": None,
    }]).to_csv(sig_path, index=False)
    pd.DataFrame([{
        "date": "2026-12-29", "index": "NIFTY",
        "strategy": "failed_gap_long",
        "entry_time": "2026-12-29 10:15:00", "entry_spot": 24975.0,
        "stop_spot": 24930.0, "risk_pts": 45.0,
        "exit_time": "2026-12-29 15:15:00", "exit_spot": 25010.0,
        "exit_reason": "EOD", "move_pts": 35.0,
        "r_multiple": 35.0 / 45.0, "mfe_pts": 45.0, "mae_pts": 15.0,
    }]).to_csv(trd_path, index=False)

    res = mod.fg_shadow_daily(sig_path, trd_path, target)
    check("fgd report: 1 signal, 1 entry, 1 EOD, +R",
          res["signals"] == 1 and res["entries"] == 1
          and res["eod_exits"] == 1 and res["stops"] == 0
          and res["wins"] == 1 and res["losses"] == 0
          and abs(res["net_r"] - 35.0 / 45.0) < 1e-9
          and abs(res["net_pts"] - 35.0) < 1e-9,
          str(res))


def test_failed_gap_shadow_option_short_premium_costs_slippage():
    """SHORT arm simulates ATM PE premium, fees, slippage and EOD net P&L."""
    mod = _fgd_load_main("fg_opt_short_test")
    d = _fg_option_dummy(mod, arm="fg")
    pe = "NIFTY26DEC25000PE"

    # 09:15 gap up -> armed; 09:30 mother bar; 09:45 failure; 10:00 signal.
    _fg_option_step(d, mod, "fg", 9, 15, 25050, 25060, 25040, 25050, 100.0)
    _fg_option_step(d, mod, "fg", 9, 30, 25050, 25070, 25040, 25060)
    _fg_option_step(d, mod, "fg", 9, 45, 25040, 25050, 25030, 25035)
    pre_calls, handler_calls = _fg_option_step(
        d, mod, "fg", 10, 0, 25040, 25050, 25030, 25038, 100.0)
    # At prefetch time the state is "failed" and the failure condition is met
    # (close below mc_low), so a provisional plan IS prefetched with the
    # signal-bar quote. The handler then sets state="signaled" and re-prices
    # at the entry bar.
    check("fg option: signal bar prefetches provisional plan (state=failed)",
          pre_calls == 1 and handler_calls == 0,
          f"prefetch={pre_calls} handler={handler_calls}")
    opt = d._fg_option["NIFTY"]
    check("fg option: short resolves ATM PE and sizes lots",
          d.resolve_calls[-1][1] == "PE"
          and opt is not None and opt["option_status"] == "ok"
          and opt["option_type"] == "PE"
          and opt["option_symbol"] == pe
          and opt["lots"] == 11
          and abs(opt["entry_premium"] - 100.5) < 1e-9
          and abs(opt["option_stop_premium"] - 80.4) < 1e-9,
          str(opt))

    # Entry bar (10:15): prefetch fetches the entry-bar quote (130.0) and the
    # handler re-prices the plan at the entry bar (never uses the stale
    # signal-bar quote of 100.0). Lots shrink from 11 to 9 because the higher
    # premium increases per-lot risk.
    pre_calls, handler_calls = _fg_option_step(
        d, mod, "fg", 10, 15, 25040, 25060, 25030, 25035, 130.0)
    check("fg option: entry bar prefetches entry quote",
          pre_calls == 1 and handler_calls == 0,
          f"prefetch={pre_calls} handler={handler_calls}")
    opt = d._fg_option["NIFTY"]
    check("fg option: entry bar re-priced to entry-bar quote",
          opt is not None and opt["option_status"] == "ok"
          and abs(opt["entry_quote"] - 130.0) < 1e-9
          and abs(opt["entry_premium"] - 130.5) < 1e-9
          and opt["lots"] == 9
          and abs(opt["option_stop_premium"] - 104.4) < 1e-9,
          str(opt))
    pre_calls, handler_calls = _fg_option_step(
        d, mod, "fg", 10, 30, 25040, 25050, 25030, 25040, 120.0)
    check("fg option: in-trade premium check bounded to prefetch",
          pre_calls == 1 and handler_calls == 0,
          f"prefetch={pre_calls} handler={handler_calls}")
    pre_calls, handler_calls = _fg_option_step(
        d, mod, "fg", 15, 15, 25040, 25050, 25020, 25030, 125.0)
    check("fg option: EOD exit uses prefetched quote",
          pre_calls == 1 and handler_calls == 0,
          f"prefetch={pre_calls} handler={handler_calls}")

    trd = pd.read_csv(d._fg_trades_csv_path)
    row = trd.iloc[0]
    exp_gross = (124.5 - 130.5) * 9 * 25
    exp_fees = sum(mod.zerodha_friction_components(
        9, 25, 130.5, 124.5).values())
    exp_slip = 0.5 * 2 * 9 * 25
    check("fg option: EOD option gross/fees/slip/net computed",
          row["option_status"] == "ok"
          and row["exit_reason"] == "EOD"
          and row["option_exit_status"] == "ok"
          and row["option_exit_reason"] == "EOD"
          and abs(float(row["entry_quote"]) - 130.0) < 1e-9
          and abs(float(row["entry_slip"]) - 0.5) < 1e-9
          and abs(float(row["exit_quote"]) - 125.0) < 1e-9
          and abs(float(row["exit_premium"]) - 124.5) < 1e-9
          and abs(float(row["gross_pnl"]) - exp_gross) < 1e-6
          and abs(float(row["fees"]) - exp_fees) < 1e-6
          and abs(float(row["slippage_cost"]) - exp_slip) < 1e-6
          and abs(float(row["net_pnl"]) - (exp_gross - exp_fees)) < 1e-6
          and abs(float(row["option_net_r"])
                  - (exp_gross - exp_fees) / opt["planned_risk"]) < 1e-9,
          row.to_dict())


def test_failed_gap_down_option_premium_stop_and_ledger():
    """LONG arm buys ATM CE and exits PREMIUM_STOP on option LTP drop."""
    mod = _fgd_load_main("fgd_opt_stop_test")
    d = _fg_option_dummy(mod, arm="fgd")
    ce = "NIFTY26DEC25000CE"

    _fg_option_step(d, mod, "fgd", 9, 15, 24950, 24970, 24930, 24950, 100.0)
    _fg_option_step(d, mod, "fgd", 9, 30, 24950, 24965, 24940, 24948)
    _fg_option_step(d, mod, "fgd", 9, 45, 24948, 24962, 24944, 24955)
    _fg_option_step(d, mod, "fgd", 10, 0, 24955, 24980, 24950, 24970, 100.0)
    opt = d._fgd_option["NIFTY"]
    check("fgd option: long resolves ATM CE",
          d.resolve_calls[-1][1] == "CE"
          and opt is not None and opt["option_type"] == "CE"
          and opt["option_symbol"] == ce
          and abs(opt["option_stop_premium"] - 80.4) < 1e-9,
          str(opt))
    _fg_option_step(d, mod, "fgd", 10, 15, 24975, 24990, 24940, 24972, 120.0)
    check("fgd option: entry bar no stop -> in_trade",
          d._fgd_state["NIFTY"] == "in_trade", str(d._fgd_state["NIFTY"]))
    pre_calls, handler_calls = _fg_option_step(
        d, mod, "fgd", 10, 30, 24972, 24990, 24945, 24980, 80.0)
    check("fgd option: premium stop uses prefetched LTP only",
          pre_calls == 1 and handler_calls == 0,
          f"prefetch={pre_calls} handler={handler_calls}")
    check("fgd option: premium stop sets done",
          d._fgd_state["NIFTY"] == "done", str(d._fgd_state["NIFTY"]))

    trd = pd.read_csv(d._fgd_trades_csv_path)
    row = trd.iloc[0]
    # Entry bar re-priced to quote=120.0 -> entry_premium=120.5, lots=9,
    # stop=96.4. Exit quote 80.0 <= 96.4 -> PREMIUM_STOP.
    exp_gross = (79.5 - 120.5) * 9 * 25
    exp_fees = sum(mod.zerodha_friction_components(
        9, 25, 120.5, 79.5).values())
    check("fgd option: PREMIUM_STOP row has option P&L and costs",
          row["strategy"] == "failed_gap_long"
          and row["exit_reason"] == "PREMIUM_STOP"
          and row["option_exit_reason"] == "PREMIUM_STOP"
          and abs(float(row["exit_quote"]) - 80.0) < 1e-9
          and abs(float(row["exit_premium"]) - 79.5) < 1e-9
          and abs(float(row["gross_pnl"]) - exp_gross) < 1e-6
          and abs(float(row["fees"]) - exp_fees) < 1e-6
          and abs(float(row["net_pnl"]) - (exp_gross - exp_fees)) < 1e-6,
          row.to_dict())

    # One trade per day: later bars must not open another position.
    _fg_option_step(d, mod, "fgd", 10, 45, 24980, 24990, 24945, 24985, 50.0)
    trd2 = pd.read_csv(d._fgd_trades_csv_path)
    check("fgd option: no second option trade after premium stop",
          len(trd2) == 1, f"rows={len(trd2)}")


def _fg_short_option_bars(d, mod):
    _fg_option_step(d, mod, "fg", 9, 15, 25050, 25060, 25040, 25050, 100.0)
    _fg_option_step(d, mod, "fg", 9, 30, 25050, 25070, 25040, 25060)
    _fg_option_step(d, mod, "fg", 9, 45, 25040, 25050, 25030, 25035)
    _fg_option_step(d, mod, "fg", 10, 0, 25040, 25050, 25030, 25038, 100.0)
    _fg_option_step(d, mod, "fg", 10, 15, 25040, 25060, 25030, 25035, 130.0)
    _fg_option_step(d, mod, "fg", 15, 15, 25040, 25050, 25020, 25030, 125.0)


def test_failed_gap_shadow_option_fail_open_missing_quote_and_size_cap():
    """Missing LTP, no contract and too-small risk cap keep spot ledger working."""
    mod = _fgd_load_main("fg_opt_failopen_test")

    # Missing option LTP at signal and entry: trade still logs spot proxy only.
    d = _fg_option_dummy(mod, arm="fg", fetch_none=True)
    _fg_short_option_bars(d, mod)
    trd = pd.read_csv(d._fg_trades_csv_path)
    row = trd.iloc[0]
    check("fg option fail-open: no_ltp status logged",
          row["option_status"] == "no_ltp"
          and row["option_symbol"] == "NIFTY26DEC25000PE"
          and pd.isna(row["entry_premium"]) and pd.isna(row["net_pnl"]),
          row.to_dict())
    check("fg option fail-open: spot trade still closes EOD",
          row["exit_reason"] == "EOD"
          and abs(float(row["exit_spot"]) - 25030.0) < 1e-9
          and row["option_exit_status"] == "no_option_entry",
          row.to_dict())

    # Risk cap below one lot's premium stop risk -> size_cap, no option P&L.
    d2 = _fg_option_dummy(mod, arm="fg", max_risk_per_trade=100.0)
    _fg_short_option_bars(d2, mod)
    row2 = pd.read_csv(d2._fg_trades_csv_path).iloc[0]
    check("fg option fail-open: size_cap logged with 0 lots",
          row2["option_status"] == "size_cap"
          and int(row2["lots"]) == 0
          and pd.isna(row2["net_pnl"])
          and row2["option_exit_status"] == "no_option_entry"
          and row2["exit_reason"] == "EOD",
          row2.to_dict())

    # No ATM contract in the chain -> no_contract, spot trade unaffected.
    d3 = _fg_option_dummy(mod, arm="fg", resolve_none=True)
    _fg_option_step(d3, mod, "fg", 9, 15, 25050, 25060, 25040, 25050)
    _fg_option_step(d3, mod, "fg", 9, 30, 25050, 25070, 25040, 25060)
    _fg_option_step(d3, mod, "fg", 9, 45, 25040, 25050, 25030, 25035)
    _fg_option_step(d3, mod, "fg", 10, 0, 25040, 25050, 25030, 25038)
    _fg_option_step(d3, mod, "fg", 10, 15, 25040, 25060, 25030, 25035)
    row3 = pd.read_csv(d3._fg_trades_csv_path).iloc[0]
    check("fg option fail-open: no_contract logged and spot entry kept",
          row3["option_status"] == "no_contract"
          and abs(float(row3["entry_spot"]) - 25040.0) < 1e-9
          and pd.isna(row3["entry_premium"]),
          row3.to_dict())


def test_failed_gap_shadow_option_premium_stop_on_entry_bar():
    """Entry-bar premium stop uses re-priced entry premium (bug 1 fix).

    With re-pricing, the entry-bar stop is based on the entry-bar premium, not
    the stale signal-bar premium. So an entry-bar quote that would have
    triggered a signal-based premium stop no longer does; the trade stays in
    trade and the premium stop can trigger on a later bar.
    """
    mod = _fgd_load_main("fg_opt_entry_stop_test")
    d = _fg_option_dummy(mod, arm="fg")
    _fg_option_step(d, mod, "fg", 9, 15, 25050, 25060, 25040, 25050, 100.0)
    _fg_option_step(d, mod, "fg", 9, 30, 25050, 25070, 25040, 25060)
    _fg_option_step(d, mod, "fg", 9, 45, 25040, 25050, 25030, 25035)
    _fg_option_step(d, mod, "fg", 10, 0, 25040, 25050, 25030, 25038, 100.0)
    signal_opt = d._fg_option["NIFTY"]
    signal_stop = float(signal_opt["option_stop_premium"])
    # Entry bar: spot high 25060 < spot stop 25070 (spot stop NOT hit).
    # Option quote 75.0 would have triggered the signal stop (80.4) but the
    # re-priced stop is lower (75.5 * 0.8 = 60.4), so no premature exit.
    pre_calls, handler_calls = _fg_option_step(
        d, mod, "fg", 10, 15, 25040, 25060, 25030, 25035, 75.0)
    check("fg option: entry-bar premium stop bounded to prefetch",
          pre_calls == 1 and handler_calls == 0,
          f"prefetch={pre_calls} handler={handler_calls}")
    entry_opt = d._fg_option["NIFTY"]
    check("fg option: entry bar re-prices stop below signal stop",
          entry_opt is not None and entry_opt["option_status"] == "ok"
          and float(entry_opt["option_stop_premium"]) < signal_stop,
          f"signal_stop={signal_stop} entry_stop={entry_opt.get('option_stop_premium')}")
    check("fg option: no premature entry-bar premium stop",
          d._fg_state["NIFTY"] == "in_trade",
          str(d._fg_state["NIFTY"]))

    # Next bar: option quote drops below re-priced stop -> PREMIUM_STOP.
    reprice_stop = float(entry_opt["option_stop_premium"])
    pre_calls, handler_calls = _fg_option_step(
        d, mod, "fg", 10, 30, 25040, 25050, 25030, 25035, reprice_stop - 10.0)
    trd = pd.read_csv(d._fg_trades_csv_path)
    check("fg option: later-bar premium stop exits PREMIUM_STOP",
          d._fg_state["NIFTY"] == "done"
          and trd["exit_reason"].iloc[0] == "PREMIUM_STOP"
          and trd["option_exit_reason"].iloc[0] == "PREMIUM_STOP",
          f"state={d._fg_state['NIFTY']} row={trd.iloc[0].to_dict()}")


def test_failed_gap_shadow_daily_report_option_stats():
    """fg_shadow_daily aggregates option net/gross/fees/slip/premium stops."""
    import importlib.util
    from datetime import date
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "daily_report.py")
    spec = importlib.util.spec_from_file_location("fg_opt_dr_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_opt_dr_mod"] = mod
    spec.loader.exec_module(mod)

    target = date(2026, 12, 29)
    tmpdir = tempfile.mkdtemp(prefix="fg_opt_dr_")
    sig_path = Path(tmpdir) / "fg_signals.csv"
    trd_path = Path(tmpdir) / "fg.csv"
    pd.DataFrame([{
        "date": "2026-12-29", "index": "NIFTY",
        "strategy": "failed_gap_short",
        "signal_time": "2026-12-29 10:00:00",
    }, {
        "date": "2026-12-29", "index": "BANKNIFTY",
        "strategy": "failed_gap_short",
        "signal_time": "2026-12-29 10:15:00",
    }]).to_csv(sig_path, index=False)
    pd.DataFrame([{
        "date": "2026-12-29", "index": "NIFTY",
        "strategy": "failed_gap_short",
        "entry_time": "2026-12-29 10:15:00", "entry_spot": 25040.0,
        "stop_spot": 25070.0, "risk_pts": 30.0,
        "exit_time": "2026-12-29 15:15:00", "exit_spot": 25030.0,
        "exit_reason": "EOD", "move_pts": 10.0, "r_multiple": 10.0 / 30.0,
        "mfe_pts": 1.0, "mae_pts": 1.0,
        "option_status": "ok", "entry_premium": 100.5, "option_sl_pct": 0.2,
        "option_stop_premium": 80.4, "lots": 10, "lot_size": 25,
        "option_exit_status": "ok", "option_exit_reason": "EOD",
        "gross_pnl": 1200.0, "fees": 200.0, "slippage_cost": 50.0,
        "net_pnl": 1000.0, "option_net_r": 0.5,
    }, {
        "date": "2026-12-29", "index": "BANKNIFTY",
        "strategy": "failed_gap_short",
        "entry_time": "2026-12-29 10:30:00", "entry_spot": 50000.0,
        "stop_spot": 50050.0, "risk_pts": 50.0,
        "exit_time": "2026-12-29 11:00:00", "exit_spot": 49980.0,
        "exit_reason": "PREMIUM_STOP", "move_pts": 20.0,
        "r_multiple": 20.0 / 50.0, "mfe_pts": 1.0, "mae_pts": 1.0,
        "option_status": "ok", "entry_premium": 200.5, "option_sl_pct": 0.2,
        "option_stop_premium": 160.4, "lots": 2, "lot_size": 15,
        "option_exit_status": "ok", "option_exit_reason": "PREMIUM_STOP",
        "gross_pnl": -400.0, "fees": 100.0, "slippage_cost": 25.0,
        "net_pnl": -500.0, "option_net_r": -0.25,
    }, {
        "date": "2026-12-29", "index": "NIFTY",
        "strategy": "failed_gap_short",
        "entry_time": "2026-12-29 12:00:00", "entry_spot": 25100.0,
        "stop_spot": 25120.0, "risk_pts": 20.0,
        "exit_time": "2026-12-29 15:15:00", "exit_spot": 25100.0,
        "exit_reason": "EOD", "move_pts": 0.0, "r_multiple": 0.0,
        "mfe_pts": 0.0, "mae_pts": 0.0,
        "option_status": "no_ltp", "entry_premium": None,
        "net_pnl": None, "gross_pnl": None, "fees": None,
        "slippage_cost": None, "option_net_r": None,
    }]).to_csv(trd_path, index=False)

    res = mod.fg_shadow_daily(sig_path, trd_path, target)
    check("fg option report: counts and P&L totals",
          res["signals"] == 2 and res["entries"] == 3
          and res["option_entries"] == 2
          and res["option_wins"] == 1 and res["option_losses"] == 1
          and abs(res["option_net_pnl"] - 500.0) < 1e-9
          and abs(res["option_gross_pnl"] - 800.0) < 1e-9
          and abs(res["option_fees"] - 300.0) < 1e-9
          and abs(res["option_slippage_cost"] - 75.0) < 1e-9
          and abs(res["option_net_r"] - 0.25) < 1e-9
          and res["premium_stops"] == 1,
          str(res))
    nifty = res["by_index"]["NIFTY"]
    bank = res["by_index"]["BANKNIFTY"]
    check("fg option report: per-index option stats",
          nifty["option_entries"] == 1
          and abs(nifty["option_net_pnl"] - 1000.0) < 1e-9
          and bank["option_entries"] == 1
          and abs(bank["option_net_pnl"] + 500.0) < 1e-9
          and bank["premium_stops"] == 1
          and nifty["premium_stops"] == 0,
          f"NIFTY={nifty} BANK={bank}")


def test_failed_gap_shadow_option_entry_repriced_at_next_bar():
    """Bug 1 regression: entry premium uses next-bar quote, not signal-bar quote.

    The signal bar creates a provisional plan with the signal-bar quote. At the
    entry bar (next bar open), the plan must be re-priced with the entry bar's
    fresh quote. A stale signal-bar quote must never be used as entry premium
    or stop basis.
    """
    mod = _fgd_load_main("fg_opt_reprice_test")
    d = _fg_option_dummy(mod, arm="fg")

    # Signal bar (10:00): quote 100.0 -> provisional plan entry_quote=100.0.
    _fg_option_step(d, mod, "fg", 9, 15, 25050, 25060, 25040, 25050, 100.0)
    _fg_option_step(d, mod, "fg", 9, 30, 25050, 25070, 25040, 25060)
    _fg_option_step(d, mod, "fg", 9, 45, 25040, 25050, 25030, 25035)
    _fg_option_step(d, mod, "fg", 10, 0, 25040, 25050, 25030, 25038, 100.0)
    signal_opt = d._fg_option["NIFTY"]
    check("bug1: signal plan uses signal-bar quote",
          signal_opt is not None
          and abs(signal_opt["entry_quote"] - 100.0) < 1e-9
          and abs(signal_opt["entry_premium"] - 100.5) < 1e-9,
          str(signal_opt))

    # Entry bar (10:15): quote 150.0 -> re-priced to entry_quote=150.0, never
    # the stale 100.0 signal-bar quote.
    _fg_option_step(d, mod, "fg", 10, 15, 25040, 25060, 25030, 25035, 150.0)
    entry_opt = d._fg_option["NIFTY"]
    check("bug1: entry bar re-priced to entry-bar quote (not stale signal quote)",
          entry_opt is not None and entry_opt["option_status"] == "ok"
          and abs(entry_opt["entry_quote"] - 150.0) < 1e-9
          and abs(entry_opt["entry_premium"] - 150.5) < 1e-9
          and abs(entry_opt["option_stop_premium"] - 120.4) < 1e-9,
          str(entry_opt))

    trd = pd.read_csv(d._fg_trades_csv_path)
    row = trd.iloc[0]
    check("bug1: ledger records entry-bar quote, not signal-bar quote",
          abs(float(row["entry_quote"]) - 150.0) < 1e-9
          and abs(float(row["entry_premium"]) - 150.5) < 1e-9
          and row["option_status"] == "ok",
          row.to_dict())


def test_failed_gap_shadow_option_premium_stop_not_masked_by_eod():
    """Bug 2 regression: PREMIUM_STOP takes precedence over EOD at 15:15.

    On the final 15:15 bar, if the option premium breaches the stop but the
    spot stop is not hit, the exit reason must be PREMIUM_STOP (not EOD). Spot
    STOP still outranks PREMIUM_STOP when both hit the same bar.
    """
    mod = _fgd_load_main("fg_opt_premium_not_eod_test")
    d = _fg_option_dummy(mod, arm="fg")

    # 09:15 gap up, 09:30 mother bar, 09:45 failure, 10:00 signal.
    _fg_option_step(d, mod, "fg", 9, 15, 25050, 25060, 25040, 25050, 100.0)
    _fg_option_step(d, mod, "fg", 9, 30, 25050, 25070, 25040, 25060)
    _fg_option_step(d, mod, "fg", 9, 45, 25040, 25050, 25030, 25035)
    _fg_option_step(d, mod, "fg", 10, 0, 25040, 25050, 25030, 25038, 100.0)
    # Entry bar: high 25060 < spot stop 25070 (spot stop NOT hit). Option quote
    # 100.0 > stop premium 80.4 (no premium stop yet).
    _fg_option_step(d, mod, "fg", 10, 15, 25040, 25060, 25030, 25035, 100.0)
    check("bug2: in_trade after entry (spot stop not hit)",
          d._fg_state["NIFTY"] == "in_trade",
          str(d._fg_state["NIFTY"]))

    # 15:15 bar: spot high 25065 < stop 25070 (spot stop NOT hit), but option
    # LTP 60.0 <= stop premium (re-priced entry stop). With the bug, EOD masks
    # the premium stop; with the fix, PREMIUM_STOP wins.
    entry_opt = d._fg_option["NIFTY"]
    prem_stop = float(entry_opt["option_stop_premium"])
    _fg_option_step(d, mod, "fg", 15, 15, 25040, 25065, 25030, 25030,
                    prem_stop - 10.0)
    trd = pd.read_csv(d._fg_trades_csv_path)
    row = trd.iloc[0]
    check("bug2: 15:15 premium breach exits PREMIUM_STOP, not EOD",
          d._fg_state["NIFTY"] == "done"
          and row["exit_reason"] == "PREMIUM_STOP"
          and row["option_exit_reason"] == "PREMIUM_STOP",
          f"state={d._fg_state['NIFTY']} row={row.to_dict()}")


def test_failed_gap_shadow_quote_pool_fail_open_and_no_leak():
    """Bug 3 regression: _fg_option_ltp uses a reusable single-worker pool,
    never spawns raw threads, and fails open (None) when a quote is in flight.
    """
    import threading
    mod = _fgd_load_main("fg_opt_pool_test")
    d = _fg_option_dummy(mod, arm="fg")
    symbol = "NIFTY26DEC25000PE"
    d.quotes[symbol] = 100.0

    # First call: fetch succeeds via the pool.
    q1 = mod.LivePaperTrader._fg_option_ltp(d, symbol, "NIFTY")
    check("bug3: first quote returned via pool", q1 == 100.0, str(q1))
    from concurrent.futures import ThreadPoolExecutor
    check("bug3: pool is a single-worker ThreadPoolExecutor",
          isinstance(getattr(d, "_fg_quote_pool", None), ThreadPoolExecutor)
          and getattr(d, "_fg_quote_pool", None)._max_workers == 1,
          str(getattr(d, "_fg_quote_pool", None)))

    # Slow fetch: exceeds fg_quote_wait_seconds (1s) -> must fail open (None)
    # rather than block, and must not spawn a raw fg-quote- daemon thread.
    raw_threads_before = [t for t in threading.enumerate()
                          if t.name.startswith("fg-quote-")]
    orig_fetch = d._fetch_ltp

    def _slow_fetch(symbol, exchange="NFO", attempts=None):
        import time as _time
        _time.sleep(2.0)
        return d.quotes.get(symbol)

    d._fetch_ltp = _slow_fetch
    q2 = mod.LivePaperTrader._fg_option_ltp(d, symbol, "NIFTY")
    check("bug3: slow fetch fails open (None) instead of blocking",
          q2 is None, str(q2))
    d._fetch_ltp = orig_fetch
    raw_threads_after = [t for t in threading.enumerate()
                         if t.name.startswith("fg-quote-")]
    check("bug3: no raw fg-quote- daemon threads leaked",
          len(raw_threads_after) == len(raw_threads_before),
          f"before={len(raw_threads_before)} after={len(raw_threads_after)}")


def test_failed_gap_daily_report_per_index_without_r_multiple():
    """Bug 4 regression: per-index option/exit stats must not vanish when
    r_multiple is missing or all-NaN. Only net_r/net_pts/wins/losses are
    gated on r_multiple; exit reasons and option stats are computed for every
    trade row."""
    import importlib.util
    from datetime import date
    from pathlib import Path
    import pandas as pd

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "daily_report.py")
    spec = importlib.util.spec_from_file_location("fg_opt_dr_normod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_opt_dr_normod"] = mod
    spec.loader.exec_module(mod)

    target = date(2026, 12, 30)
    tmpdir = tempfile.mkdtemp(prefix="fg_opt_norm_")
    sig_path = Path(tmpdir) / "fg_signals.csv"
    trd_path = Path(tmpdir) / "fg.csv"
    # Note: NO r_multiple column (simulating an old ledger or open-row export).
    pd.DataFrame([{
        "date": "2026-12-30", "index": "NIFTY",
        "strategy": "failed_gap_short",
        "signal_time": "2026-12-30 10:00:00",
    }]).to_csv(sig_path, index=False)
    pd.DataFrame([{
        "date": "2026-12-30", "index": "NIFTY",
        "strategy": "failed_gap_short",
        "entry_time": "2026-12-30 10:15:00", "entry_spot": 25040.0,
        "stop_spot": 25070.0, "risk_pts": 30.0,
        "exit_time": "2026-12-30 15:15:00", "exit_spot": 25030.0,
        "exit_reason": "EOD",
        "move_pts": 10.0,
        "option_status": "ok", "entry_premium": 100.5,
        "option_sl_pct": 0.2, "option_stop_premium": 80.4,
        "lots": 10, "lot_size": 25,
        "option_exit_status": "ok", "option_exit_reason": "EOD",
        "gross_pnl": 1200.0, "fees": 200.0, "slippage_cost": 50.0,
        "net_pnl": 1000.0,
    }]).to_csv(trd_path, index=False)

    res = mod.fg_shadow_daily(sig_path, trd_path, target)
    nifty = res["by_index"]["NIFTY"]
    check("bug4: per-index option_entries populated without r_multiple",
          nifty["option_entries"] == 1, f"NIFTY={nifty}")
    check("bug4: per-index option_net_pnl populated without r_multiple",
          abs(nifty["option_net_pnl"] - 1000.0) < 1e-9, f"NIFTY={nifty}")
    check("bug4: per-index eod_exits populated without r_multiple",
          nifty["eod_exits"] == 1, f"NIFTY={nifty}")
    check("bug4: per-index net_r stays None when r_multiple absent",
          nifty["net_r"] is None, f"NIFTY={nifty}")


def test_failed_gap_shadow_restart_reconciliation():
    """Bug 5 regression: open shadow rows from a previous session are adopted
    (same day) or closed at the last history close (stale row), never left as
    orphans. The main expD ledger/capital is untouched."""
    mod = _fgd_load_main("fg_opt_recon_test")
    d = _fg_option_dummy(mod, arm="fg")

    # Write a trades CSV with one open SHORT row from yesterday (no exit).
    pd.DataFrame([{
        "date": "2026-12-29", "index": "NIFTY",
        "strategy": "failed_gap_short",
        "entry_time": "2026-12-29 10:15:00",
        "entry_spot": 25040.0, "stop_spot": 25070.0, "risk_pts": 30.0,
        "exit_time": None, "exit_spot": None, "exit_reason": None,
        "move_pts": None, "r_multiple": None,
        "option_status": "ok", "entry_premium": 100.5,
        "option_stop_premium": 80.4, "lots": 10, "lot_size": 25,
    }]).to_csv(d._fg_trades_csv_path, index=False)

    # Set "today" to a different day so the row is stale (not adopted).
    from datetime import datetime, date
    d.current_day = date(2026, 12, 30)

    # Provide history so _fg_history_eod_close can find yesterday's close.
    # Bars are dicts (matching what _fg_history_eod_close reads via .get()).
    import types
    d.candles = {"NIFTY": types.SimpleNamespace(
        candles=[{"start": datetime(2026, 12, 29, 15, 15), "close": 25025.0}],
        current=None)}

    closed = mod.LivePaperTrader._reconcile_failed_gap_ledgers(d)
    check("bug5: stale open row reconciled (closed)", closed >= 1,
          f"closed={closed}")

    # Verify the CSV row now has an exit reason and exit price.
    df = pd.read_csv(d._fg_trades_csv_path)
    row = df.iloc[0]
    check("bug5: reconciled row has exit_reason=EOD and exit_spot",
          row["exit_reason"] == "EOD"
          and abs(float(row["exit_spot"]) - 25025.0) < 1e-9,
          row.to_dict())


def test_signal_quality_uses_gex_proxy():
    """Both live bots must derive gex_regime from option_positioning.gex_proxy_cr."""
    import importlib.util, sys

    class _Dummy:
        whiplash_latest = {}
        arbitrage_latest = {}
        constituent_impact_snapshots = {}
        soft_latest = {}
        option_positioning = {"NIFTY": {"pcr_oi": 1.0, "gex_proxy_cr": -500.0}}

    for name, rel in (
        ("gex_quality_base", "live_kite_api_paper_trading.py"),
        ("gex_quality_expE", "live_kite_api_paper_trading_expE.py"),
    ):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        label, score, reasons = mod.LivePaperTrader._signal_quality(
            _Dummy(), "NIFTY", "LONG", {"adx": 22.0})
        check(f"signal quality uses gex proxy ({rel})",
              label == "NEGATIVE" and score == -1.0
              and any("gex_negative" in r for r in reasons),
              f"label={label} score={score} reasons={reasons}")


def test_daily_report_soft_short_inversion_and_signed_impact():
    """SHORT reads invert and impact uses signed P&L, not outcome labels."""
    import daily_report as dr
    import shutil
    from datetime import date

    old_base = dr.BASE
    tmpdir = Path(tempfile.mkdtemp(prefix="dr_soft_"))
    try:
        dr.BASE = tmpdir
        sig = pd.DataFrame([
            {"signal_id": "s_short_loss", "signal_time": "2026-12-29 10:00:00",
             "side": "SHORT", "gex_regime": "positive", "pcr_oi": 0.6},
            {"signal_id": "s_short_win", "signal_time": "2026-12-29 11:00:00",
             "side": "SHORT", "gex_regime": "negative", "pcr_oi": 1.2},
            {"signal_id": "s_long_trail_win", "signal_time": "2026-12-29 12:00:00",
             "side": "LONG", "gex_regime": "negative", "pcr_oi": 1.2},
            {"signal_id": "s_unknown", "signal_time": "2026-12-29 13:00:00",
             "side": "LONG", "gex_regime": "negative", "pcr_oi": 1.2},
        ])
        trd = pd.DataFrame([
            {"signal_id": "s_short_loss", "entry_time": "2026-12-29 10:00:00",
             "outcome": "LOSS", "net_r": -1.0, "net_pnl": -1000.0},
            {"signal_id": "s_short_win", "entry_time": "2026-12-29 11:00:00",
             "outcome": "TRAIL", "net_r": 1.5, "net_pnl": 1500.0},
            {"signal_id": "s_long_trail_win", "entry_time": "2026-12-29 12:00:00",
             "outcome": "TRAIL", "net_r": 1.5, "net_pnl": 1500.0},
            {"signal_id": "s_unknown", "entry_time": "2026-12-29 13:00:00",
             "outcome": "MYSTERY", "net_r": None, "net_pnl": None},
        ])
        sig.to_csv(tmpdir / "live_paper_trade_log_expC_signals.csv", index=False)
        trd.to_csv(tmpdir / "live_paper_trade_log_expC.csv", index=False)

        scoring = dr.score_soft_signals_daily(date(2026, 12, 29))
        gex = scoring["soft:gex_regime"]
        check("soft scoring: SHORT loss + inverted read = correct",
              gex["calls"] == 3 and gex["correct"] == 2
              and gex["incorrect"] == 1,
              str(gex))
        check("soft scoring: TRAIL winner is UP, not saved loser",
              gex["impact_value"] == -500.0
              and "saved Rs.1,000 on 1 loser" in gex["impact"]
              and "missed Rs.1,500 on 1 winner" in gex["impact"],
              gex.get("impact"))
        check("soft scoring: calls equal classified reads",
              gex["calls"] == gex["correct"] + gex["incorrect"],
              str(gex))
        check("direction helper: numeric P&L overrides outcome label",
              dr._classify_trade_direction("TRAIL", net_r=1.5) == "UP"
              and dr._classify_trade_direction("SCALED_SL", net_r=0.4) == "UP"
              and dr._classify_trade_direction("HALT_EXIT", net_r=-0.2) == "DOWN"
              and dr._classify_trade_direction("HALT_EXIT") is None,
              "direction mapping mismatch")
    finally:
        dr.BASE = old_base
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_daily_report_hard_scoring_includes_aborted():
    """ABORTED premium_atr rows count as hard-filter blocks with real impact."""
    import daily_report as dr
    import shutil
    from datetime import date

    old_base = dr.BASE
    tmpdir = Path(tempfile.mkdtemp(prefix="dr_hard_"))
    try:
        dr.BASE = tmpdir
        sig = pd.DataFrame([{
            "signal_id": "NIFTY:20261218:1215",
            "signal_time": "2026-12-18 12:00:00",
            "index": "NIFTY", "side": "LONG",
            "decision": "ABORTED", "skip_reason": "premium_atr",
        }])
        other_sig = pd.DataFrame([{
            "signal_id": "NIFTY:20261218:1215",
            "signal_time": "2026-12-18 12:00:00",
            "index": "NIFTY", "side": "LONG",
            "decision": "TRADED", "skip_reason": "",
        }])
        trd = pd.DataFrame([{
            "signal_id": "NIFTY:20261218:1215",
            "entry_time": "2026-12-18 12:00:00",
            "net_pnl": -1000.0,
        }])
        sig.to_csv(tmpdir / "live_paper_trade_log_expC_signals.csv", index=False)
        other_sig.to_csv(tmpdir / "live_paper_trade_log_expD_signals.csv", index=False)
        trd.to_csv(tmpdir / "live_paper_trade_log_expD.csv", index=False)

        scoring = dr.score_hard_signals_daily(date(2026, 12, 18))
        premium = scoring.get("hard:premium_atr")
        check("hard scoring: ABORTED premium_atr counted",
              premium is not None and premium["blocked"] == 1,
              str(premium))
        check("hard scoring: ABORTED cross-experiment loss saved",
              premium is not None and premium["real_saved"] == 1000.0
              and premium["n_real_losers"] == 1,
              str(premium))
    finally:
        dr.BASE = old_base
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_failed_gap_backtest_default_cutoff_and_eod():
    """Backtest default cutoff must be 13:00 and EOD exit at the 15:15 close."""
    import inspect
    from datetime import time as dtime

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "backtest_failed_gap.py")
    spec = importlib.util.spec_from_file_location("fg_bt_fix_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fg_bt_fix_mod"] = mod
    spec.loader.exec_module(mod)

    check("fg backtest default cutoff matches live 13:00",
          inspect.signature(mod.backtest_failed_gap)
          .parameters["last_signal_time"].default == dtime(13, 0),
          str(inspect.signature(mod.backtest_failed_gap)))

    bars = [
        (datetime(2026, 12, 28, 15, 15), 100.0, 101.0, 99.5, 100.0),
        (datetime(2026, 12, 29, 9, 15), 101.0, 102.0, 100.5, 100.8),
        (datetime(2026, 12, 29, 9, 30), 100.8, 103.0, 100.2, 101.5),
        (datetime(2026, 12, 29, 9, 45), 101.0, 101.5, 99.5, 100.0),
        (datetime(2026, 12, 29, 10, 0), 100.0, 100.5, 98.0, 98.5),
        (datetime(2026, 12, 29, 15, 15), 98.5, 99.0, 98.0, 98.5),
        # Would hit the 103 stop if the backtest wrongly included the 15:30 bar.
        (datetime(2026, 12, 29, 15, 30), 98.5, 105.0, 98.0, 105.0),
    ]
    df = pd.DataFrame(bars, columns=["bar_start", "open", "high", "low", "close"])
    res = mod.backtest_failed_gap(df, "NIFTY", gap_min_pct=0.10)
    check("fg backtest exits EOD at 15:15, not 15:30",
          len(res) == 1 and res[0]["exit_reason"] == "EOD"
          and res[0]["exit_time"] == "15:15"
          and res[0]["exit_spot"] == 98.5,
          str(res))

    # A first breakdown at 13:30 is inside the old 14:00 default but outside
    # the live 13:00 cutoff; the default must reject it.
    late_bars = [
        (datetime(2026, 12, 28, 15, 15), 100.0, 101.0, 99.5, 100.0),
        (datetime(2026, 12, 29, 9, 15), 101.0, 102.0, 100.5, 100.8),
        (datetime(2026, 12, 29, 9, 30), 100.8, 103.0, 100.2, 101.5),
        (datetime(2026, 12, 29, 13, 30), 101.0, 101.5, 99.5, 100.0),
        (datetime(2026, 12, 29, 13, 45), 100.0, 100.5, 98.0, 98.5),
        (datetime(2026, 12, 29, 15, 15), 98.5, 99.0, 98.0, 98.5),
    ]
    late_df = pd.DataFrame(late_bars,
                           columns=["bar_start", "open", "high", "low", "close"])
    check("fg backtest default rejects 13:30 signal",
          mod.backtest_failed_gap(late_df, "NIFTY", gap_min_pct=0.10) == [],
          str(mod.backtest_failed_gap(late_df, "NIFTY", gap_min_pct=0.10)))


def test_daily_report_pooled_signal_quality_dedup():
    """Pooled signal-quality stats must count each signal_id once across arms."""
    import daily_report as dr
    import shutil
    from datetime import date

    old_base = dr.BASE
    tmpdir = Path(tempfile.mkdtemp(prefix="dr_pooled_"))
    try:
        dr.BASE = tmpdir
        def sig_frame(rows):
            return pd.DataFrame(rows)
        sig_c = sig_frame([
            {"signal_id": "s1", "signal_time": "2026-12-30 10:00:00",
             "signal_quality": "NEGATIVE", "vol_timing_signal": "NEUTRAL"},
            {"signal_id": "s2", "signal_time": "2026-12-30 11:00:00",
             "signal_quality": "NEUTRAL", "vol_timing_signal": "NEUTRAL"},
        ])
        sig_d = sig_frame([
            {"signal_id": "s1", "signal_time": "2026-12-30 10:00:00",
             "signal_quality": "NEGATIVE", "vol_timing_signal": "POSITIVE"},
            {"signal_id": "s2", "signal_time": "2026-12-30 11:00:00",
             "signal_quality": "POSITIVE", "vol_timing_signal": "POSITIVE"},
        ])
        sig_e = sig_frame([
            {"signal_id": "s1", "signal_time": "2026-12-30 10:00:00",
             "signal_quality": "NEGATIVE", "vol_timing_signal": "POSITIVE"},
            {"signal_id": "s2", "signal_time": "2026-12-30 11:00:00",
             "signal_quality": "POSITIVE", "vol_timing_signal": "POSITIVE"},
        ])
        trd_c = pd.DataFrame([{
            "signal_id": "s1", "entry_time": "2026-12-30 10:00:00",
            "net_r": -1.0, "net_pnl": -1000.0}])
        trd_d = pd.DataFrame([{
            "signal_id": "s1", "entry_time": "2026-12-30 10:00:00",
            "net_r": 1.0, "net_pnl": 1000.0}])
        trd_e = pd.DataFrame([{
            "signal_id": "s1", "entry_time": "2026-12-30 10:00:00",
            "net_r": 3.0, "net_pnl": 3000.0}])
        for tag, sig, trd in (("expC", sig_c, trd_c),
                              ("expD", sig_d, trd_d),
                              ("expE", sig_e, trd_e)):
            sig.to_csv(tmpdir / f"live_paper_trade_log_{tag}_signals.csv",
                       index=False)
            trd.to_csv(tmpdir / f"live_paper_trade_log_{tag}.csv", index=False)

        res = dr.signal_quality_outcome_eval(date(2026, 12, 30))
        pooled = res["pooled_signal_quality"]
        total_signals = sum(v["signals"] for v in pooled.values())
        check("pooled quality: unique signal_ids counted once (2 not 6)",
              total_signals == 2, str(pooled))
        check("pooled quality: richest-arm label wins (expE POSITIVE)",
              pooled["POSITIVE"]["signals"] == 1
              and pooled["NEGATIVE"]["signals"] == 1
              and pooled["NEUTRAL"]["signals"] == 0,
              str(pooled))
        neg = pooled["NEGATIVE"]
        check("pooled quality: outcome averaged across arms trading s1",
              neg["traded"] == 1
              and abs(neg["avg_r"] - 1.0) < 1e-9
              and abs(neg["total_pnl"] - 1000.0) < 1e-9,
              str(neg))
    finally:
        dr.BASE = old_base
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_daily_report_hard_scoring_signal_id_and_dedupe():
    """Hard matching uses signal_id, keeps per-arm outcomes, and counts each
    blocked signal once per filter across parallel arms."""
    import daily_report as dr
    import shutil
    from datetime import date

    old_base = dr.BASE
    tmpdir = Path(tempfile.mkdtemp(prefix="dr_hard_fix_"))
    try:
        dr.BASE = tmpdir
        bnf = "BANKNIFTY:20261228:1030"
        nif = "NIFTY:20261228:1045"
        sig_c = pd.DataFrame([
            {"signal_id": bnf, "signal_time": "2026-12-28 10:30:00",
             "index": "BANKNIFTY", "side": "LONG",
             "decision": "TRADED", "skip_reason": ""},
            {"signal_id": nif, "signal_time": "2026-12-28 10:45:00",
             "index": "NIFTY", "side": "LONG",
             "decision": "TRADED", "skip_reason": ""},
        ])
        sig_d = pd.DataFrame([
            {"signal_id": bnf, "signal_time": "2026-12-28 10:30:00",
             "index": "BANKNIFTY", "side": "LONG",
             "decision": "SKIPPED", "skip_reason": "body_filter"},
            {"signal_id": nif, "signal_time": "2026-12-28 10:45:00",
             "index": "NIFTY", "side": "LONG",
             "decision": "TRADED", "skip_reason": ""},
        ])
        sig_e = pd.DataFrame([
            {"signal_id": bnf, "signal_time": "2026-12-28 10:30:00",
             "index": "BANKNIFTY", "side": "LONG",
             "decision": "SKIPPED", "skip_reason": "body_filter"},
            {"signal_id": nif, "signal_time": "2026-12-28 10:45:00",
             "index": "NIFTY", "side": "LONG",
             "decision": "SKIPPED", "skip_reason": "volume_filter"},
        ])
        trd_c = pd.DataFrame([
            {"signal_id": bnf, "entry_time": "2026-12-28 10:30:00",
             "net_pnl": -10000.0},
            {"signal_id": nif, "entry_time": "2026-12-28 10:45:00",
             "net_pnl": -8000.0},
        ])
        trd_d = pd.DataFrame([
            {"signal_id": nif, "entry_time": "2026-12-28 10:45:00",
             "net_pnl": 200.0},
        ])
        for tag, sig, trd in (("expC", sig_c, trd_c),
                              ("expD", sig_d, trd_d)):
            sig.to_csv(tmpdir / f"live_paper_trade_log_{tag}_signals.csv",
                       index=False)
            trd.to_csv(tmpdir / f"live_paper_trade_log_{tag}.csv", index=False)
        sig_e.to_csv(tmpdir / "live_paper_trade_log_expE_signals.csv",
                     index=False)

        scoring = dr.score_hard_signals_daily(date(2026, 12, 28))
        body = scoring["hard:body_filter"]
        check("hard scoring fix: same blocked signal not double-counted",
              body["blocked"] == 2 and body["real_saved"] == 10000.0
              and body["n_real_losers"] == 1,
              str(body))
        vol = scoring["hard:volume_filter"]
        check("hard scoring fix: per-arm outcomes averaged, not overwritten",
              vol["blocked"] == 1
              and abs(vol["real_saved"] - 3900.0) < 1e-9
              and vol["n_real_losers"] == 1,
              str(vol))
    finally:
        dr.BASE = old_base
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_daily_report_soft_impact_accumulates_across_arms():
    """Soft virtual impact must sum all experiments, not only the last arm."""
    import daily_report as dr
    import shutil
    from datetime import date

    old_base = dr.BASE
    tmpdir = Path(tempfile.mkdtemp(prefix="dr_soft_imp_"))
    try:
        dr.BASE = tmpdir
        rows = {
            "expC": ("s_c", "2026-12-28 10:00:00", "LOSS", -1.0, -1000.0),
            "expD": ("s_d", "2026-12-28 11:00:00", "TRAIL", 0.5, 500.0),
            "expE": ("s_e", "2026-12-28 12:00:00", "LOSS", -1.0, -200.0),
        }
        for tag, (sid, ts, outcome, nr, pnl) in rows.items():
            pd.DataFrame([{
                "signal_id": sid, "signal_time": ts, "side": "LONG",
                "pcr_oi": 1.2, "gex_regime": "positive",
            }]).to_csv(tmpdir / f"live_paper_trade_log_{tag}_signals.csv",
                       index=False)
            pd.DataFrame([{
                "signal_id": sid, "entry_time": ts, "outcome": outcome,
                "net_r": nr, "net_pnl": pnl,
            }]).to_csv(tmpdir / f"live_paper_trade_log_{tag}.csv", index=False)

        scoring = dr.score_soft_signals_daily(date(2026, 12, 28))
        pcr = scoring["soft:pcr_oi"]
        check("soft impact fix: calls pooled across all 3 arms",
              pcr["calls"] == 3 and pcr["correct"] == 2
              and pcr["incorrect"] == 1, str(pcr))
        check("soft impact fix: saved/missed summed across arms",
              pcr["impact_value"] == 700.0
              and abs(pcr["impact_value"] - 700.0) < 1e-9
              and "saved Rs.1,200 on 2 loser" in pcr["impact"]
              and "missed Rs.500 on 1 winner" in pcr["impact"],
              pcr.get("impact"))
    finally:
        dr.BASE = old_base
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_main_bot_day_roll_resets_soft_shadow_state():
    """Main bot day roll must clear breadth/soft/shadow state like expE."""
    import threading
    from types import SimpleNamespace
    from datetime import date

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "live_kite_api_paper_trading.py")
    spec = importlib.util.spec_from_file_location("day_roll_main_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["day_roll_main_mod"] = mod
    spec.loader.exec_module(mod)

    d = SimpleNamespace()
    d.lock = threading.Lock()
    d.indices = ["NIFTY", "BANKNIFTY"]
    d.capital = 500000.0
    d.cfg = SimpleNamespace(max_daily_loss_pct=0.035)
    d.current_day = date(2026, 12, 30)
    d.trades_today = 3
    d.day_start_capital = 490000.0
    d.day_realized_pnl = 10000.0
    d.trading_halted_today = True
    d.halt_reason = "daily_loss"
    d._pending_halt_flatten = True
    d._halt_flatten_attempt = 1
    d._force_reconnects_today = 2
    d._force_reconnect_cap_alerted = True
    d._day_session_start = None
    d._day_session_end = None
    d._day_reconnects = 1
    d._day_rest_fallbacks = 1
    d._day_reprimes = 1
    d._day_warmup_misses = 1
    d._day_missed_candles = 1
    d._day_drift_bars = 1
    d._day_drift_dhigh = 1.0
    d._day_drift_dlow = 1.0
    d._day_reconcile_bars = 1
    d._day_reconcile_misses = 1
    d._day_equity_peak = 500000.0
    d._day_max_dd = 0.0
    d._day_max_dd_pct = 0.0
    d._day_open_gap = {}
    d._today_open = {}
    d._path_last_sample = {}
    d._day_stats = lambda day: (3, 10000.0)
    d._notify = lambda *a, **k: None
    d._close_shadow_hedges = lambda *a, **k: None
    d._fg_force_close_all = lambda *a, **k: None
    d._fgd_force_close_all = lambda *a, **k: None
    d._write_daily_row = lambda day: None
    # Stale state from the closing session.
    d.constituent_breadth_history = {i: "stale" for i in d.indices}
    d._last_breadth_history_key = {i: "stale" for i in d.indices}
    d.soft_latest = {i: {"stale": 1} for i in d.indices}
    d.soft_signal_latest = {i: {"stale": 1} for i in d.indices}
    d.arbitrage_latest = {i: {"stale": 1} for i in d.indices}
    d.basket_hedge_latest = {i: {"stale": 1} for i in d.indices}
    d.whiplash_latest = {i: {"stale": 1} for i in d.indices}
    d.shadow_hedge_active = {i: {"stale": 1} for i in d.indices}
    d.shadow_hedge_closed_history = [{"stale": 1}]
    d.shadow_hedge_latest = {i: {"stale": 1} for i in d.indices}
    d._last_option_positioning_fetch = "stale"
    d._last_flow_attempt_date = "stale"
    for name in ("_fg_state", "_fg_day_open", "_fg_gap_pct", "_fg_morning_high",
                 "_fg_mc_low", "_fg_failure_time", "_fg_signal_time",
                 "_fg_signal_close", "_fg_stop", "_fg_entry_price",
                 "_fg_entry_time"):
        setattr(d, name, {i: "stale" for i in d.indices})
    for name in ("_fgd_state", "_fgd_day_open", "_fgd_gap_pct",
                 "_fgd_morning_low", "_fgd_mc_high", "_fgd_failure_time",
                 "_fgd_signal_time", "_fgd_signal_close", "_fgd_stop",
                 "_fgd_entry_price", "_fgd_entry_time"):
        setattr(d, name, {i: "stale" for i in d.indices})
    d._fg_option = {i: {"option_status": "ok"} for i in d.indices}
    d._fgd_option = {i: {"option_status": "ok"} for i in d.indices}
    d._fg_quote_cache = {i: {"NIFTY26DEC25000PE": (None, 100.0)}
                         for i in d.indices}
    d._fg_plan_cache = {i: {"fg": (None, {"option_status": "ok"})}
                        for i in d.indices}
    d._fg_prefetch_bar = {i: "stale" for i in d.indices}
    d.india_vix = 15.0
    d.vix_prev_close = 14.0

    old_now = mod.now_ist
    try:
        mod.now_ist = lambda: datetime(2026, 12, 31, 9, 0, 0)
        mod.LivePaperTrader._roll_day_if_needed(d)
        check("day roll fix: new session date",
              d.current_day == date(2026, 12, 31), str(d.current_day))
        check("day roll fix: breadth history reset",
              all(not d.constituent_breadth_history[i] for i in d.indices)
              and all(d._last_breadth_history_key[i] is None
                      for i in d.indices),
              str(d.constituent_breadth_history))
        check("day roll fix: soft/arb/basket/whiplash latest reset",
              all(d.soft_latest[i] == {} and d.soft_signal_latest[i] == {}
                  and d.arbitrage_latest[i] == {}
                  and d.basket_hedge_latest[i] == {}
                  and d.whiplash_latest[i] == {} for i in d.indices),
              str(d.soft_latest))
        check("day roll fix: shadow hedge state reset",
              all(d.shadow_hedge_active[i] is None for i in d.indices)
              and d.shadow_hedge_closed_history == []
              and all(d.shadow_hedge_latest[i] == {} for i in d.indices),
              str(d.shadow_hedge_closed_history))
        check("day roll fix: option/flow fetch markers reset",
              d._last_option_positioning_fetch is None
              and d._last_flow_attempt_date is None,
              f"{d._last_option_positioning_fetch}/{d._last_flow_attempt_date}")
        check("day roll fix: failed-gap-down shadow state reset",
              all(d._fgd_state[i] is None
                  and d._fgd_day_open[i] is None
                  and d._fgd_gap_pct[i] is None
                  and d._fgd_morning_low[i] is None
                  and d._fgd_mc_high[i] is None
                  and d._fgd_failure_time[i] is None
                  and d._fgd_signal_time[i] is None
                  and d._fgd_signal_close[i] is None
                  and d._fgd_stop[i] is None
                  and d._fgd_entry_price[i] is None
                  and d._fgd_entry_time[i] is None
                  for i in d.indices),
              str(d._fgd_state))
        check("day roll fix: failed-gap option path/caches reset",
              all(d._fg_option[i] is None and d._fgd_option[i] is None
                  and d._fg_quote_cache[i] == {}
                  and d._fg_plan_cache[i] == {}
                  and d._fg_prefetch_bar[i] is None
                  for i in d.indices),
              f"opt={d._fg_option} qc={d._fg_quote_cache}")
    finally:
        mod.now_ist = old_now


def test_daily_report_arm_start_capital_derivation():
    """arm_daily derives start capital when the daily CSV lacks balance."""
    import daily_report as dr
    import shutil
    from datetime import date

    old_base = dr.BASE
    tmpdir = Path(tempfile.mkdtemp(prefix="dr_bal_"))
    try:
        dr.BASE = tmpdir
        daily = pd.DataFrame([{
            "day": "2026-12-30", "day_pnl": 13422.45,
            "end_capital": 502178.08, "halted": False,
        }])
        daily.to_csv(tmpdir / "daily.csv", index=False)
        res = dr.arm_daily(tmpdir / "missing_trades.csv",
                           tmpdir / "missing_signals.csv",
                           tmpdir / "daily.csv", "expC",
                           date(2026, 12, 30))
        check("arm_daily fix: start capital derived from end - day P&L",
              res["day_start_capital"] is not None
              and abs(res["day_start_capital"] - 488755.63) < 0.01,
              str(res["day_start_capital"]))
    finally:
        dr.BASE = old_base
        shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    test_option_movement_and_flow()
    test_basis_arbitrage()
    test_hedge_cost_and_basket_verdict()
    test_whiplash_risk()
    test_constituent_dispersion()
    test_shadow_hedge_accounting()
    test_expE_soft_signal_fields_integration()
    test_daily_row_upsert_bool_soft_fields()
    test_reviewed_soft_signal_helpers()
    test_reviewed_soft_fields_on_both_bots()
    test_base_option_positioning_port()
    test_adaptive_body_threshold()
    test_vol_timing_soft_signal()
    test_backtest_short_simulation()
    test_daily_report_quality_helpers()
    test_daily_report_market_retrospective()
    test_failed_gap_shadow_gap_below_threshold()
    test_failed_gap_shadow_gap_down_no_signal()
    test_failed_gap_shadow_full_short_trade()
    test_failed_gap_shadow_eod_exit()
    test_failed_gap_shadow_one_signal_per_day()
    test_failed_gap_shadow_cutoff()
    test_failed_gap_shadow_entry_bar_stop_uses_signal_stop()
    test_failed_gap_shadow_failure_on_0915_bar()
    test_failed_gap_backtest_morning_high_export()
    test_failed_gap_shadow_disabled_by_default()
    test_failed_gap_shadow_daily_report()
    test_failed_gap_down_shadow_full_long_trade()
    test_failed_gap_down_shadow_eod_exit()
    test_failed_gap_down_shadow_entry_bar_stop_uses_signal_stop()
    test_failed_gap_down_shadow_wrong_direction_or_threshold()
    test_failed_gap_down_shadow_0915_failure_and_cutoff()
    test_failed_gap_down_shadow_disabled_by_default()
    test_failed_gap_down_backtest_long()
    test_failed_gap_down_shadow_daily_report()
    test_failed_gap_shadow_option_short_premium_costs_slippage()
    test_failed_gap_down_option_premium_stop_and_ledger()
    test_failed_gap_shadow_option_premium_stop_on_entry_bar()
    test_failed_gap_shadow_option_fail_open_missing_quote_and_size_cap()
    test_failed_gap_shadow_daily_report_option_stats()
    # Bug 1 regression: entry premium re-priced at next bar open
    test_failed_gap_shadow_option_entry_repriced_at_next_bar()
    # Bug 2 regression: PREMIUM_STOP not masked by EOD at 15:15
    test_failed_gap_shadow_option_premium_stop_not_masked_by_eod()
    # Bug 3 regression: quote pool fail-open and no thread leak
    test_failed_gap_shadow_quote_pool_fail_open_and_no_leak()
    # Bug 4 regression: per-index option stats without r_multiple
    test_failed_gap_daily_report_per_index_without_r_multiple()
    # Bug 5 regression: restart reconciliation of open shadow rows
    test_failed_gap_shadow_restart_reconciliation()
    test_signal_quality_uses_gex_proxy()
    test_daily_report_soft_short_inversion_and_signed_impact()
    test_daily_report_hard_scoring_includes_aborted()
    test_failed_gap_backtest_default_cutoff_and_eod()
    test_daily_report_pooled_signal_quality_dedup()
    test_daily_report_hard_scoring_signal_id_and_dedupe()
    test_daily_report_soft_impact_accumulates_across_arms()
    test_main_bot_day_roll_resets_soft_shadow_state()
    test_daily_report_arm_start_capital_derivation()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED: {FAILS}")
        return 1
    print("\nALL SOFT HEDGE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
