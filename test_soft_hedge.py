#!/usr/bin/env python3
"""Offline tests for log-only arbitrage/basis, basket-hedge and whiplash logic."""
import importlib.util
import os
import sys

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
    check("soft alerts include basis/hedge/whiplash/major move",
          all(part in fields["soft_alerts"] for part in (
              "basis_index_cheap", "hedged_basket_candidate",
              "whiplash_ELEVATED", "option_move_major")),
          fields["soft_alerts"])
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


def main():
    test_option_movement_and_flow()
    test_basis_arbitrage()
    test_hedge_cost_and_basket_verdict()
    test_whiplash_risk()
    test_constituent_dispersion()
    test_expE_soft_signal_fields_integration()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED: {FAILS}")
        return 1
    print("\nALL SOFT HEDGE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
