#!/bin/bash
# =====================================================================
# Parallel OCI paper experiments:
#   expA = body filter OFF (baseline)      [RETIRED 2026-12-01]
#   expB = body >= 0.60x avg8, -20% stop, +40% target  [RETIRED 2026-12-19]
#   expC = body >= 0.60x avg8, -10% stop, +30% target (same entries, same
#          risk budget; the target differs so the two arms also answer
#          "bank earlier or ride")
#   expD = expC clone with --adx-heavy 45 (Rule 7 cap raised from 35) so the
#          measured ADX 35-45 band (+0.364R/trade on the chain at expC exits)
#          actually trades live; stop -8%; ADX > 45 stays blocked. Runs
#          --shadow-tracking (log-only, no exit changes),
#          --global-index-trend (logs S&P 500/Dow/Nikkei/... trends plus a
#          Nifty movement probability) and --constituent-impact (logs NIFTY/
#          BANKNIFTY constituent breadth and top FF-weighted contributors from
#          the live Kite quote session, log-only). Uses the third Kite
#          WebSocket (limit 3).
#          expD is also the test arm for --body-min-adaptive: body_filter's
#          threshold is adjusted per signal from whiplash_level (-0.2 LOW,
#          +0.2 ELEVATED/HIGH), realized_vs_implied_ratio (-0.2 when > 1.0)
#          and |breadth_gap_pct| (+0.2 when >= 10pp), clamped 0.2-1.4x.
#          expC (0.6 static) and expE (1.0 static) stay as controls.
#          expD additionally runs two log-only, paper-only failed-gap shadow
#          arms with separate virtual ledgers: gap-up breakdown SHORT
#          (--failed-gap-shadow) and gap-down fade LONG
#          (--failed-gap-down-shadow). Neither touches expD entries/exits/risk.
#   expE = standalone expD clone in live_kite_api_paper_trading_expE.py,
#          taking expB's 09:01 slot alongside expC and expD. Runs the
#          --late-entry-ab-test A/B test (per-day BLOCK/NO_BLOCK on the 14:00
#          late-entry block, logged in late_entry_ab_arm) so the block can be
#          re-tested live: the 1-year backtest showed it removes 32 signals
#          worth +16.23R (P(block hurts)=0.92, not significant).
#          --constituent-breakout-monitor logs mother-candle breakout status
#          for the top 5 FF-weighted constituents of each index (log-only,
#          soft; logged in soft_alerts and const_breakout_* columns).
#
# All arms share the post-scale ratchet (--trail-giveback 0.30): after the
# +20% add, the stop trails 30% of the peak gain instead of holding a fixed
# 50% lock. Measured on 3 Dec 2026 paths: net Rs.40,786 vs Rs.13,005 and max
# portfolio MTM drawdown 3.42% vs 9.17%. Rule 1 now also halts on portfolio
# MTM (3.5% of day-start capital) and flattens the book.
#
# expC's target moved 40% -> 30% on 3 Dec 2026, measured two ways before the
# change: on the 3 Dec expC paths with the live exit engine, +30% replayed to
# Rs.54,966 vs Rs.44,643 at +40% (the 12:00 NIFTY peaked at +31.1% and would
# have banked instead of trailing out); on the 2024 Nifty backtest with the
# same ratchet, +30% made Rs.53,767 vs Rs.42,761 at +40%, the gain coming from
# 15 extra trades that only exist because the target is nearer, not from a
# higher hit rate on the trades both runs share. expC is now that experiment.
#
# expA and expB produced byte-identical results for 5 sessions, so expA was
# retired to free a WebSocket. expB was retired on 19 Dec 2026 so expE can run
# alongside expC and expD (Kite allows 3 concurrent WebSockets): expE + expC +
# expD exactly fill it, with no reconnect headroom. Retired CSV/log/state
# files are left in place.
#
# Each arm gets its own systemd unit, trade CSV, log and position-state file.
#
# Usage: bash deploy/setup_experiments.sh <on|off|status> [banknifty_risk]
#   on     -> write units + staggered timers (expE 09:01, expC 09:02,
#             expD 09:03), disable expA/expB and the single original bot, and
#             start the arms now only if the session has not ended
#   off    -> stop every arm, re-enable the single original bot
#   status -> print unit/timer state and the last startup lines
#
# expC starts 60s after expE and expD 60s after expC on purpose: Kite's
# historical_data limit is 3 requests/second per API key (not per process),
# and each bot fetches NIFTY/BANKNIFTY/VIX history during warm-up.
#
# All units use the same .env, so run ./daily_start.sh before 09:15 to refresh
# the Kite token; it restarts whichever units are enabled.
# =====================================================================
set -u

MODE="${1:-status}"
RISK="${2:-9100}"
BASE="${HOME}/stock"
PY="$BASE/venv/bin/python"
BOT="$BASE/live_kite_api_paper_trading.py"
BOT_E="$BASE/live_kite_api_paper_trading_expE.py"

write_unit() {   # $1=name  $2=csv  $3=log  $4=body_min  $5=sl_pct  $6=target_pct  $7=extra args (optional)  $8=bot script (optional)
    local bot="${8:-$BOT}"
    sudo tee "/etc/systemd/system/mothercandle-$1.service" >/dev/null <<EOF
[Unit]
Description=Mother Candle paper trader ($1)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=$BASE
Environment=PYTHONUNBUFFERED=1
Environment=TZ=Asia/Kolkata
Environment=KITE_RISK_BANKNIFTY=$RISK
Environment=KITE_SLIPPAGE=0.10
ExecStart=$PY $bot --log-csv $2 --log-file $3 --body-min $4 --sl-pct $5 --target-pct $6 --trail-giveback 0.30 ${7:-}
Restart=on-failure
RestartSec=30
# Backstop only: the bot exits itself at 15:40 IST (session_end).
RuntimeMaxSec=43200
TimeoutStopSec=90

[Install]
WantedBy=multi-user.target
EOF
}

write_timer() {  # $1=name  $2=start time (HH:MM:SS)
    sudo tee "/etc/systemd/system/mothercandle-$1.timer" >/dev/null <<EOF
[Unit]
Description=Start the Mother Candle paper trader ($1) at $2 IST on weekdays

[Timer]
OnCalendar=Mon..Fri $2
# Do NOT start a missed run late (e.g. after a reboot at 14:00).
Persistent=false
Unit=mothercandle-$1.service

[Install]
WantedBy=timers.target
EOF
}

show_status() {
    for u in mothercandle.service mothercandle-expA.service mothercandle-expB.service mothercandle-expC.service mothercandle-expD.service mothercandle-expE.service; do
        echo "$u -> $(systemctl is-active $u 2>/dev/null)"
    done
    for t in mothercandle.timer mothercandle-expA.timer mothercandle-expB.timer mothercandle-expC.timer mothercandle-expD.timer mothercandle-expE.timer; do
        echo "$t -> enabled=$(systemctl is-enabled $t 2>/dev/null) active=$(systemctl is-active $t 2>/dev/null)"
    done
    for arm in expA expB expC expD expE; do
        echo "--- $arm startup ---"
        grep -E "Entry rules:|Trade log:|\[RESTORE\]" "$BASE/live_paper_trader_$arm.log" 2>/dev/null | tail -n 3
    done
}

case "$MODE" in
    on)
        write_unit expC "$BASE/live_paper_trade_log_expC.csv" "$BASE/live_paper_trader_expC.log" 0.6 0.10 0.30 "--soft-observability"
        write_unit expD "$BASE/live_paper_trade_log_expD.csv" "$BASE/live_paper_trader_expD.log" 0.75 0.08 0.30 "--adx-heavy 50 --shadow-tracking --global-index-trend --constituent-impact --soft-observability --volume-confirm-mult 0.4 --volume-lookback 20 --mc-reentry-exit --mc-confirm-samples 2 --stagnation-stop --stagnation-minutes 60 --stagnation-mult-r 1.0 --body-min-adaptive --failed-gap-shadow --failed-gap-down-shadow"
        write_unit expE "$BASE/live_paper_trade_log_expE.csv" "$BASE/live_paper_trader_expE.log" 0.75 0.08 0.30 "--adx-heavy 45 --shadow-tracking --global-index-trend --constituent-impact --constituent-breakout-monitor --volume-confirm-mult 0.4 --volume-lookback 20 --mc-reentry-exit --mc-confirm-samples 2 --stagnation-stop --stagnation-minutes 45 --stagnation-mult-r 1.0 --late-entry-ab-test --stop-mode spot_atr --stop-atr-mult 1.0 --entry-confirmation none" "$BOT_E"
        write_timer expE 09:01:00
        # expC starts 60s after expE and expD 60s after expC: Kite's
        # historical_data limit is 3 req/s PER API KEY, and all bots fetch
        # NIFTY/BANKNIFTY/VIX history at startup. Firing them together risks
        # a rate-limit error that a failed warm-up used to swallow, leaving
        # one arm with no indicators.
        write_timer expC 09:02:00
        write_timer expD 09:03:00
        sudo systemctl daemon-reload
        # expA and expB are retired; expE takes expB's 09:01 slot and the
        # third WebSocket alongside expC and expD.
        sudo systemctl disable --now mothercandle-expA.timer 2>/dev/null
        sudo systemctl disable --now mothercandle-expA.service 2>/dev/null
        sudo systemctl disable --now mothercandle-expB.timer 2>/dev/null
        sudo systemctl disable --now mothercandle-expB.service 2>/dev/null
        sudo systemctl disable --now mothercandle.timer 2>/dev/null
        sudo systemctl stop mothercandle.service 2>/dev/null
        sudo systemctl enable mothercandle-expE.timer mothercandle-expC.timer mothercandle-expD.timer 2>/dev/null
        # `enable` alone does not START a timer that was previously inactive
        # (expC/expD/expE), so arm all explicitly. `enable --now` would also
        # start the service, which must not happen after 15:40.
        sudo systemctl start mothercandle-expE.timer mothercandle-expC.timer mothercandle-expD.timer 2>/dev/null
        # Starting after 15:40 would exit immediately (session_end), so only
        # start now when there is still a session left.
        NOW=$(date +%H%M)
        if [ "$NOW" -lt 1540 ]; then
            sudo systemctl restart mothercandle-expE.service mothercandle-expC.service mothercandle-expD.service
            sleep 5
        fi
        {
            echo "MODE: on (BANKNIFTY risk Rs.$RISK, expA/expB retired)"
            show_status
            echo "Next expE timer: $(systemctl list-timers mothercandle-expE.timer --no-pager 2>/dev/null | grep expE | awk '{print $1, $2, $3, $4}')"
            echo "Next expC timer: $(systemctl list-timers mothercandle-expC.timer --no-pager 2>/dev/null | grep expC | awk '{print $1, $2, $3, $4}')"
            echo "Next expD timer: $(systemctl list-timers mothercandle-expD.timer --no-pager 2>/dev/null | grep expD | awk '{print $1, $2, $3, $4}')"
        } > /tmp/exp_setup.log 2>&1
        ;;
    off)
        sudo systemctl disable --now mothercandle-expA.timer 2>/dev/null
        sudo systemctl disable --now mothercandle-expA.service 2>/dev/null
        sudo systemctl disable --now mothercandle-expB.timer 2>/dev/null
        sudo systemctl disable --now mothercandle-expC.timer 2>/dev/null
        sudo systemctl disable --now mothercandle-expD.timer 2>/dev/null
        sudo systemctl disable --now mothercandle-expE.timer 2>/dev/null
        sudo systemctl disable --now mothercandle-expB.service 2>/dev/null
        sudo systemctl disable --now mothercandle-expC.service 2>/dev/null
        sudo systemctl disable --now mothercandle-expD.service 2>/dev/null
        sudo systemctl disable --now mothercandle-expE.service 2>/dev/null
        sudo systemctl enable mothercandle.timer 2>/dev/null
        NOW=$(date +%H%M)
        if [ "$NOW" -lt 1540 ]; then
            sudo systemctl restart mothercandle.service
            sleep 5
        fi
        {
            echo "MODE: off"
            show_status
            echo "--- original startup ---"
            grep -E "Entry rules:|Trade log:|\[RESTORE\]" "$BASE/live_paper_trader.log" 2>/dev/null | tail -n 3
        } > /tmp/exp_setup.log 2>&1
        ;;
    status)
        show_status
        ;;
    *)
        echo "usage: $0 <on|off|status> [banknifty_risk]" >&2
        exit 2
        ;;
esac
echo done
