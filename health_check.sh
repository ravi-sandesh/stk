#!/bin/bash
# =====================================================================
# Health check script for Mother Candle paper trader
# Run anytime to verify the bot is healthy, especially mid-session
#
# It follows whichever units are actually enabled: the single
# mothercandle.service, or the expA/expB pair during the A/B run. The old
# version hard-coded mothercandle.service, so during the A/B it reported
# "Service is NOT active" while both experiments were trading.
# =====================================================================

STOCK_DIR="$HOME/stock"
cd "$STOCK_DIR" || { echo "ERROR: Cannot cd to $STOCK_DIR"; exit 1; }

# --- Work out which units are live (enabled OR active -> its service) ---
# Union, not just is-enabled: after `setup_experiments.sh off` the timers are
# disabled but the services can still be running until 15:40, and reporting
# only mothercandle.service would then miss the experiments entirely.
UNITS=""
TIMERS=""
CSV_GLOBS=""
LOG_GLOBS=""
add_unit() {   # $1=service  $2=timer
    case " $UNITS " in
        *" $1 "*) ;;
        *) UNITS="$UNITS $1"; TIMERS="$TIMERS $2" ;;
    esac
}
for pair in "expA" "expB"; do
    if systemctl is-enabled --quiet "mothercandle-$pair.timer" 2>/dev/null ||
       systemctl is-active --quiet "mothercandle-$pair.service" 2>/dev/null; then
        add_unit "mothercandle-$pair.service" "mothercandle-$pair.timer"
    fi
done
if systemctl is-enabled --quiet mothercandle.timer 2>/dev/null ||
   systemctl is-active --quiet mothercandle.service 2>/dev/null; then
    add_unit mothercandle.service mothercandle.timer
fi
if [ -z "$UNITS" ]; then
    # Nothing enabled and nothing active: still report the single bot so the
    # output says something useful.
    add_unit mothercandle.service mothercandle.timer
fi
UNITS=$(echo $UNITS)
TIMERS=$(echo $TIMERS)

if echo " $UNITS " | grep -qE "expA|expB"; then
    CSV_GLOBS="live_paper_trade_log_exp*.csv"
    LOG_GLOBS="live_paper_trader_exp*.log"
else
    CSV_GLOBS="live_paper_trade_log_exp3.csv"
    LOG_GLOBS="live_paper_trader.log"
fi

echo "============================================================"
echo "  Mother Candle Bot Health Check"
echo "  $(date '+%Y-%m-%d %H:%M:%S IST')"
echo "  Units : $UNITS"
echo "============================================================"

echo ""
echo "--- 1. Service status ---"
for U in $UNITS; do
    echo "[$U]"
    sudo systemctl status "$U" --no-pager | head -n 12
done
echo ""

echo "--- 2. Timer status ---"
for T in $TIMERS; do
    systemctl list-timers "$T" --no-pager --all 2>/dev/null | grep mothercandle \
        || echo "  $T not found / not armed"
done
echo ""

echo "--- 3. Journal errors since today ---"
for U in $UNITS; do
    echo "[$U]"
    sudo journalctl -u "$U" --since today --priority err --no-pager | tail -n 10
done
echo ""

echo "--- 4. Trade log (today's trades) ---"
# Trades belong to the day they CLOSED (that is when P&L is booked), so group by
# exit_time; keying off entry_time showed 0 for a trade opened yesterday.
# shellcheck disable=SC2086
FOUND_LOG=0
for f in $CSV_GLOBS; do
    [ -f "$f" ] || continue
    FOUND_LOG=1
    ./venv/bin/python - "$f" <<'PY'
import sys
import pandas as pd
from datetime import date

path = sys.argv[1]
df = pd.read_csv(path)
if df.empty:
    print(f"  {path}: empty")
    raise SystemExit(0)
stamp = None
for col in ("exit_time", "entry_time"):
    if col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce")
        stamp = parsed if stamp is None else stamp.fillna(parsed)
if stamp is None:
    print(f"  {path}: no time column")
    raise SystemExit(0)
today = df[stamp.dt.date == date.today()]
print(f"  {path}: {len(today)} closed today")
if len(today):
    print("    Day P&L: Rs.", round(today["net_pnl"].sum(), 2))
    if "balance" in today.columns:
        print("    Balance: Rs.", round(today["balance"].iloc[-1], 2))
PY
done
[ "$FOUND_LOG" -eq 1 ] || echo "  No trade log file yet (no closed trades)"
echo ""

echo "--- 5. Log files ---"
# shellcheck disable=SC2086
ls -la $LOG_GLOBS 2>/dev/null || echo "  (no log files)"
# shellcheck disable=SC2086
ls -la $CSV_GLOBS 2>/dev/null || echo "  (trade log not created yet)"
echo ""

echo "--- 6. Recent log tail (last 10 lines) ---"
for f in $LOG_GLOBS; do
    [ -f "$f" ] || continue
    echo "[$f]"
    tail -n 10 "$f"
done
echo ""

echo "--- 7. Common issue checks ---"
ISSUES=0
for U in $UNITS; do
    if sudo journalctl -u "$U" --since today --no-pager | grep -q "403 - Forbidden"; then
        echo "  [ISSUE] $U: WebSocket 403 Forbidden - access token expired!"
        echo "          Fix: ./daily_start.sh (runs --login and restarts)"
        ISSUES=1
    fi
    if sudo journalctl -u "$U" --since today --no-pager | grep -q "India VIX last updated"; then
        echo "  [WARN] $U: VIX staleness warning - VIX feed may be slow"
    fi
    if sudo journalctl -u "$U" --since today --no-pager | grep -q "RULE 1"; then
        echo "  [WARN] $U: rule 1 daily loss limit was hit today"
    fi
done
[ "$ISSUES" -eq 0 ] && echo "  [OK] No 403 Forbidden errors"

ACTIVE=0
for U in $UNITS; do
    if sudo systemctl is-active --quiet "$U"; then
        echo "  [OK] $U is ACTIVE"
        ACTIVE=$((ACTIVE + 1))
    else
        echo "  [ISSUE] $U is NOT active!"
    fi
done
# Before 09:00 the timer has not fired yet; that is not a failure.
NOW=$(date +%H%M)
if [ "$ACTIVE" -eq 0 ]; then
    if [ "$NOW" -lt 900 ]; then
        echo "  [OK] No unit active yet (before 09:00 IST) - timers will start them"
    else
        echo "          Fix: sudo systemctl restart $UNITS"
    fi
fi
echo ""

echo "============================================================"
echo "  Health check complete"
echo "============================================================"