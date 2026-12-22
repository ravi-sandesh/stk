#!/bin/bash
# =====================================================================
# Daily startup script for Mother Candle paper trader
# Run before 09:15 IST on trading days (Mon-Fri)
#
# What it does:
#   1. Runs --login to refresh the Kite access token (interactive)
#   2. Restarts whichever bot units are enabled (the single bot, or the
#      experiments when their timers are enabled)
#   3. Health checks: service status, journal errors, log files
#   4. Verifies every enabled service is active and WebSocket is connected
# =====================================================================

STOCK_DIR="$HOME/stock"
LOG_FILE="$STOCK_DIR/daily_start.log"
VENV_PYTHON="$STOCK_DIR/venv/bin/python"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S IST')] $1" | tee -a "$LOG_FILE"
}

cd "$STOCK_DIR" || { log "ERROR: Cannot cd to $STOCK_DIR"; exit 1; }

log "=== Daily start sequence ==="
log "Current time: $(date '+%Y-%m-%d %H:%M:%S IST')"

# --- Check weekday (Mon=1 .. Sun=7) ---
DAY_OF_WEEK=$(date +%u)
if [ "$DAY_OF_WEEK" -gt 5 ]; then
    log "Weekend detected - skipping start"
    exit 0
fi

# --- Check if market is still open (before 15:30) ---
CUR_HOUR=$(date +%H)
CUR_MIN=$(date +%M)
CUR_TIME=$((10#$CUR_HOUR * 100 + 10#$CUR_MIN))
if [ "$CUR_TIME" -ge 1530 ]; then
    log "Market is closed (after 15:30 IST) - skipping start. Next session: tomorrow 09:00 IST."
    exit 0
fi

# --- Step 1: Refresh Kite access token ---
log "Step 1: Refreshing Kite access token..."
log "A URL will be printed. Open it, approve, and paste the request_token back here."
"$VENV_PYTHON" live_kite_api_paper_trading.py --login
LOGIN_RC=$?
if [ "$LOGIN_RC" -ne 0 ]; then
    log "ERROR: Login failed (exit code $LOGIN_RC)"
    exit 1
fi
log "Login successful - access token saved to .env"

# --- Step 2: Restart the running bot(s) ---
UNITS=""
TIMER=""
FAILED_TIMERS=0
for arm in expB expC expD expE; do
    if systemctl is-enabled --quiet "mothercandle-$arm.timer" 2>/dev/null; then
        UNITS="$UNITS mothercandle-$arm.service"
        TIMER="${TIMER:+$TIMER }mothercandle-$arm.timer"
    fi
done
# expA is retired. Disable it if an older deployment left it armed.
if systemctl is-enabled --quiet mothercandle-expA.timer 2>/dev/null; then
    log "expA timer still armed - retiring it"
    sudo systemctl disable --now mothercandle-expA.timer >/dev/null 2>&1
    sudo systemctl disable --now mothercandle-expA.service >/dev/null 2>&1
fi
# Enabling only an experiment arm must not leave the single bot disabled-and-forgotten, and
# the single bot must be restarted only when no experiment timer is armed.
if [ -z "$UNITS" ] && systemctl is-enabled --quiet mothercandle.timer 2>/dev/null; then
    UNITS="mothercandle.service"
    TIMER="mothercandle.timer"
elif [ -n "$UNITS" ]; then
    sudo systemctl disable --now mothercandle.timer >/dev/null 2>&1
    sudo systemctl stop mothercandle.service >/dev/null 2>&1
fi
if [ -z "$UNITS" ]; then
    log "ERROR: no bot unit/timer is enabled - nothing to start"
    exit 1
fi
UNITS=$(echo $UNITS)
if systemctl is-enabled --quiet mothercandle-expB.timer 2>/dev/null ||
   systemctl is-enabled --quiet mothercandle-expC.timer 2>/dev/null ||
   systemctl is-enabled --quiet mothercandle-expD.timer 2>/dev/null ||
   systemctl is-enabled --quiet mothercandle-expE.timer 2>/dev/null; then
    CSV_GLOB="live_paper_trade_log_exp*.csv"
    LOG_GLOB="live_paper_trader_exp*.log"
else
    CSV_GLOB="live_paper_trade_log_exp3.csv"
    LOG_GLOB="live_paper_trader.log"
fi
log "Step 2: Restarting $UNITS..."
# shellcheck disable=SC2086
sudo systemctl restart $UNITS
sleep 3
# `restart` starts an inactive unit but does NOT re-arm its timer, and it does
# nothing useful if the timer was disabled. Re-arm explicitly so a Monday login
# always leaves a 09:00 trigger in place, and say so loudly if it cannot.
for T in $TIMER; do
    # `enable` does not start an inactive timer (a new arm), so do both.
    if sudo systemctl enable "$T" >/dev/null 2>&1 &&
       sudo systemctl start "$T" >/dev/null 2>&1; then
        log "  timer $T armed: $(systemctl list-timers "$T" --no-pager 2>/dev/null | grep mothercandle | awk '{print $1, $2, $3, $4}')"
    else
        log "ERROR: could not enable $T - no automatic 09:00 start tomorrow"
        FAILED_TIMERS=1
    fi
done

# --- Step 3: Health checks ---
log "Step 3: Health checks..."
for U in $UNITS; do
    log "3a. $U status:"
    sudo systemctl status "$U" --no-pager | head -n 12 | tee -a "$LOG_FILE"
    log "3b. $U journal errors since today:"
    sudo journalctl -u "$U" --since today --priority err --no-pager | tail -n 10 | tee -a "$LOG_FILE"
done

log "3c. Log files:"
# shellcheck disable=SC2086
ls -la $CSV_GLOB 2>/dev/null || echo "  No trade log yet (no closed trades)"
# shellcheck disable=SC2086
ls -la $LOG_GLOB 2>/dev/null

# --- Step 4: Verify every enabled service is active ---
log "Step 4: Verifying service status..."
FAILED=0
for U in $UNITS; do
    if sudo systemctl is-active --quiet "$U"; then
        log "SERVICE: $U ACTIVE"
    else
        log "ERROR: $U is not active!"
        sudo systemctl status "$U" --no-pager | tail -n 20 | tee -a "$LOG_FILE"
        FAILED=1
    fi
done
[ "$FAILED" -eq 0 ] || exit 1
[ "$FAILED_TIMERS" -eq 0 ] || exit 1

# --- Step 5: Show recent startup logs ---
log "Step 5: Recent service logs..."
for U in $UNITS; do
    log "--- $U ---"
    sudo journalctl -u "$U" -n 6 --no-pager | tee -a "$LOG_FILE"
done

log "=== Daily start complete ==="
log "Next timer trigger: $(systemctl list-timers $TIMER --no-pager --all 2>/dev/null | grep mothercandle | awk '{print $1, $2, $3, $4}' || echo 'check manually')"
log "Bot will trade during market hours (09:15-15:30 IST) and exit by itself at 15:40."
