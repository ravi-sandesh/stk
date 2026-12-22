#!/bin/bash
# Install / remove the pre-market Kite token check.
#
# The check validates KITE_ACCESS_TOKEN and pushes an ntfy alert to the phone
# when it is missing or expired, so the token can be refreshed before 09:15.
#
# Usage: bash deploy/setup_token_check.sh <on|off|run|status>
#   on     -> install units, enable and start the timer
#   off    -> stop and disable the timer
#   run    -> run the check once now (sends an alert if the token is stale)
#   status -> show timer state and the last check output
set -u

BASE="${HOME}/stock"
MODE="${1:-status}"

install_units() {
    sed -e "s|@APP_DIR@|$BASE|g" -e "s|@RUN_USER@|ubuntu|g" \
        "$BASE/deploy/mothercandle-tokencheck.service" \
        | sudo tee /etc/systemd/system/mothercandle-tokencheck.service >/dev/null
    sudo cp "$BASE/deploy/mothercandle-tokencheck.timer" \
        /etc/systemd/system/mothercandle-tokencheck.timer
    sudo systemctl daemon-reload
}

case "$MODE" in
    on)
        install_units
        sudo systemctl enable --now mothercandle-tokencheck.timer
        echo "token check timer enabled"
        systemctl list-timers 'mothercandle-tokencheck*' --all --no-pager
        ;;
    off)
        sudo systemctl disable --now mothercandle-tokencheck.timer 2>/dev/null
        echo "token check timer disabled"
        ;;
    run)
        sudo systemctl start mothercandle-tokencheck.service
        sleep 3
        sudo journalctl -u mothercandle-tokencheck.service -n 20 --no-pager
        ;;
    status)
        echo "timer: enabled=$(systemctl is-enabled mothercandle-tokencheck.timer 2>&1) active=$(systemctl is-active mothercandle-tokencheck.timer 2>&1)"
        systemctl list-timers 'mothercandle-tokencheck*' --all --no-pager
        echo "--- last check ---"
        sudo journalctl -u mothercandle-tokencheck.service -n 12 --no-pager 2>/dev/null
        ;;
    *)
        echo "usage: $0 <on|off|run|status>" >&2
        exit 2
        ;;
esac
echo done
