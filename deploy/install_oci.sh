#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Install the Mother Candle paper trader as a systemd service/timer.
# Target: Ubuntu 24.04 on Oracle Cloud Always Free (Ampere A1 or AMD micro).
#
# Usage (from anywhere inside the project):
#     bash deploy/install_oci.sh
#
# The script:
#   1. installs python3-venv + tzdata
#   2. sets the system timezone to Asia/Kolkata
#   3. creates ./venv and installs deploy/requirements.txt
#   4. installs and enables mothercandle.service + mothercandle.timer
#
# It never touches .env contents; it only tightens its permissions.
# ---------------------------------------------------------------------------
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${SUDO_USER:-$USER}"
SERVICE=/etc/systemd/system/mothercandle.service
TIMER=/etc/systemd/system/mothercandle.timer

echo "==> Project directory : $APP_DIR"
echo "==> Service user      : $RUN_USER"

if [ "$(id -u)" -ne 0 ]; then
    echo "==> Re-running with sudo (needed for apt + systemd)..."
    exec sudo -E bash "$0" "$@"
fi

echo "==> Installing system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip tzdata

echo "==> Setting timezone to Asia/Kolkata"
timedatectl set-timezone Asia/Kolkata

echo "==> Creating virtualenv"
sudo -u "$RUN_USER" python3 -m venv "$APP_DIR/venv"
sudo -u "$RUN_USER" "$APP_DIR/venv/bin/pip" install --upgrade pip -q
sudo -u "$RUN_USER" "$APP_DIR/venv/bin/pip" install -r "$APP_DIR/deploy/requirements.txt" -q

if [ ! -f "$APP_DIR/.env" ]; then
    echo
    echo "!!  $APP_DIR/.env is missing (or not readable)."
    echo "    Create it before the first run:"
    echo "      cp $APP_DIR/.env.example $APP_DIR/.env"
    echo "      nano $APP_DIR/.env        # fill KITE_API_KEY / KITE_API_SECRET"
    echo
fi
chmod 600 "$APP_DIR/.env" 2>/dev/null || true

echo "==> Installing systemd units"
sed -e "s|@APP_DIR@|$APP_DIR|g" -e "s|@RUN_USER@|$RUN_USER|g" \
    "$APP_DIR/deploy/mothercandle.service" > "$SERVICE"
sed -e "s|@APP_DIR@|$APP_DIR|g" \
    "$APP_DIR/deploy/mothercandle.timer" > "$TIMER"

# Units must be LF-only; strip any stray CR just in case.
sed -i 's/\r$//' "$SERVICE" "$TIMER"

systemctl daemon-reload
systemctl enable mothercandle.timer >/dev/null
chown -R "$RUN_USER":"$RUN_USER" "$APP_DIR/venv"

cat <<EOF

Done.

Next steps
----------
1) Create or refresh today's Kite access token (valid until ~6:00 AM IST):
     cd $APP_DIR && ./venv/bin/python live_kite_api_paper_trading.py --login

2) Smoke-test offline (expect 567 signals / 273 days, MATCH):
     cd $APP_DIR && ./venv/bin/python live_kite_api_paper_trading.py --self-test

3) Start a session right now (outside the timer):
     sudo systemctl start mothercandle.service
     sudo journalctl -u mothercandle.service -f

4) The timer auto-starts the bot Mon-Fri at 09:00 IST and stops it at ~15:30:
     systemctl list-timers mothercandle.timer
     systemctl status mothercandle.timer

Logs
----
  journalctl -u mothercandle.service -n 200 --no-pager   # console/journal
  $APP_DIR/live_paper_trader.log                          # bot's own log
  $APP_DIR/live_paper_trade_log_exp3.csv                  # trade log / P&L
EOF
