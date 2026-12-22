# OCI Always Free deployment

Run the Mother Candle paper trader unattended on an Oracle Cloud Always Free VM.

The bot only makes **outbound** connections (Kite REST + WebSocket), so it needs
**no inbound ports** other than SSH. It never places real orders — `LIVE` in the
logs means "paper accounting with simulated capital".

## 0. Before you start

- Kite Connect app is approved for your user (otherwise login fails with
  "The user is not enabled for the app").
- You have the OCI console open and an SSH key pair.

## 1. Create the instance

| Setting | Value |
|---|---|
| Region | **Mumbai (ap-mumbai-1)** or Hyderabad — lowest latency to NSE |
| Image | Canonical **Ubuntu 24.04** (needed: Python 3.12+ for pandas 3.x) |
| Shape (ARM) | `VM.Standard.A1.Flex`, **1 OCPU / 6 GB** (Always Free eligible) |
| Shape (AMD fallback) | `VM.Standard.E2.1.Micro`, 1 GB (also Always Free) |
| Boot volume | 50 GB (Always Free includes 200 GB total) |
| Networking | Default VCN, public subnet, **assign public IPv4** |
| SSH key | Upload your public key (or let OCI generate and download it) |

If Ampere shows "out of capacity", retry in another availability domain, try
1 OCPU / 6 GB (not the full 4 OCPU), or use the AMD micro shape. ARM is fine:
every pinned package has aarch64 wheels.

Security list: leave only **TCP 22 (SSH)** open. Do not open 80/443.

## 2. Connect and copy the project

```bash
ssh -i ~/oci_key ubuntu@<PUBLIC_IP>

# on the server
mkdir -p ~/stock
exit
```

From your laptop (PowerShell, in `E:\Ravi\stock`):

```powershell
scp -i $HOME\oci_key live_kite_api_paper_trading.py ubuntu@<PUBLIC_IP>:~/stock/
scp -i $HOME\oci_key -r deploy ubuntu@<PUBLIC_IP>:~/stock/
scp -i $HOME\oci_key .env.example ubuntu@<PUBLIC_IP>:~/stock/
```

Or clone the repo on the server and copy `.env.example` to `.env`.

## 3. Create `.env`

```bash
cd ~/stock
cp .env.example .env
nano .env          # fill KITE_API_KEY and KITE_API_SECRET (leave ACCESS_TOKEN blank)
chmod 600 .env
```

## 4. Install

```bash
cd ~/stock
bash deploy/install_oci.sh
```

This sets the timezone to Asia/Kolkata, builds `./venv`, installs the pinned
dependencies, and enables `mothercandle.timer` (Mon-Fri 09:00 IST).

## 5. Log in (daily task)

```bash
cd ~/stock
./venv/bin/python live_kite_api_paper_trading.py --login
```

The script prints a Kite login URL. Open it in **any** browser (your laptop is
fine), log in, then copy the `request_token` value from the redirect URL and
paste it into the SSH prompt. The token is written to `.env` and is valid until
~6:00 AM IST the next day.

Optional offline check:

```bash
./venv/bin/python live_kite_api_paper_trading.py --self-test
# expect: 567 signals / 273 days -> MATCH
```

### Automatic token reminder

The refresh itself is interactive, but a weekday timer can tell your phone when
the token has gone stale, so you are not left with a silently dead bot:

```bash
bash deploy/setup_token_check.sh on
```

This installs `mothercandle-tokencheck.timer`, which runs the check at **08:20**
and **08:55 IST, Mon-Fri**. `check_token.py` validates the token against Kite
and pushes an ntfy alert ("Kite token EXPIRED - run ./daily_start.sh") only when
it is missing or expired; it stays silent when the token is valid. A network
failure is reported as `UNKNOWN` and does not send a false alarm.

Manual checks:

```bash
./venv/bin/python check_token.py --dry-run   # verdict only, no push
./venv/bin/python check_token.py             # push if stale
bash deploy/setup_token_check.sh status      # timer + last result
```

## 6. Run

Start manually now:

```bash
sudo systemctl start mothercandle.service
sudo journalctl -u mothercandle.service -f
```

Check the schedule:

```bash
systemctl list-timers mothercandle.timer
systemctl status mothercandle.timer
```

The timer starts the bot at 09:00 IST and `RuntimeMaxSec` stops it at ~15:30
(square-off is 15:25). It only runs Mon-Fri.

## 7. Daily P&L

```bash
cd ~/stock
./venv/bin/python - <<'PY'
import pandas as pd
df = pd.read_csv("live_paper_trade_log_exp3.csv")
df["date"] = pd.to_datetime(df["entry_time"]).dt.date
today = df["date"].max()
d = df[df["date"] == today]
print("Date:", today, "| trades:", len(d))
print("Day net P&L: Rs.", round(d["net_pnl"].sum(), 2))
print("Wins:", int((d["net_pnl"] > 0).sum()),
      "| Losses:", int((d["net_pnl"] < 0).sum()))
print("Balance: Rs.", round(d["balance"].iloc[-1], 2))
PY
```

### Per-trade report

Each closed trade also appends a readable block to `<log-csv>_trades.txt`
(for the main ledger: `live_paper_trade_log_exp3_trades.txt`):

```bash
tail -n 45 live_paper_trade_log_exp3_trades.txt
```

It answers, for that trade: why this option was bought (the mother-candle break,
the strike/expiry choice, the body-ratio, ATR, ADX and VIX gates), where the
stop, target and scale levels were, the high/low water, whether the target was
ever touched, the exact reason it was sold (with the level that fired), and the
P&L breakdown. Disable it with `--no-trade-report` or `KITE_TRADE_REPORT=0`.

## 8. Operate

| Task | Command |
|---|---|
| Live logs | `journalctl -u mothercandle.service -f` |
| Per-trade report | `tail -n 45 live_paper_trade_log_exp3_trades.txt` |
| Today's status | `systemctl status mothercandle.service` |
| Stop early | `sudo systemctl stop mothercandle.service` |
| Disable auto-start | `sudo systemctl disable mothercandle.timer` |
| Restart after code change | `sudo systemctl restart mothercandle.service` |
| Update code | `scp` new `.py`, then restart the service |

## 9. Parallel experiments (expB / expC / expD)

`deploy/setup_experiments.sh` runs three arms in parallel, each with its own
unit, timer, CSV and log. expA is retired and must stay disabled.

| arm | stop / target | Rule 7 ADX cap | timer |
|---|---|---|---|
| expB | -20% / +40% | 35 (default) | 09:01 |
| expC | -10% / +30% | 35 (default) | 09:02 |
| expD | -8% / +30% (expC clone, tighter stop) | **45** (`--adx-heavy 45`) | 09:03 |

expD exists to test the ADX 35-45 band: expD minus expC is exactly the trades
admitted by raising the Rule 7 cap. All three arms fill Kite's limit of 3
concurrent WebSockets, so do not start a fourth bot against the same API key.

```bash
bash deploy/setup_experiments.sh on      # write units, enable timers, start if before 15:40
bash deploy/setup_experiments.sh status  # unit/timer state + last startup lines
bash deploy/setup_experiments.sh off     # stop all arms, re-enable the single bot
```

Each `on` run rewrites the units from this script, so edit the script (not the
generated units) to change an arm. The startup banner must show
`ADX > 45 -> PAPER` for expD and `ADX > 35 -> PAPER` for expB/expC.

## Notes and gotchas

- **Daily token**: Zerodha expires access tokens every morning. Run `--login`
  (or `./daily_start.sh`) before each session. There is no official long-lived
  token; automating the login with TOTP/headless browsers violates Zerodha's
  terms — don't. The `mothercandle-tokencheck` timer only *reminds* you; it
  never tries to log in.
- **Do not restart mid-session**: day P&L, the rule-1 halt flag, and open-trade
  state live in memory. Let it run 09:15-15:25 uninterrupted.
- **Holidays**: the timer still starts the bot on NSE holidays; it simply idles.
- **Bar source**: each 15m signal is decided on the exchange's published bar, not
  on the bar this process built from ~1/sec ticks. The bot fetches that bar just
  after the close (max 2.5s, fail-open) and logs `[RECON] ... close X -> Y | body
  A -> B`. The banner line `Bar source:` says which mode is active. `daily.csv`
  carries `reconcile_bars` (applied before the signal) and `reconcile_misses`
  (traded the live bar); a growing miss count means the history API is unhappy.
  Kill switch: `--no-reconcile-before-signal` or `KITE_RECONCILE_BEFORE_SIGNAL=0`.
- **Public IP**: OCI gives an ephemeral public IP that changes after stop/start.
  Reserve one if you want a stable address (free while attached).
- **Always Free**: Oracle may reclaim long-idle instances. A daily market-hours
  job is ample activity.
- **ARM wheels**: all pinned packages ship aarch64 wheels. If pip ever tries to
  build from source, install `build-essential python3-dev`.
- **Disk**: logs grow slowly; rotate with logrotate if you keep it for months.
- **Secrets**: `.env` is git-ignored and `chmod 600`. Never paste it into chat
  or commit it.
