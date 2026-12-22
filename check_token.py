#!/usr/bin/env python3
"""Kite access-token freshness check with an ntfy reminder.

Kite Connect access tokens expire daily (they stop working in the early hours of
the next day), and refreshing one needs an interactive browser login. That part
cannot be automated without breaking Zerodha's terms, so this script automates
the *reminder* instead:

  * read KITE_ACCESS_TOKEN from .env,
  * call a lightweight authenticated endpoint (kite.profile()),
  * push an ntfy alert to the phone when the token is missing or expired,
  * stay silent when it is valid.

A systemd timer runs it on weekday mornings before the 09:00 bot start, so a
stale token produces an actionable ping instead of a silently dead bot.

Exit codes
  0  token valid
  1  token missing / expired / invalid (an alert was attempted)
  2  could not verify (network or kiteconnect problem) - not treated as expired

Usage
  python check_token.py                # validate; alert only if stale
  python check_token.py --dry-run      # print the verdict; send nothing
  python check_token.py --always       # also send an OK heartbeat
  python check_token.py --self-test    # offline checks, no network
"""
import argparse
import json
import os
import sys
import tempfile
import time
import urllib.request
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

DEFAULT_TOPIC = "MOTHERCANDLE_RAVI"
ALERT_STATE = os.path.join(tempfile.gettempdir(), "mothercandle_token_alert.json")

# Reuse the bot's .env loader so this check and the bot always agree on which
# file and which precedence rules apply. Importing is safe: main() is guarded.
try:
    import live_kite_api_paper_trading as bot
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - only when the venv is broken
    bot = None
    _IMPORT_ERROR = exc


def resolve_topic() -> str:
    """ntfy topic, honouring .env exactly like the trading bot does."""
    if bot is not None:
        try:
            bot.load_dotenv()
        except Exception:
            pass
    return (os.environ.get("KITE_NTFY_TOPIC") or DEFAULT_TOPIC).strip() or DEFAULT_TOPIC


def classify_exception(exc: BaseException) -> str:
    """Map an API exception to 'stale' (auth) or 'unknown' (retryable).

    Only an authentication failure should wake the user up. A network blip at
    08:20 must not be reported as an expired token, because the token may be
    perfectly fine and the phone alert would be wrong.

    This delegates to the bot's own classifier so the 08:20 check and the 09:00
    bot can never disagree about the same Kite error (they used to carry two
    different marker lists, and already drifted on 403/"api key").
    """
    if bot is not None and hasattr(bot, "_is_auth_failure"):
        try:
            return "stale" if bot._is_auth_failure(exc) else "unknown"
        except Exception:                        # pragma: no cover - defensive
            pass
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if any(m in name for m in ("token", "permission", "auth")):
        return "stale"
    auth_markers = ("invalid access token", "token expired", "tokenexception",
                    "invalid api key", "api key", "permission denied",
                    "forbidden", "unauthorised", "unauthorized")
    if any(m in text for m in auth_markers):
        return "stale"
    return "unknown"


def check_token() -> tuple[str, str]:
    """Return (status, detail) with status in {'valid', 'stale', 'unknown'}."""
    if bot is None:
        return "unknown", f"cannot import the bot module: {_IMPORT_ERROR}"

    try:
        bot.load_dotenv()
    except Exception as exc:
        return "unknown", f"could not read .env: {exc}"

    api_key = (os.environ.get("KITE_API_KEY") or "").strip()
    access_token = (os.environ.get("KITE_ACCESS_TOKEN") or "").strip()
    if not api_key:
        return "stale", "KITE_API_KEY is missing from .env"
    if not access_token:
        return "stale", "KITE_ACCESS_TOKEN is empty in .env"

    try:
        from kiteconnect import KiteConnect
    except Exception as exc:
        return "unknown", f"kiteconnect is not installed: {exc}"

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    try:
        profile = kite.profile()
    except Exception as exc:
        return classify_exception(exc), f"{type(exc).__name__}: {exc}"

    user_id = str(profile.get("user_id") or "?").strip()
    user_name = str(profile.get("user_name") or "").strip()
    return "valid", f"{user_id} {user_name}".strip()


def send_ntfy(message: str, title: str, topic_name: str,
              priority: str = "high", tags: str = "warning",
              dry_run: bool = False) -> bool:
    """POST a plain-text message to ntfy, matching the bot's own notifier."""
    if dry_run:
        print(f"[dry-run] ntfy -> {topic_name} | {title} | {message}")
        return True
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic_name}",
            data=message.encode("utf-8"),
            method="POST",
            headers={"Content-Type": "text/plain; charset=utf-8",
                     "Title": title,
                     "Priority": priority,
                     "Tags": tags},
        )
        with urllib.request.urlopen(req, timeout=8):
            pass
        return True
    except Exception as exc:
        print(f"WARN: ntfy send failed: {exc}", file=sys.stderr)
        return False


def _recent_alert(minutes: float) -> bool:
    """True if a stale-token alert was already sent within `minutes`."""
    try:
        with open(ALERT_STATE, "r", encoding="utf-8") as fh:
            ts = float(json.load(fh).get("ts", 0))
    except Exception:
        return False
    return (time.time() - ts) < minutes * 60


def _mark_alert() -> None:
    try:
        with open(ALERT_STATE, "w", encoding="utf-8") as fh:
            json.dump({"ts": time.time(),
                       "at": datetime.now().isoformat(timespec="seconds")}, fh)
    except Exception:
        pass


def self_test() -> int:
    """Offline checks: exception mapping, dedupe marker, dry-run notifier."""
    fails: list[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"{'PASS' if cond else 'FAIL'} | {name}")
        if not cond:
            fails.append(name)

    class TokenException(Exception):
        pass

    class NetworkException(Exception):
        pass

    class GeneralException(Exception):
        pass

    check("TokenException -> stale",
          classify_exception(TokenException("Invalid access token")) == "stale")
    check("NetworkException -> unknown",
          classify_exception(NetworkException("Connection aborted")) == "unknown")
    check("'Invalid access token' text -> stale",
          classify_exception(GeneralException("Invalid access token")) == "stale")
    check("'token expired' text -> stale",
          classify_exception(GeneralException("token expired")) == "stale")
    check("unrelated API error -> unknown",
          classify_exception(GeneralException("rate limit exceeded")) == "unknown")
    check("timeout is unknown (not a dead token)",
          classify_exception(TimeoutError("timed out")) == "unknown")
    check("OSError is unknown (not a dead token)",
          classify_exception(OSError("Network is unreachable")) == "unknown")

    global ALERT_STATE
    saved = ALERT_STATE
    ALERT_STATE = os.path.join(tempfile.gettempdir(), "token_alert_selftest.json")
    try:
        if os.path.exists(ALERT_STATE):
            os.remove(ALERT_STATE)
        check("no marker -> not recent", _recent_alert(10) is False)
        _mark_alert()
        check("marker written -> recent", _recent_alert(10) is True)
        check("marker -> not recent at 0 min", _recent_alert(0) is False)
    finally:
        if os.path.exists(ALERT_STATE):
            os.remove(ALERT_STATE)
        ALERT_STATE = saved

    check("dry-run notifier succeeds without network",
          send_ntfy("x", "t", "topic", dry_run=True) is True)

    print("ALL SELF-TESTS PASSED" if not fails else f"FAILED: {fails}")
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Check the Kite access token and alert via ntfy when stale.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the verdict, send nothing")
    ap.add_argument("--always", action="store_true",
                    help="also send an OK ping when the token is valid")
    ap.add_argument("--topic", default=None, help="override the ntfy topic")
    ap.add_argument("--min-interval", type=float, default=10.0,
                    help="minutes before repeating a stale alert (default 10)")
    ap.add_argument("--self-test", action="store_true",
                    help="run offline checks and exit")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    topic_name = (args.topic or resolve_topic()).strip() or DEFAULT_TOPIC
    status, detail = check_token()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if status == "valid":
        print(f"[{stamp}] token VALID | {detail}")
        if args.always:
            send_ntfy(f"Kite token OK ({detail}). Bots can start at 09:00.",
                      "Mother Candle: token OK", topic_name,
                      priority="default", tags="white_check_mark",
                      dry_run=args.dry_run)
        return 0

    if status == "stale":
        print(f"[{stamp}] token STALE | {detail}")
        if _recent_alert(args.min_interval):
            print(f"  (alert sent < {args.min_interval:.0f} min ago; "
                  "suppressing duplicate)")
            return 1
        message = ("Kite access token is missing or EXPIRED.\n"
                   "On OCI run: ./daily_start.sh (before 09:15 IST).\n"
                   "Bots cannot trade until the token is refreshed.")
        sent = send_ntfy(message, "Mother Candle: Kite token EXPIRED",
                         topic_name, dry_run=args.dry_run)
        if sent and not args.dry_run:
            _mark_alert()
        return 1

    print(f"[{stamp}] token UNKNOWN | {detail}")
    print("  Could not verify the token; not sending an 'expired' alert.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
