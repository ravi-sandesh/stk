#!/bin/bash
cd /home/ubuntu/stock || exit 1
{
echo "=== compile ==="
./venv/bin/python -m py_compile live_kite_api_paper_trading.py && echo COMPILE_OK
echo "=== offline suite ==="
./venv/bin/python test_live_bot.py 2>&1 | grep -E "^FAIL|ALL TESTS|FAILED"
echo "=== bot self-test ==="
./venv/bin/python live_kite_api_paper_trading.py --self-test 2>&1 | tail -2
echo "=== services ==="
timeout 10 systemctl is-active mothercandle-expA.service mothercandle-expB.service 2>/dev/null
echo "=== report files ==="
ls -la *_trades.txt 2>/dev/null || echo "none yet (no closed trades)"
echo DONE
} > /tmp/oci_check.out 2>&1
