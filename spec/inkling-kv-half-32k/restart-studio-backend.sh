#!/bin/bash
# Relaunch the Studio Inkling backend exactly as studio-model-manager started it (2026-12-01).
R=/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26
M=/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057
cd /Users/zayaantaha
PYTHONPATH=$R nohup /usr/bin/lockf -k -t 0 /private/tmp/claude-501/kaplumba-disk.lock $R/python/bin/python3 -m server.server $M --model local/inkling-2-mini --port 9321 --binary $R/engine/splash --max-memory 17G --max-context 65536 --kv-format bf16 --verify-rows auto --max-cache-disk 4G --expert-memory 8G --max-concurrent-requests 2 >> /Users/zayaantaha/.kaplumba/studio-backend-restart.log 2>&1 &
echo started $!
