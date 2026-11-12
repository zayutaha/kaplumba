#!/bin/zsh
# Smoke (5 prompts + verify) then full 200k collection. Gated: stops if smoke verify fails or disk < 10 GB.
D=/Users/zayaantaha/.kaplumba/scratch/draft-ft/data200k
C=/Users/zayaantaha/.kaplumba/scratch/draft-ft/collect
PY=/Users/zayaantaha/.kaplumba/splash-runtime/.venv/bin/python
LOCK=/private/tmp/claude-501/kaplumba-disk.lock
PC=/Users/zayaantaha/.kaplumba/bin/port-clean
cd $D
free_gb() { df -g / | awk 'NR==2{print $4}'; }
run() { /usr/bin/lockf -k "$LOCK" "$PC" "$PY" "$D/collect200k.py" "$@"; }
echo "[$(date +%T)] free disk GB: $(free_gb)"
[ "$(free_gb)" -ge 10 ] || { echo "ABORT: disk < 10 GB"; exit 2; }
echo "[$(date +%T)] SMOKE start (waits for engine lock if held)"
rm -rf smoke_dump; rm -f smoke_done.jsonl smoke_server.log
run --prompts $D/prompts_collect.jsonl --dump-dir $D/smoke_dump --done-file $D/smoke_done.jsonl \
    --server-log $D/smoke_server.log --max-tokens 1024 --target-tokens 0 --limit-prompts 5 > smoke_run.log 2>&1
echo "smoke collect exit=$?"
$PY -I $D/verify_dump.py --dump-dir $D/smoke_dump --server-log $D/smoke_server.log > smoke_verify.log 2>&1
VE=$?
echo "smoke verify exit=$VE"
grep -q "ALL SANITY CHECKS PASSED" smoke_verify.log && [ $VE -eq 0 ] || { echo "ABORT: smoke verify failed"; tail -20 smoke_verify.log; exit 3; }
echo "[$(date +%T)] FULL start: target 200000 decode tokens"
run --prompts $D/prompts_collect.jsonl --dump-dir $D/dump --done-file $D/done_prompts.jsonl \
    --server-log $D/server.log --max-tokens 1024 --target-tokens 200000 > full_run.log 2>&1
echo "full collect exit=$?"
$PY -I $D/verify_dump.py --dump-dir $D/dump --server-log $D/server.log > full_verify.log 2>&1
echo "full verify exit=$?"
echo "[$(date +%T)] DONE free disk GB: $(free_gb)"
