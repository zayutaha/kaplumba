#!/bin/bash
# T2a/T2b/T4 identity: greedy 4 prompts + top-k logits dump; base EM vs new; two sabotage binaries. Runs after t2c.
cd "$(dirname "$0")"
while pgrep -f "run.py ../evidence/t2c" >/dev/null; do sleep 20; done
E=$(cd .. && pwd)/evidence/ident-t2; mkdir -p $E
W=~/.kaplumba/dev/wt-gpufloor
EM="SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=2048 SPLASH_PREFILL_GROUP_CHUNKS=3"
NEW="$EM SPLASH_PREFILL_CARRY_AHEAD=1 SPLASH_PREFILL_STAGING_PLACES=480 SPLASH_PREFILL_LIVE_LAST=1"
for arm in "base:$W/build-base/splash:$EM" "new:$W/build-c5/splash:$NEW" "sab_carry:$W/build-sab1/splash:$NEW" "sab_live:$W/build-sab2/splash:$NEW"; do
  IFS=: read -r label bin env <<< "$arm"
  caffeinate -ims python3 -u ident.py $E $label --bin $bin $env SPLASH_DUMP_TOPK=$E/$label.topk.jsonl >> $E/run.out 2>&1
done
