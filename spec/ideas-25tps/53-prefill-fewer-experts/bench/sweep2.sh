#!/bin/bash
# spec 53 T2b: weight-threshold dropping (SPLASH_PREFILL_EXPERT_MIN_WEIGHT), build-w; w0 = env off (must equal q1 k10).
cd "$(dirname "$0")"
E=$(cd .. && pwd)/evidence/q2; mkdir -p $E
BIN=$HOME/.kaplumba/dev/wt-topk/build-w/splash
ENV="SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=2048 SPLASH_PREFILL_GROUP_CHUNKS=3 SPLASH_PREFILL_CARRY_AHEAD=1 SPLASH_PREFILL_LIVE_LAST=1 SPLASH_PREFILL_STAGING_PLACES=320"
caffeinate -ims python3 -u quality.py $E k10 --bin $BIN $ENV SPLASH_DUMP_TOPK=$E/k10.topk.jsonl >> $E/run.out 2>&1
for w in 0.005 0.01 0.02; do
  caffeinate -ims python3 -u quality.py $E w$w --bin $BIN $ENV SPLASH_PREFILL_EXPERT_MIN_WEIGHT=$w SPLASH_DUMP_TOPK=$E/w$w.topk.jsonl >> $E/run.out 2>&1
done
echo DONE > $E/DONE
