#!/bin/bash
# spec 53 T2: quality sweep k = 10 (off) / 9 / 8 / 7 / 6, greedy, 8 long prompts, top-5 logits.
cd "$(dirname "$0")"
E=$(cd .. && pwd)/evidence/q1; mkdir -p $E
BIN=$HOME/.kaplumba/dev/wt-topk/build-k/splash
ENV="SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=2048 SPLASH_PREFILL_GROUP_CHUNKS=3 SPLASH_PREFILL_CARRY_AHEAD=1 SPLASH_PREFILL_LIVE_LAST=1 SPLASH_PREFILL_STAGING_PLACES=320"
for k in 10 9 8 7 6; do
  X=""; [ $k != 10 ] && X="SPLASH_PREFILL_EXPERTS=$k"
  caffeinate -ims python3 -u quality.py $E k$k --bin $BIN $ENV $X SPLASH_DUMP_TOPK=$E/k$k.topk.jsonl >> $E/run.out 2>&1
done
echo DONE > $E/DONE
