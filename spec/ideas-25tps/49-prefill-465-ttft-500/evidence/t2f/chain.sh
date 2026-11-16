#!/bin/sh
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
NEW=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500/evidence/t2f
run() { L=$1; R=$2; C=$3; shift 3
  python3 -u bench/ident.py $D $L --bin $NEW --scen paste5k --ntok 1 SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=$R SPLASH_PREFILL_GROUP_CHUNKS=$C SPLASH_DUMP_TOPK=$D/$L.topk SPLASH_LOG_ALLOCS=20 "$@" > $D/$L.out 2>&1; }
run em_2048x3 2048 3
run em_256x2 256 2
echo DONE > $D/DONE
