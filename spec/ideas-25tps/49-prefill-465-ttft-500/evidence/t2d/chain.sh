#!/bin/sh
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
NEW=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500/evidence/t2d
EMV="SPLASH_PREFILL_EXPERT_MAJOR=1"
run() { # label rows chunks extra...
  L=$1; R=$2; C=$3; shift 3
  python3 -u bench/ident.py $D $L --bin $NEW --scen paste5k --ntok 1 $EMV SPLASH_PREFILL_ARENA_ROWS=$R SPLASH_PREFILL_GROUP_CHUNKS=$C SPLASH_DUMP_TOPK=$D/$L.topk "$@" > $D/$L.out 2>&1
}
run em_256x2 256 2
run em_256x3 256 3
run em_2048x2 2048 2
run em_2048x1_m8 2048 1 SPLASH_PREFILL_MOE_TILE=8
echo DONE > $D/DONE
