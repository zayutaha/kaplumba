#!/bin/sh
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
NEW=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500/evidence/t2e
run() { L=$1; R=$2; C=$3; shift 3
  python3 -u bench/ident.py $D $L --bin $NEW --scen mid --ntok 1 SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=$R SPLASH_PREFILL_GROUP_CHUNKS=$C SPLASH_DUMP_TOPK=$D/$L.topk "$@" > $D/$L.out 2>&1; }
run mid_256x1 256 1
run mid_256x2 256 2
run mid_256x2_perchunk 256 2 SPLASH_PREFILL_EM_PER_CHUNK=1
echo DONE > $D/DONE
