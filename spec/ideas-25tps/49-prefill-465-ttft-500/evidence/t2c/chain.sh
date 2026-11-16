#!/bin/sh
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
NEW=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500/evidence/t2c
EMV="SPLASH_PREFILL_EXPERT_MAJOR=1"
for cfg in "2048 3" "2048 1" "1024 1" "256 1" "64 1"; do
  set -- $cfg
  L=em_${1}x${2}
  python3 -u bench/ident.py $D $L --bin $NEW --scen paste5k --ntok 1 $EMV SPLASH_PREFILL_ARENA_ROWS=$1 SPLASH_PREFILL_GROUP_CHUNKS=$2 SPLASH_DUMP_TOPK=$D/$L.topk > $D/$L.out 2>&1
done
python3 -u bench/ident.py $D base --scen paste5k --ntok 1 SPLASH_DUMP_TOPK=$D/base.topk > $D/base.out 2>&1
echo DONE > $D/DONE
