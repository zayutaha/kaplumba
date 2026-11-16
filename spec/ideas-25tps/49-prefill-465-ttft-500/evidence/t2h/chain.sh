#!/bin/sh
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
NEW=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500/evidence/t2h
python3 -u bench/ident.py $D em2048x3 --bin $NEW SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=2048 SPLASH_PREFILL_GROUP_CHUNKS=3 SPLASH_DUMP_TOPK=$D/em2048x3.topk > $D/em.out 2>&1
python3 -u bench/ident.py $D base SPLASH_DUMP_TOPK=$D/base.topk > $D/base.out 2>&1
echo DONE > $D/DONE
