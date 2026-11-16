#!/bin/sh
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
NEW=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
python3 -u bench/ident.py evidence/t2b em2048x3 --bin $NEW SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=2048 SPLASH_PREFILL_GROUP_CHUNKS=3 > evidence/t2b/em.out 2>&1
python3 -u bench/ident.py evidence/t2b base > evidence/t2b/base.out 2>&1
echo DONE > evidence/t2b/DONE
