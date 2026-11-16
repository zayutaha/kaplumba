#!/bin/sh
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
NEW=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
python3 -u bench/ident.py evidence/t2 base_small --scen short,chat4,mid > evidence/t2/base_small.out 2>&1
python3 -u bench/ident.py evidence/t2 em64_small --bin $NEW --scen short,chat4,mid SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=64 SPLASH_PREFILL_GROUP_CHUNKS=1 > evidence/t2/em64_small.out 2>&1
echo CHAIN1_DONE > evidence/t2/CHAIN1_DONE
