#!/bin/sh
# ABAB x3: A = base (39b4c0e build), B = expert-major (build-em). Base pastes only in rep 1 (each takes 9-14 min).
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
D=evidence/t7
BASE=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build-base/splash
EM=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build-em/splash
for r in 1 2 3; do
  if [ $r = 1 ]; then BS=followup,paste5k,tg4; else BS=followup,tg4; fi
  python3 -u bench/run.py $D/base_r$r 1 --scen $BS "A:BIN=$BASE" > $D/base_r$r.out 2>&1
  python3 -u bench/run.py $D/em_r$r 1 --scen followup,paste5k,paste8k,tg4 "B:BIN=$EM;SPLASH_PREFILL_EXPERT_MAJOR=1" > $D/em_r$r.out 2>&1
done
echo DONE > $D/DONE
