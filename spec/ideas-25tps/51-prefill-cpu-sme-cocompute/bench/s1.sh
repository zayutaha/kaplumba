#!/bin/bash
# spec 51 smoke: paste5k, expert-major build with and without the CPU split (B/C interleaved), then greedy identity of C.
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/51-prefill-cpu-sme-cocompute/evidence/s1
BIN=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
wait_quiet() { while pgrep -f '[s]plash serve-native' >/dev/null; do sleep 15; done; sleep 5; }
for r in 1 2; do
  wait_quiet; caffeinate -ims python3 -u bench/run.py $D/C_r$r 1 --scen paste5k "C:BIN=$BIN;SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_CPU_SHARE=0.3" > $D/C_r$r.out 2>&1
  wait_quiet; caffeinate -ims python3 -u bench/run.py $D/B_r$r 1 --scen paste5k "B:BIN=$BIN;SPLASH_PREFILL_EXPERT_MAJOR=1" > $D/B_r$r.out 2>&1
done
echo DONE > $D/DONE
