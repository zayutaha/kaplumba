#!/bin/bash
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/51-prefill-cpu-sme-cocompute/evidence/m2
BIN=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
P=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/51-prefill-cpu-sme-cocompute/bench/memprobe.py
wait_quiet() { while pgrep -f '[s]plash serve-native' >/dev/null; do sleep 15; done; sleep 20; pgrep -f '[s]plash serve-native' >/dev/null && wait_quiet; }
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
wait_quiet; python3 -u $P $D B BIN=$BIN SPLASH_PREFILL_EXPERT_MAJOR=1 > $D/B.out 2>&1
wait_quiet; python3 -u $P $D C BIN=$BIN SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_CPU_SHARE=0.25 SPLASH_PREFILL_CPU_LOG=1 > $D/C.out 2>&1
echo DONE > $D/DONE
# then the peak/steady footprint via run.py, B/C
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
wait_quiet; caffeinate -ims python3 -u bench/run.py $D/C_r1 1 --scen paste5k "C:BIN=$BIN;SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_CPU_SHARE=0.25;SPLASH_PREFILL_CPU_LOG=1" > $D/C_r1.out 2>&1
wait_quiet; caffeinate -ims python3 -u bench/run.py $D/B_r1 1 --scen paste5k "B:BIN=$BIN;SPLASH_PREFILL_EXPERT_MAJOR=1" > $D/B_r1.out 2>&1
echo DONE2 > $D/DONE2
