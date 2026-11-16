#!/bin/bash
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/51-prefill-cpu-sme-cocompute/evidence/m1
BIN=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
P=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/51-prefill-cpu-sme-cocompute/bench/memprobe.py
wait_quiet() { while pgrep -f '[s]plash serve-native' >/dev/null; do sleep 15; done; sleep 20; pgrep -f '[s]plash serve-native' >/dev/null && wait_quiet; }
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
wait_quiet; python3 -u $P $D B BIN=$BIN SPLASH_PREFILL_EXPERT_MAJOR=1 > $D/B.out 2>&1
wait_quiet; python3 -u $P $D C BIN=$BIN SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_CPU_SHARE=0.25 SPLASH_PREFILL_CPU_LOG=1 > $D/C.out 2>&1
echo DONE > $D/DONE
