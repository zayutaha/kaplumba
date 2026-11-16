#!/bin/bash
# spec 51: greedy identity (CPU split 0.3 vs off, same build), then paste5k with the CPU log at shares 0.3 / 0.4 / 0.2.
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/51-prefill-cpu-sme-cocompute/evidence/s2
mkdir -p $D
BIN=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
wait_quiet() { while pgrep -f '[s]plash serve-native' >/dev/null; do sleep 15; done; sleep 5; }
wait_quiet; caffeinate -ims python3 -u bench/ident.py $D cpu30 --bin $BIN SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_CPU_SHARE=0.3 > $D/ident_cpu30.out 2>&1
wait_quiet; caffeinate -ims python3 -u bench/ident.py $D off --bin $BIN SPLASH_PREFILL_EXPERT_MAJOR=1 > $D/ident_off.out 2>&1
for sh in 0.3 0.4 0.2; do
  wait_quiet; caffeinate -ims python3 -u bench/run.py $D/C$sh 1 --scen paste5k "C:BIN=$BIN;SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_CPU_SHARE=$sh;SPLASH_PREFILL_CPU_LOG=1" > $D/C$sh.out 2>&1
done
echo DONE > $D/DONE
