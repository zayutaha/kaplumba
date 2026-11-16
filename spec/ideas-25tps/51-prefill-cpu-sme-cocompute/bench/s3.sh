#!/bin/bash
# spec 51: blockwise scratch + idle release build. Identity at share 0.25, then ABAB x2 (off vs 0.25) on followup + paste5k.
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/51-prefill-cpu-sme-cocompute/evidence/s3
mkdir -p $D
BIN=/Users/zayaantaha/.kaplumba/dev/wt-prefill/build/splash
wait_quiet() { while pgrep -f '[s]plash serve-native' >/dev/null; do sleep 15; done; sleep 20; pgrep -f '[s]plash serve-native' >/dev/null && wait_quiet; }
wait_quiet; caffeinate -ims python3 -u bench/ident.py $D cpu25 --bin $BIN SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_CPU_SHARE=0.25 > $D/ident_cpu25.out 2>&1
for r in 1 2; do
  wait_quiet; caffeinate -ims python3 -u bench/run.py $D/B_r$r 1 --scen followup,paste5k "B:BIN=$BIN;SPLASH_PREFILL_EXPERT_MAJOR=1" > $D/B_r$r.out 2>&1
  wait_quiet; caffeinate -ims python3 -u bench/run.py $D/C_r$r 1 --scen followup,paste5k "C:BIN=$BIN;SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_CPU_SHARE=0.25;SPLASH_PREFILL_CPU_LOG=1" > $D/C_r$r.out 2>&1
done
echo DONE > $D/DONE
