#!/bin/bash
# spec 51: sabotage identity (CPU columns shifted by one must change output), then ABAB x2: off / share .25 block 1024 / block 512.
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/49-prefill-465-ttft-500
D=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/51-prefill-cpu-sme-cocompute/evidence/s4; mkdir -p $D
W=/Users/zayaantaha/.kaplumba/dev/wt-prefill
EM="SPLASH_PREFILL_EXPERT_MAJOR=1"
wait_quiet() { while pgrep -f '[s]plash serve-native' >/dev/null; do sleep 15; done; sleep 20; pgrep -f '[s]plash serve-native' >/dev/null && wait_quiet; }
wait_quiet; caffeinate -ims python3 -u bench/ident.py $D sab --bin $W/build-cpusab/splash --scen mid,paste5k $EM SPLASH_PREFILL_CPU_SHARE=0.25 > $D/ident_sab.out 2>&1
for r in 1 2; do
  wait_quiet; caffeinate -ims python3 -u bench/run.py $D/B_r$r 1 --scen paste5k,paste8k "B:BIN=$W/build-cpu1024/splash;$EM" > $D/B_r$r.out 2>&1
  wait_quiet; caffeinate -ims python3 -u bench/run.py $D/C_r$r 1 --scen paste5k,paste8k "C:BIN=$W/build-cpu1024/splash;$EM;SPLASH_PREFILL_CPU_SHARE=0.25" > $D/C_r$r.out 2>&1
  wait_quiet; caffeinate -ims python3 -u bench/run.py $D/H_r$r 1 --scen paste5k,paste8k "H:BIN=$W/build-cpu512/splash;$EM;SPLASH_PREFILL_CPU_SHARE=0.25" > $D/H_r$r.out 2>&1
done
echo DONE > $D/DONE
