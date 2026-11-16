#!/bin/bash
# T5c (after t5b): X2 = combo with CPU scratch lent + freed at restoreLentSlots (no timer). Identity, then ABAB x3 vs N320.
cd "$(dirname "$0")"
while [ ! -f ../evidence/t5b/DONE ]; do sleep 20; done
E=../evidence/t5c; mkdir -p $E; EA=$(cd .. && pwd)/evidence/t5c
W=~/.kaplumba/dev/wt-gpufloor; X2=$HOME/.kaplumba/dev/wt-combo/build-x2/splash
EM="SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_ARENA_ROWS=2048;SPLASH_PREFILL_GROUP_CHUNKS=3"
N="$EM;SPLASH_PREFILL_CARRY_AHEAD=1;SPLASH_PREFILL_LIVE_LAST=1;SPLASH_PREFILL_STAGING_PLACES=320"
caffeinate -ims python3 -u ident.py $EA x2 --bin $X2 ${N//;/ } SPLASH_PREFILL_CPU_SHARE=0.25 SPLASH_PREFILL_CPU_LOG=1 >> $E/run.out 2>&1
for r in 1 2 3; do
  caffeinate -ims python3 -u run.py $E/r$r 1 --scen followup,paste5k,paste8k "N320:BIN=$W/build-c5/splash;$N" "X2:BIN=$X2;$N;SPLASH_PREFILL_CPU_SHARE=0.25;SPLASH_PREFILL_CPU_LOG=1" >> $E/run.out 2>&1
done
echo DONE > $E/DONE
