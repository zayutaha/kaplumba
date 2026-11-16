#!/bin/bash
# T5b: memory-neutral staging size (320 vs 480) + repro of the X freeze with the CPU split log. x2 interleaved.
cd "$(dirname "$0")"
E=../evidence/t5b; mkdir -p $E
W=~/.kaplumba/dev/wt-gpufloor
EM="SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_ARENA_ROWS=2048;SPLASH_PREFILL_GROUP_CHUNKS=3"
N="$EM;SPLASH_PREFILL_CARRY_AHEAD=1;SPLASH_PREFILL_LIVE_LAST=1;SPLASH_EXPERT_GROW_LOG=1"
for r in 1 2; do
  caffeinate -ims python3 -u run.py $E/r$r 1 --scen paste5k,paste8k "N320:BIN=$W/build-c5/splash;$N;SPLASH_PREFILL_STAGING_PLACES=320" "N480:BIN=$W/build-c5/splash;$N;SPLASH_PREFILL_STAGING_PLACES=480" "XL:BIN=$HOME/.kaplumba/dev/wt-combo/build-x/splash;$N;SPLASH_PREFILL_STAGING_PLACES=320;SPLASH_PREFILL_CPU_SHARE=0.25;SPLASH_PREFILL_CPU_LOG=1" >> $E/run.out 2>&1
done
echo DONE > $E/DONE
