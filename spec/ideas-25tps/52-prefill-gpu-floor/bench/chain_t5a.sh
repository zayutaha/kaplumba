#!/bin/bash
# T5a: ABAB x3, A = base EM (1d92fa3), N = carry + staging 480 + live-last (build-c5), X = N + spec 51 CPU split 0.25 (wt-combo build-x).
cd "$(dirname "$0")"
E=../evidence/t5a; mkdir -p $E
W=~/.kaplumba/dev/wt-gpufloor
EM="SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_ARENA_ROWS=2048;SPLASH_PREFILL_GROUP_CHUNKS=3"
NEW="$EM;SPLASH_PREFILL_CARRY_AHEAD=1;SPLASH_PREFILL_STAGING_PLACES=480;SPLASH_PREFILL_LIVE_LAST=1"
for r in 1 2 3; do
  caffeinate -ims python3 -u run.py $E/r$r 1 --scen followup,paste5k,paste8k "A:BIN=$W/build-base/splash;$EM" "N:BIN=$W/build-c5/splash;$NEW" "X:BIN=$HOME/.kaplumba/dev/wt-combo/build-x/splash;$NEW;SPLASH_PREFILL_CPU_SHARE=0.25" >> $E/run.out 2>&1
done
echo DONE > $E/DONE
