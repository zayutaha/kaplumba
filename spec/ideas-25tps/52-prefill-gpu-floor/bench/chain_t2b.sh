#!/bin/bash
# t2b: carry + lent staging growth (SPLASH_PREFILL_STAGING_PLACES), after t2a ends
cd "$(dirname "$0")"
while pgrep -f "run.py ../evidence/t2a" >/dev/null; do sleep 20; done
E=../evidence/t2b; mkdir -p $E
C=~/.kaplumba/dev/wt-gpufloor/build-c2/splash
EM="SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_ARENA_ROWS=2048;SPLASH_PREFILL_GROUP_CHUNKS=3;SPLASH_EXPERT_GROW_LOG=1;SPLASH_PREFILL_CARRY_AHEAD=1"
caffeinate -ims python3 -u run.py $E 1 --scen paste5k "P160:BIN=$C;$EM;SPLASH_PREFILL_STAGING_PLACES=160" "P320:BIN=$C;$EM;SPLASH_PREFILL_STAGING_PLACES=320" "P480:BIN=$C;$EM;SPLASH_PREFILL_STAGING_PLACES=480" > $E/run.out 2>&1
