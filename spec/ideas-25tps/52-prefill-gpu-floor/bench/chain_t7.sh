#!/bin/bash
# T7: GPU blit for the arena resize (SPLASH_RESIZE_GPU_COPY=1) vs CPU copy, same build x3 (no CPU split). Identity, then x2 interleaved.
cd "$(dirname "$0")"
while [ ! -f ../../53-prefill-fewer-experts/evidence/q1/DONE ]; do sleep 30; done
E=../evidence/t7; mkdir -p $E; EA=$(cd .. && pwd)/evidence/t7
X3=$HOME/.kaplumba/dev/wt-combo/build-x3/splash
N="SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_ARENA_ROWS=2048;SPLASH_PREFILL_GROUP_CHUNKS=3;SPLASH_PREFILL_CARRY_AHEAD=1;SPLASH_PREFILL_LIVE_LAST=1;SPLASH_PREFILL_STAGING_PLACES=320;SPLASH_EXPERT_GROW_LOG=1"
caffeinate -ims python3 -u ident.py $EA gpucopy --bin $X3 ${N//;/ } SPLASH_RESIZE_GPU_COPY=1 >> $E/run.out 2>&1
for r in 1 2; do
  caffeinate -ims python3 -u run.py $E/r$r 1 --scen followup,paste5k,paste8k "CPUCOPY:BIN=$X3;$N" "GPUCOPY:BIN=$X3;$N;SPLASH_RESIZE_GPU_COPY=1" >> $E/run.out 2>&1
done
echo DONE > $E/DONE
