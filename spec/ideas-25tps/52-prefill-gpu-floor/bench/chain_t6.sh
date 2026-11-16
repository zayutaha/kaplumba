#!/bin/bash
# T6 (after t5c): in-situ op trace of the current best (carry + staging 320 + live-last + CPU 0.25), paste5k.
cd "$(dirname "$0")"
while [ ! -f ../evidence/t5c/DONE ]; do sleep 20; done
E=../evidence/t6; mkdir -p $E; EA=$(cd .. && pwd)/evidence/t6
EM="SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_ARENA_ROWS=2048;SPLASH_PREFILL_GROUP_CHUNKS=3"
N="$EM;SPLASH_PREFILL_CARRY_AHEAD=1;SPLASH_PREFILL_LIVE_LAST=1;SPLASH_PREFILL_STAGING_PLACES=320;SPLASH_EXPERT_GROW_LOG=1"
caffeinate -ims python3 -u run.py $E 1 --scen paste5k "PROF:BIN=$HOME/.kaplumba/dev/wt-combo/build-prof2/splash;$N;SPLASH_PREFILL_CPU_SHARE=0.25;SPLASH_PREFILL_CPU_LOG=1;SPLASH_GPU_OP_TIMES=1;SPLASH_GPU_OP_TRACE=$EA/trace.txt" > $E/run.out 2>&1
python3 trace_agg.py $EA/trace.txt > $E/trace_agg.txt 2>&1
echo DONE > $E/DONE
