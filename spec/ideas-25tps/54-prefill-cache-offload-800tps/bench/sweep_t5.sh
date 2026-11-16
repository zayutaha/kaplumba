#!/bin/bash
# spec 54: Task 5 & 6 ABAB speed and decode benchmark
set -e
cd "$(dirname "$0")"
E=../evidence/t5_sweep
mkdir -p "$E"
X3=$HOME/.kaplumba/dev/wt-gpufloor/build/splash
COMMON="SPLASH_PREFILL_EXPERT_MAJOR=1;SPLASH_PREFILL_ARENA_ROWS=2048;SPLASH_PREFILL_GROUP_CHUNKS=3;SPLASH_PREFILL_CARRY_AHEAD=1;SPLASH_PREFILL_LIVE_LAST=1;SPLASH_PREFILL_STAGING_PLACES=320;SPLASH_EXPERT_GROW_LOG=1"
ARM1="BASE_CPUCOPY:BIN=$X3;$COMMON"
ARM2="GPUCOPY_MOELIST2:BIN=$X3;$COMMON;SPLASH_RESIZE_GPU_COPY=1;SPLASH_PREFILL_MOE_LIST=2"

for r in 1 2; do
  caffeinate -ims python3 -u ../../52-prefill-gpu-floor/bench/run.py "$E/r$r" 1 --scen followup,paste5k,paste8k "$ARM1" "$ARM2" >> "$E/run.out" 2>&1
done
echo DONE > "$E/DONE"
