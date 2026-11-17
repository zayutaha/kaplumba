#!/bin/bash
# T17: one locked sequence over all ceiling modes (each mode is a separate process, so each runs < 60 s).
# usage: run_ceiling.sh <binary> <out-log> [rounds] [iters]
# Run as: python3 spec/ideas-25tps/bench_common/gpujob.py t17 -- <this script> <binary> <log> 5 4000
# The sequence is repeated from the outside (A B A B ...) by calling the gpujob wrapper once per repetition.
BIN=$1; LOG=$2; R=${3:-5}; IT=${4:-4000}
MODES="f32 f32x4 f16 f16x4 i32 i16 sg sgh mix_f32_f16x4 mix_f32_i32 mix_f16x4_i32 mix_sg_f32 mix_sg_f16x4 mix_sg_i32"
echo "# $(date '+%H:%M:%S') binary=$BIN rounds=$R iters=$IT" >> "$LOG"
for m in $MODES; do "$BIN" "$m" "$R" "$IT" >> "$LOG" 2>&1; done
