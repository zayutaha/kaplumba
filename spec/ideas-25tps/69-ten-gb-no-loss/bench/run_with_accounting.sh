#!/bin/zsh
# Run an A/B through gpujob while sampling full-system memory accounting.
# Usage: run_with_accounting.sh <log> <gpujob args...>
set -u
LOG=$1; shift
: > "$LOG"
(
  python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py "$@" 2>&1
) &
JOB=$!
while kill -0 "$JOB" 2>/dev/null; do
  printf '%s  ' "$(date +%H:%M:%S)" >> "$LOG"
  top -l 1 -n 0 | grep PhysMem | tr -s ' ' >> "$LOG"
  printf '  ' >> "$LOG"
  vm_stat | grep -E 'Pages wired down|File-backed pages|Pages free' | tr -s ' ' >> "$LOG"
  printf '  ' >> "$LOG"
  sysctl -n vm.swapusage >> "$LOG"
  sleep 8
done
wait "$JOB"
echo "JOB_DONE rc=$?" >> "$LOG"
