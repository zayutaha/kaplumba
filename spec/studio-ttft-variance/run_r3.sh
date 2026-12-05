#!/bin/bash
# R3 paired tests: effort change, date change, Studio chat-switch purge. Each batch via the shared lock.
cd "$(dirname "$0")"
for b in effort_change-0 effort_change-1 effort_change-2 date_change-0 date_change-1 date_change-2 purge_switch-0 purge_switch-1 purge_switch-2; do
  echo "=== $b $(date +%H:%M:%S)"; ./run_locked.sh "$b" 2>&1 | cut -c1-400
done
touch data/PHASE_R3_DONE
