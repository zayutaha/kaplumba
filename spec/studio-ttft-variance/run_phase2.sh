#!/bin/bash
# Phase 2 (after run_all.sh): paired tests for R3, then R5 (LAN) and R6 (image). Log: data/phase2.log
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
for b in effort_change-0 effort_change-1 effort_change-2 date_change-0 date_change-1 date_change-2 purge_switch-0 purge_switch-1 purge_switch-2; do
  echo "=== $b $(date +%H:%M:%S)"; ./run_locked.sh "$b" 2>&1 | cut -c1-600; echo "rc=$? $b"
done
echo "=== lan $(date +%H:%M:%S)"; N=3 ./run_locked_cmd.sh lan 2>&1 | cut -c1-700
for n in 1 2 3; do
  P=$(ls ~/Downloads/IMG_8663.JPG ~/Downloads/IMG_6896.JPG ~/Downloads/IMG_8111.JPG | sed -n "${n}p")
  echo "=== image $n $(date +%H:%M:%S)"; ./run_locked_cmd.sh image "$P" "$n" 2>&1 | cut -c1-700
done
echo PHASE2DONE
