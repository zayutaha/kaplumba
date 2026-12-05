#!/bin/bash
# Runs every R1 scenario, 3 samples each, one locked batch at a time. Log: data/run_all.log
DIR="$(cd "$(dirname "$0")" && pwd)"
for b in first_turn-0 first_turn-1 first_turn-2 followup-0 followup-1 followup-2 switch-0 switch-1 switch-2 \
         tool_round-0 tool_round-1 tool_round-2 thinking_toggle-0 thinking_toggle-1 thinking_toggle-2 \
         image-0 image-1 image-2 gateway_overhead-1 gateway_overhead-2; do
  echo "=== $b $(date +%H:%M:%S)"
  "$DIR/run_locked.sh" "$b" 2>&1 | cut -c1-600
  echo "rc=$? $b"
done
echo ALLDONE
