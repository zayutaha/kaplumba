#!/bin/bash
# Re-run the R1 batches that failed with a KeyError (batch keys are tool-N and think-N). Sentinel: data/PHASE_FIX_DONE
cd "$(dirname "$0")"
for b in tool-0 tool-1 tool-2 think-0 think-1 think-2; do echo "=== $b $(date +%H:%M:%S)"; ./run_locked.sh "$b" 2>&1 | cut -c1-400; done
touch data/PHASE_FIX_DONE
