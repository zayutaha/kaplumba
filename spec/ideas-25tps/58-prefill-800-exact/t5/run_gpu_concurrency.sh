#!/bin/zsh
# T5 ANE x GPU concurrency runner (microbenchmarks only; never loads the LLM).
# Usage: run_gpu_concurrency.sh <scratch dir with built binaries and models> <evidence/t5 dir>
#   ABAB: GPU alone, ANE alone, GPU alone, concurrent (GPU burst + ANE loop) x2.
# Each GPU burst is about 45 s (sg-peak rounds=120 is ~45 s alone) to stay under the 60 s rule.
# Refuses to start if a splash serve-native process exists (AGENTS.md section 10 / the coordinator's rule).
set -u
S="$1"; EV="$2"
ANE="$S/ane_bench"; GPU="$S/sg-peak-benchmark"; M="$S/t5data/fp16_K2560_N6144.mlpackage"
if pgrep -f '[s]plash serve-native' >/dev/null; then echo "splash serve-native running: abort GPU-loaded runs"; exit 75; fi
stamp() { date '+%H:%M:%S'; }
run_gpu() { echo "[$(stamp)] GPU start $1"; "$GPU" "$2" ; echo "[$(stamp)] GPU end $1"; }
run_ane() { echo "[$(stamp)] ANE start $1"; "$ANE" "$M" --iters "$2" --warm 20; echo "[$(stamp)] ANE end $1"; }

echo "== A1 GPU alone"; run_gpu A1 120
echo "== B1 ANE alone"; run_ane B1 3000
echo "== A2 GPU alone"; run_gpu A2 120
echo "== C1 concurrent"
( run_gpu C1 120 ) &
gp=$!
sleep 4
run_ane C1 3000
wait $gp
echo "== B2 ANE alone"; run_ane B2 3000
echo "== C2 concurrent"
( run_gpu C2 120 ) &
gp=$!
sleep 4
run_ane C2 3000
wait $gp
echo "done"
