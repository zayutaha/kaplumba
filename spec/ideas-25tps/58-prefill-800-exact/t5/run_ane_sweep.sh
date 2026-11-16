#!/bin/zsh
# T5 ANE placement + timing sweep (microbenchmarks only, never loads the LLM). ANE alone; GPU bursts are in
# run_gpu_concurrency.sh. Usage: run_ane_sweep.sh <scratch dir with ane_bench and t5data/t5var/t5qa/t5probe2/t5mag>
set -u
S="$1"; AB="$S/ane_bench"
cd "$S"
for m in t5data/fp16_K2560_N6144 t5data/fp16_K6144_N2560 t5data/fp16_K10240_N320 \
         t5data/q8blk_K2560_N6144 t5data/q8blk_K6144_N2560 t5data/q8blk_K10240_N320 \
         t5var/conv_fp16_K2560_N6144 t5var/conv_fp16_K6144_N2560 t5var/conv_fp16_K10240_N320 \
         t5var/conv_q8blk_K2560_N6144 t5var/conv_q8blk_K6144_N2560 t5var/conv_q8blk_K10240_N320 \
         t5qa/qa_rowblk t5qa/qa_affine t5qa/blk32 t5qa/blk64 t5qa/blk128 t5qa/blk256 t5qa/blk512 t5qa/blk2560; do
  echo "== $m"
  "$AB" $m.mlpackage --iters 15 --warm 5 2>&1 | grep -E 'model|placement|timing|rror'
done
