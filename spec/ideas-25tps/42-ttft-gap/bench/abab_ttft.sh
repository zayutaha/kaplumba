#!/bin/sh
# usage: abab_ttft.sh <outdir> <n>; arms: base (prod stack binary) / new (wt-ttft binary, SPLASH_PREFILL_SLOT_MARGIN=8)
out=$1; n=$2; D=$(dirname $0)
for i in $(seq 1 $n); do
  python3 -u $D/ttft.py $out/base_$i 18991 60,130,500 1 > $out/base_$i.out 2>&1
  python3 -u $D/ttft.py $out/new_$i 18991 60,130,500 1 --bin /Users/zayaantaha/.kaplumba/dev/wt-ttft/build/splash SPLASH_PREFILL_SLOT_MARGIN=8 > $out/new_$i.out 2>&1
done
echo ABAB_DONE > $out/DONE
