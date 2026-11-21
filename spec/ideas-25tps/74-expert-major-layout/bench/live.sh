#!/bin/sh
# spec 74 T0 / T5: live measurement at the STANDING 10.7 GB config on whatever layout is on disk now.
# usage: sh live.sh <label>   (label = gate0 | after | gate0b ...)
# Runs: BASE x3 sampled tg4, GREEDY x1 tg4 (text = identity reference), TRACE x1 (SSD rate via ssd_split.py).
# One model process at a time, via the GPU runner. Run only on an idle box (no keepers, no repack, no SSD bench).
set -e
R=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps
OUT=$R/74-expert-major-layout/evidence/$1
mkdir -p $OUT/base $OUT/greedy $OUT/trace
cd /Users/zayaantaha/coding/kaplumba
CFG="EXPM=4950M;SPLASH_EXPERT_ISOLATE_BLOCKS=0"
python3 $R/bench_common/gpujob.py 74-$1-base --timeout 5400 -- python3 -u $R/69-ten-gb-no-loss/bench/run69.py $OUT/base 3 --scen tg4 "BASE:$CFG"
python3 $R/bench_common/gpujob.py 74-$1-greedy --timeout 3600 -- python3 -u $R/69-ten-gb-no-loss/bench/run69.py $OUT/greedy 1 --scen tg4 --greedy "GREEDY:$CFG"
python3 $R/bench_common/gpujob.py 74-$1-trace --timeout 3600 -- python3 -u $R/69-ten-gb-no-loss/bench/run69.py $OUT/trace 1 --scen tg4 \
  "TRACE:$CFG;SPLASH_EXPERT_SLOT_TRACE=$OUT/trace/trace.slots.jsonl;SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES=629145600"
for f in $(find $OUT -name server.log); do sh $R/72-sixteen-live-tests/assert_config.sh $f; done
python3 -I $R/73-decode-2x-verified/bench/ssd_split.py $OUT/trace/trace.slots.jsonl > $OUT/trace/split.txt
grep -h 'packed experts' $OUT/base/*/server.log | head -1
echo LIVE-DONE $1
