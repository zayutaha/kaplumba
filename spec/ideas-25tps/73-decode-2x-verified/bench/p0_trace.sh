#!/bin/sh
# spec 73 P0: one live traced decode run at the STANDING 10.7 GB config, plus an untraced BASE arm on the same binary.
# Run ONLY when no hy4 keeper holds memory (W1->W1b gap). One model process, via the GPU runner.
set -e
R=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps
OUT=$R/73-decode-2x-verified/evidence/p0
mkdir -p $OUT
cd /Users/zayaantaha/coding/kaplumba
python3 $R/bench_common/gpujob.py 73-p0-trace --timeout 3600 -- python3 -u $R/69-ten-gb-no-loss/bench/run69.py $OUT 1 --scen tg4 \
  "BASE:EXPM=4950M;SPLASH_EXPERT_ISOLATE_BLOCKS=0" \
  "TRACE:EXPM=4950M;SPLASH_EXPERT_ISOLATE_BLOCKS=0;SPLASH_EXPERT_SLOT_TRACE=$OUT/trace.slots.jsonl;SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES=629145600"
for a in BASE_1 TRACE_1; do sh $R/72-sixteen-live-tests/assert_config.sh $OUT/$a/server.log; done
python3 -I $R/73-decode-2x-verified/bench/ssd_duty.py $OUT/trace.slots.jsonl --phase decode --json $OUT/duty.json
