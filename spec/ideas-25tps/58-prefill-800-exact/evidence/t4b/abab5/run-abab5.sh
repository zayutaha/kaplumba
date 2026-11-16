#!/bin/bash
# ABAB x5 paired gate: REF = build-t4a (accepted 5a40b27), NEW = build-t4b (indexer 16-row tile)
export _ZO_DOCTOR=0
E=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/t4b/abab5
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact
W=/Users/zayaantaha/.kaplumba/dev/wt-58
for r in 1 2 3 4 5; do
  python3 -u bench/run.py $E/r$r 1 --scen followup,paste5k,paste8k "REF:BIN=$W/build-t4a/splash" "NEW:BIN=$W/build-t4b/splash" > $E/abab-r$r.log 2>&1
  echo "round $r exit $?" >> $E/progress.log
done
echo ALL_DONE >> $E/progress.log
