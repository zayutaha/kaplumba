#!/bin/bash
# ABAB x5 paired gate: REF = build-t2 (accepted e16ec1c), NEW = build-t1 (T1 narrow hc-down tile)
export _ZO_DOCTOR=0
E=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/t1/abab5
cd /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact
W=/Users/zayaantaha/.kaplumba/dev/wt-58
for r in 1 2 3 4 5; do
  python3 -u bench/run.py $E/r$r 1 --scen followup,paste5k,paste8k "REF:BIN=$W/build-t2/splash" "NEW:BIN=$W/build-t1/splash" > $E/abab-r$r.log 2>&1
  echo "round $r exit $?" >> $E/progress.log
done
echo ALL_DONE >> $E/progress.log
