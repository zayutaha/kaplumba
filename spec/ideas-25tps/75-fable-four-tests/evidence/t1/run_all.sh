#!/bin/sh
# spec 75 / T1 reproduce. Run from the worktree root. Offline, no model, ~6 s per run.
set -e
E=spec/ideas-25tps/75-fable-four-tests/evidence/t1
R=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl
RS=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/c1/c1-a/result.json
python3 $E/t1_sim.py $R $RS $E/t1_result.json                          # default (cache x1)
for s in 2 4 8; do CAP_SCALE=$s python3 $E/t1_sim.py $R $RS $E/t1_result_cap$s.json; done
SAB_ORACLE=1 python3 $E/t1_sim.py $R $RS $E/t1_result_sab_oracle.json   # sabotage A: oracle ignores acceptance
CAP_SCALE=0.0001 python3 $E/t1_sim.py $R $RS $E/t1_result_sab_nocache.json  # sabotage B: no cache
