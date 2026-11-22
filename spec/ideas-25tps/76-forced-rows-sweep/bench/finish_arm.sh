#!/bin/sh
# spec 76: per-arm post-processing. usage: sh finish_arm.sh ARM
# Writes ARM/analysis.json and ARM/split.txt (ssd_split, --fast-gbps 6), then deletes the slot trace (disk).
S=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/76-forced-rows-sweep
R=$S/evidence/runs/$1
cd /Users/zayaantaha/coding/kaplumba
python3 -I $S/bench/analyze.py $R $1 > $R/analysis.json
python3 -I spec/ideas-25tps/73-decode-2x-verified/bench/ssd_split.py $R/trace.slots.jsonl --fast-gbps 6 > $R/split.txt 2>&1
grep -h GUARD $R/guard.txt 2>/dev/null
rm -f $R/trace.slots.jsonl
python3 -c "import json,sys;d=json.load(open('$R/analysis.json'));print({k:v for k,v in d.items() if k!='distinct_experts_per_block_by_block'})"
grep "physical MB" $R/split.txt
