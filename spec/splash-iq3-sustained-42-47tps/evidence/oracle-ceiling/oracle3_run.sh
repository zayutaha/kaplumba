#!/bin/zsh
cd ~/.kaplumba/scratch/bogus0
while pgrep -f "dprec_run.sh|oracle_run.sh" >/dev/null; do sleep 15; done
P=~/.kaplumba/splash-runtime/.venv/bin/python
source <(sed -n '/^hashof()/,/^}/p' s_driver.sh)
BASE='"SPLASH_EXPERT_ISOLATE_BLOCKS":"1","SPLASH_EXPERT_READ_AHEAD":"baseline","_BIN":"/Users/zayaantaha/.kaplumba/dev/wt-packed/build/splash","SPLASH_EXPERT_PACKED":"/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts","SPLASH_EXPERT_EARLY_AHEAD":"1","SPLASH_EXPERT_PREFETCH_LIMIT":"10","SPLASH_SSD_READERS":"8","SPLASH_AHEAD_READERS":"4","SPLASH_EXPERT_DEFER_AHEAD_WAIT":"1","SPLASH_VERIFY_ROWS":"fixed3"'
TR=/Users/zayaantaha/.kaplumba/scratch/bogus0/trace3/routes.jsonl
OR="\"SPLASH_EXPERT_ORACLE_ROUTES\":\"$TR\""
summ() { python3 - $1 <<'PY'
import json,sys
t=sys.argv[1]
try:
    a=json.load(open(t+'/status-after.json')); b=json.load(open(t+'/status-before.json'))
    e=a['streamed_experts']['decode']; f=b['streamed_experts']['decode']
    m=a['model_timing']['decode']; n=b['model_timing']['decode']; me=a['metrics']; mb=b['metrics']
    tok=me['decode_output_tokens']-mb['decode_output_tokens']; wall=me['decode_wall_ms']-mb['decode_wall_ms']; hw=m['total_host_wait_ms']-n['total_host_wait_ms']
    print(t,'tok/s',round(tok/wall*1000,2),'hit',round(1-(e['read']-f['read'])/(e['routed']-f['routed']),3),'readMB/tok',round((e['read_bytes']-f['read_bytes'])/tok/1e6),'hostwait s',round(hw/1000,1),'nonwait ms/tok',round((wall-hw)/tok,1),'oracle',{k:e.get(k) for k in ('oracle_routes_loaded','oracle_mismatches','oracle_exhausted')})
except Exception as ex: print(t,'FAILED',repr(ex))
PY
echo "$1 hash $(hashof $1/out.sse) | $(grep -h Done $1/server.log | tail -1 | sed 's/.*output/output/')"; }
# 1. record trace (LRU, fixed3)
rm -rf trace3; mkdir -p trace3
/usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock $P probe2.py trace3 1024 "{$BASE,\"SPLASH_MOE_TRACE\":\"$TR\",\"SPLASH_MOE_TRACE_LIMIT_BYTES\":\"2147483648\"}" > trace3.out 2>&1; summ trace3
for arm in q0 qP qPE; do
  case $arm in
    q0)  X="{$BASE,\"SPLASH_EXPERT_CACHE_POLICY\":\"lrfu\",$OR}";;
    qP)  X="{$BASE,\"SPLASH_EXPERT_CACHE_POLICY\":\"lrfu\",$OR,\"SPLASH_EXPERT_ORACLE_PREFETCH\":\"1\",\"SPLASH_EXPERT_ORACLE_PREFETCH_ALL\":\"1\"}";;
    qPE) X="{$BASE,\"SPLASH_EXPERT_CACHE_POLICY\":\"lru\",$OR,\"SPLASH_EXPERT_ORACLE_PREFETCH\":\"1\",\"SPLASH_EXPERT_ORACLE_PREFETCH_ALL\":\"1\",\"SPLASH_EXPERT_ORACLE_EVICT\":\"1\"}";;
  esac
  rm -rf $arm; /usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock $P probe2.py $arm 1024 "$X" > $arm.out 2>&1; summ $arm
done
echo ORACLE3 DONE
