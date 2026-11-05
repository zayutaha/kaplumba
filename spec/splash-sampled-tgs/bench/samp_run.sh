#!/bin/zsh
# Usage: samp_run.sh <tag> '<extra json body without braces>' [ntok]   — one sampled run, prints summary.
cd ~/.kaplumba/scratch/bogus0
P=~/.kaplumba/splash-runtime/.venv/bin/python
source <(sed -n '/^hashof()/,/^}/p' s_driver.sh)
BASE='"SPLASH_EXPERT_ISOLATE_BLOCKS":"1","SPLASH_EXPERT_READ_AHEAD":"baseline","SPLASH_EXPERT_PACKED":"/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts","SPLASH_EXPERT_EARLY_AHEAD":"1","SPLASH_EXPERT_PREFETCH_LIMIT":"10","SPLASH_SSD_READERS":"8","SPLASH_AHEAD_READERS":"4","SPLASH_EXPERT_DEFER_AHEAD_WAIT":"1","SPLASH_EXPERT_CACHE_POLICY":"lrfu"'
t=$1; X="{$BASE${2:+,$2}}"; N=${3:-1024}
s0=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
rm -rf $t; /usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock $P probe3.py $t $N "$X" > $t.out 2>&1
s1=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
python3 - $t $s0 $s1 <<'PY'
import json,sys
t=sys.argv[1]
try:
    a=json.load(open(t+'/status-after.json')); b=json.load(open(t+'/status-before.json'))
    d=a['streamed_experts']['decode']; f=b['streamed_experts']['decode']; me=a['metrics']; mb=b['metrics']
    k=lambda x: me.get(x,0)-mb.get(x,0)
    tok=k('decode_output_tokens'); wall=k('decode_wall_ms')
    print(t,'tok/s',round(tok/wall*1000,2),'tok',tok,'drafted',k('drafted_tokens'),'accepted',k('accepted_draft_tokens'),
          'hit',round(1-(d['read']-f['read'])/max(1,d['routed']-f['routed']),3),'MB/tok',round((d['read_bytes']-f['read_bytes'])/max(tok,1)/1e6),
          'swapΔMB',round(float(sys.argv[3])-float(sys.argv[2])))
except Exception as ex: print(t,'FAILED',repr(ex))
PY
echo "$t hash $(hashof $t/out.sse) | $(grep -h Done $t/server.log | tail -1 | sed 's/.*output/output/')"
