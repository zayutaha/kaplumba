#!/usr/bin/env python3
import json, os, glob, statistics
REPO="/Users/zayaantaha/coding/kaplumba"; E69=REPO+"/spec/ideas-25tps/69-ten-gb-no-loss/evidence"
D23=os.path.expanduser("~/.kaplumba/dev/wt-72-d23/out/abab"); D30=os.path.expanduser("~/.kaplumba/dev/wt-72-d30/out-d30/ab")
CFG={}
for a in ["iso8300","shared9200","shared8100","shared7000","shared6000","shared4950"]:
    CFG["sweep_"+a]=sorted(glob.glob(f"{E69}/t2/sweep/{a}_*/result.json"))
CFG['t9_BASE']=[f"{E69}/t9/tenGB/BASE_1/result.json"]; CFG['t9_TOK']=[f"{E69}/t9/tenGB/TOK_1/result.json"]
CFG['t4_A']=sorted(glob.glob(f"{E69}/t4/cache/A_*/result.json")); CFG['t4_B']=sorted(glob.glob(f"{E69}/t4/cache/B_*/result.json"))
for k in ['A','B']: CFG['d23_'+k]=sorted(glob.glob(f"{D23}/{k}_*/result.json")); CFG['d30_'+k]=sorted(glob.glob(f"{D30}/{k}_*/result.json"))

fields=['streamed_experts.decode.read_bytes','expert_cache_status.read_pipeline.source_read_bytes',
 'expert_cache_status.read_pipeline.useful_prefetch_bytes','expert_cache_status.read_pipeline.unused_prefetch_bytes',
 'streamed_experts.decode.source_ready_hits','streamed_experts.decode.resident_hits',
 'streamed_experts.decode.routed','streamed_experts.decode.read','metrics.decode_wall_ms']
def get(sd,k):return sd.get(k,0)
print("config\treadGB\tsrcGB\tsrc/read\tuseGB\tunusedGB\tunus/read\tsrcReady/rout\tresid/rout")
for c,paths in CFG.items():
    acc={f:0 for f in fields}; tok=0
    for p in paths:
        d=json.load(open(p))
        for st in d['steps']:
            tok+=st['usage']['completion_tokens']
            for f in fields: acc[f]+=get(st['status_delta'],f)
    rb=acc[fields[0]]; sb=acc[fields[1]]
    print(f"{c}\t{rb/1e9:.1f}\t{sb/1e9:.1f}\t{sb/rb:.3f}\t{acc[fields[2]]/1e9:.1f}\t{acc[fields[3]]/1e9:.1f}\t"
          f"{acc[fields[3]]/rb:.3f}\t{acc[fields[4]]/acc[fields[6]]:.3f}\t{acc[fields[5]]/acc[fields[6]]:.3f}")
