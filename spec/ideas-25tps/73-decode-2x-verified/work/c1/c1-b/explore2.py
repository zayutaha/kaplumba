#!/usr/bin/env python3
"""Quick streamed stats: read fields, route phases, cycles, misses."""
import json, collections, statistics as st
P="/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"
proj=collections.Counter(); ec=collections.Counter(); pf=collections.Counter(); spec=collections.Counter()
bytes_c=collections.Counter(); pools=collections.Counter(); nread=0
phases=collections.Counter(); rb={}; miss=0; hit=0; miss_dec=collections.Counter(); hit_dec=collections.Counter()
claim_ev=0; claim_free=0
cycle_keys=set()
open_=collections.defaultdict(collections.deque)
reads=[]; rb_list=[]
for line in open(P):
    if '"read_start"' not in line and '"route_begin"' not in line and '"route_miss"' not in line and '"route_hit"' not in line and '"slot_claim"' not in line: continue
    d=json.loads(line); k=d.get("kind")
    if k=="read_start":
        nread+=1; proj[d["projection"]]+=1; ec[d["expert_count"]]+=1; pf[d["piece_from"]]+=1
        spec[d["speculative"]]+=1; bytes_c[d["bytes"]]+=1; pools[d["pool"]]+=1
        key=(d["block"],d["pool"],d["expert_first"],d["expert_count"],d["projection"],d["piece_from"])
        open_[key].append((d["timestamp_ns"],d["bytes"],d["speculative"]))
    elif k=="read_finish":
        key=(d["block"],d["pool"],d["expert_first"],d["expert_count"],d["projection"],d["piece_from"])
        if open_[key]: open_[key].popleft()
    elif k=="route_begin":
        rb[d["route"]]=(d["block"],d["phase"],d["request"],d["cycle"]); rb_list.append((d["timestamp_ns"],d["route"],d["block"],d["phase"],d["request"],d["cycle"]))
        phases[d["phase"]]+=1
    elif k=="route_miss":
        miss+=1
        r=rb.get(d["route"])
        if r and r[1]=="decode": miss_dec[(r[3],r[2])]+=1
    elif k=="route_hit":
        hit+=1
        r=rb.get(d["route"])
        if r and r[1]=="decode": hit_dec[(r[3],r[2])]+=1
    elif k=="slot_claim":
        if d["evicted_block"]==4294967295: claim_free+=1
        else: claim_ev+=1
print("reads",nread,"proj",proj,"expert_count",ec,"piece_from(top10)",pf.most_common(10))
print("speculative",spec,"pools",pools,"bytes(top10)",bytes_c.most_common(10))
print("routes",len(rb),"phases",phases)
print("miss",miss,"hit",hit,"claim_ev",claim_ev,"claim_free",claim_free)
# cycles from decode route_begin
cyc=[]; cur=None
for x in rb_list:
    if x[3]!="decode": cur=None; continue
    if cur is None or (x[4],x[5])!=(cur[0][4],cur[0][5]) or x[2]<=cur[-1][2]:
        cur=[x]; cyc.append(cur)
    else: cur.append(x)
spans=[(c[0][0],cyc[i+1][0][0],c) for i,c in enumerate(cyc[:-1]) if len(c)==48 and cyc[i+1][0][4]==c[0][4] and cyc[i+1][0][0]-c[0][0]<2e9]
print("decode cycles(48 blk)",len(spans))
cm=sum(v for (cy,b),v in miss_dec.items()); ch=sum(v for (cy,b),v in hit_dec.items())
print("decode misses",cm,"decode hits",ch,"miss/cycle(over ncycles)",cm/max(1,len(spans)))
print("cycles present in miss_dec",len(set(c for c,b in miss_dec)))
