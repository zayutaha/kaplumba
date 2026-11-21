#!/usr/bin/env python3
"""Explore routes.jsonl structure: where do inverse==kNoSlot appear?"""
import json, sys, collections

NOSLOT = 4294967295
SHARED = 512
path = sys.argv[1] if len(sys.argv)>1 else "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl"

n=0
active_noslot=0
active_routed=0
inactive_noslot=0
inactive_routed=0
verify_hist=collections.Counter()
rows_hist=collections.Counter()
active_noslot_hist=collections.Counter()
per_event_active_miss=collections.Counter()
first_active_miss=[]
with open(path) as f:
    for line in f:
        try: d=json.loads(line)
        except: continue
        if d.get('type')!='routes': continue
        n+=1
        sel=d['selected']; inv=d['inverse']; vr=d['verify_rows']
        rows=d['rows']; routes=len(sel)//rows
        act=vr[0] if vr else rows
        verify_hist[tuple(vr)]+=1
        rows_hist[rows]+=1
        amiss=set()
        for r in range(rows):
            for k in range(routes):
                i=r*routes+k
                e=sel[i]
                if e==SHARED: continue
                if inv[i]==NOSLOT:
                    if r<act:
                        active_noslot+=1; amiss.add(e)
                    else:
                        inactive_noslot+=1
                else:
                    if r<act: active_routed+=1
                    else: inactive_routed+=1
        per_event_active_miss[len(amiss)]+=1
        active_noslot_hist[tuple(vr)]+=len(amiss)
        if len(amiss) and len(first_active_miss)<5:
            first_active_miss.append((d.get('number'),d.get('block'),vr,rows,sorted(amiss)[:20]))
print("events",n)
print("routes/token",routes,"rows histogram",dict(rows_hist))
print("verify_rows histogram (top 15)",verify_hist.most_common(15))
print("active routed slots",active_routed,"active NOSLOT",active_noslot)
print("inactive routed slots",inactive_routed,"inactive NOSLOT",inactive_noslot)
print("active-miss-per-event histogram",dict(sorted(per_event_active_miss.items())[:20]))
print("sum active distinct misses by verify_rows",active_noslot_hist.most_common(10))
print("first active-miss events:")
for x in first_active_miss: print("  ",x)
