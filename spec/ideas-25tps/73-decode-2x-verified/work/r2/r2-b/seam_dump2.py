#!/usr/bin/env python3
"""R2b: focused dump of the seam: route / read-ahead / read events only."""
import sys, json, collections
sys.path.insert(0, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r2/r2-b')
import csim
TRACE = '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
data = csim.load(TRACE); spans, _ = csim.decode_spans(data['rb'])
reads = data['reads']; cyc = csim.assign_cycles(reads, spans, seq_idx=0)
last_finish = {}; first_start = {}
for i, r in enumerate(reads):
    c = cyc[i]
    if c < 0: continue
    if c not in last_finish or r[2] > last_finish[c][1]: last_finish[c] = (i, r[2])
    if c not in first_start or r[1] < first_start[c][1]: first_start[c] = (i, r[1])
J = len(spans)//2
lo = last_finish[J][1]; hi = first_start[J+1][1]
print('J=%d last-finish-J t=%.3fms first-start-J+1 t=%.3fms gap=%.3fms' % (
    J, lo/1e6, hi/1e6, (hi-lo)/1e6))
keep = {'route_begin','route_end','read_ahead_plan','read_ahead_start','read_start','read_finish'}
n = 0
with open(TRACE) as fh:
    for line in fh:
        d = json.loads(line); k = d.get('kind')
        if k not in keep: continue
        t = d.get('timestamp_ns', 0)
        if lo - 2_000_000 <= t <= hi + 12_000_000:
            brief = {kk: d[kk] for kk in ('kind','block','phase','route','rows','demand_count','speculative','source_route','expert') if kk in d}
            if k == 'read_ahead_plan':
                brief['n_experts'] = len(d.get('experts', []))
            brief['dt'] = round((t-lo)/1e6, 3)
            print(json.dumps(brief)); n += 1
            if n > 120: break
