#!/usr/bin/env python3
"""R2b helper: dump the raw trace events around ONE cycle seam, and measure
where block-0/block-1 reads start relative to the boundary.

Uses the copied csim.py only for load()/decode_spans() (does not edit it).
"""
import sys, json, bisect, collections
sys.path.insert(0, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r2/r2-b')
import csim

TRACE = '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'

data = csim.load(TRACE)
spans, passes = csim.decode_spans(data['rb'])
print('ncycles', len(spans))
reads = data['reads']            # (seq,t0,t1,bytes,spec,block,ef,ec,proj,piece,pool)
reads_by_seq = sorted(reads, key=lambda r: r[0])
starts = [s[0] for s in spans]

# For each cycle, last read (by finish time) whose seq is in cycle, and first
# read whose seq is in the next cycle.
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
last_finish = {}
first_start = {}
for i, r in enumerate(reads):
    c = cyc[i]
    if c < 0: continue
    if c not in last_finish or r[2] > last_finish[c][1]:
        last_finish[c] = (i, r[2])
    if c not in first_start or r[1] < first_start[c][1]:
        first_start[c] = (i, r[1])

# Pick a representative cycle in the middle.
J = len(spans)//2
print('boundary J=', J, 'span J start seq', spans[J][0], 'span J+1 start seq', spans[J+1][0])
print('last finish of J: seq=%d t=%.6f ms' % (reads[last_finish[J][0]][0], last_finish[J][1]/1e6))
print('first start of J+1: seq=%d t=%.6f ms block=%d' % (
    reads[first_start[J+1][0]][0], first_start[J+1][1]/1e6, reads[first_start[J+1][0]][5]))
gap_ms = (first_start[J+1][1]-last_finish[J][1])/1e6
print('gap (SSD idle at seam) = %.3f ms' % gap_ms)

# Dump raw events whose timestamp lies in [last_finish_J, first_start_J+1]
lo = last_finish[J][1]; hi = first_start[J+1][1]
cnt = collections.Counter()
samples = []
with open(TRACE) as fh:
    for line in fh:
        d = json.loads(line)
        t = d.get('timestamp_ns', 0)
        if lo - 5_000_000 <= t <= hi + 5_000_000:
            k = d.get('kind')
            cnt[k] += 1
            if len(samples) < 60:
                brief = {kk: d[kk] for kk in ('kind','block','phase','route','expert',
                         'pool','rows','speculative','source_route','slot') if kk in d}
                brief['dt_ms'] = round((t-lo)/1e6, 3)
                samples.append(brief)
print('event counts in seam window:', dict(cnt))
print('first 60 events (dt from last read of J, ms):')
for s in samples:
    print('  ', json.dumps(s))
