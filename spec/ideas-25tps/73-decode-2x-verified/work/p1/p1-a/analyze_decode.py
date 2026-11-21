#!/usr/bin/env python3
"""Determine decode-phase read events with sticky phase; pick top blocks."""
import json, collections

TR = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"

phase = "prefill"
reads_by_block_phase = collections.Counter()   # (block,phase)
starts_decode = []   # list of dict for decode read_start
finishes_by_key = collections.defaultdict(collections.deque)
n=0
with open(TR) as f:
    for line in f:
        if '"read_start"' not in line and '"read_finish"' not in line and '"kind":"route_begin"' not in line:
            continue
        e=json.loads(line)
        k=e.get('kind')
        if k=='route_begin':
            phase=e.get('phase'); continue
        key=(e['block'],e['expert_first'],e['projection'],e['piece_from'],e['bytes'])
        if k=='read_start':
            reads_by_block_phase[(e['block'],phase)]+=1
            if phase=='decode':
                starts_decode.append(e)
        elif k=='read_finish':
            finishes_by_key[key].append(e['timestamp_ns'])

print('read_start by phase:', dict(collections.Counter({p:sum(v for (b,pp),v in reads_by_block_phase.items() if pp==p) for p in ('prefill','decode')})))
print('decode read_start total:', len(starts_decode))
print('top 15 decode blocks:')
for b,c in collections.Counter(e['block'] for e in starts_decode).most_common(15):
    print(f'  block {b:2d}: {c}')
print('decode bytes distinct (count):', collections.Counter(e['bytes'] for e in starts_decode).most_common(8))
print('decode speculative:', collections.Counter(str(e['speculative']) for e in starts_decode))
print('decode expert_count:', collections.Counter(e['expert_count'] for e in starts_decode).most_common(6))
print('decode piece_from:', collections.Counter(e['piece_from'] for e in starts_decode).most_common(6))
