#!/usr/bin/env python3
"""Per-request bottleneck numbers from consecutive /status snapshots (cumulative counters) of one server.
Usage: analyze.py RUN_DIR [RUN_DIR...]  -> table: arm round prompt tok/s, GB read/token, % decode wall in read waits, acceptance"""
import json, sys
def g(s, path):
    for k in path.split('.'):
        s = s.get(k, {}) if isinstance(s, dict) else {}
    return s if isinstance(s, (int, float)) else 0
rows = []
for d in sys.argv[1:]:
    recs = [json.loads(l) for l in open(d + '/records.jsonl')]
    prev = {}
    for r in recs:
        key = (r['arm'], r['round']); s = r['status_snapshot']; p = prev.get(key)
        cur = {k: g(s, v) for k, v in {
            'rb': 'streamed_experts.decode.read_bytes', 'work': 'streamed_experts.decode.host_steps.work_ms.total',
            'wall': 'model_timing.decode.total_wall_ms', 'dr': 'metrics.drafted_tokens', 'ac': 'metrics.accepted_draft_tokens',
            'hit_routed': 'streamed_experts.decode.routed', 'hit_read': 'streamed_experts.decode.read'}.items()}
        prev[key] = cur
        if p is None:
            note = '(incl. warm-up)'; p = {k: 0 for k in cur}
        else:
            note = ''
        dd = {k: cur[k] - p[k] for k in cur}
        n = r['completion_tokens']
        rows.append((r['arm'], r['round'], r['prompt_id'], round(r['decode_tok_s'], 2), n,
                     round(dd['rb'] / max(n, 1) / 1e6), round(100 * dd['work'] / max(dd['wall'], 1), 1),
                     round(dd['ac'] / max(dd['dr'], 1), 3), round(1 - dd['hit_read'] / max(dd['hit_routed'], 1), 3),
                     round(r['footprint']['phys_footprint'] / 2**30, 2), round(r['footprint']['phys_footprint_peak'] / 2**30, 2), note))
print('arm round prompt tok/s tokens MB_read/token %wall_in_read_wait draft_accept expert_hit fp_GiB peak_GiB')
for row in rows:
    print(*row)
