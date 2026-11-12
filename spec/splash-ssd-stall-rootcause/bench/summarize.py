#!/usr/bin/env python3
"""Per-run SSD stall numbers from status-before/after snapshots written by ssd_run.py.
usage: summarize.py <run_dir> [...]   (run_dir contains status-before.json / status-after.json)"""
import json, sys, os

def flat(d, p=''):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from flat(v, p + '.' + k)
    else:
        yield p, d

def load(d):
    a = json.load(open(os.path.join(d, 'status-after.json')))
    b = json.load(open(os.path.join(d, 'status-before.json')))
    return a, b

def delta(a, b, key):
    fa, fb = dict(flat(a)), dict(flat(b))
    return fa.get(key, 0) - fb.get(key, 0)

for d in sys.argv[1:]:
    a, b = load(d)
    m = a['metrics']
    tok = m['decode_output_tokens'] - b['metrics']['decode_output_tokens']
    wall = (m['decode_wall_ms'] - b['metrics']['decode_wall_ms']) / 1000
    cycles = m['itl_ms']['samples']
    S = 'streamed_experts.decode.'
    D = lambda k: delta(a, b, '.' + S + k)
    dem_bytes, spec_bytes = D('demand_read_bytes'), D('prefetch_read_bytes')
    spec_unused, spec_useful = D('prefetch_unused_bytes'), D('prefetch_useful_bytes')
    rt_batches, rt_tasks = D('reader_timing.batches'), D('reader_timing.tasks')
    rt_elapsed = D('reader_timing.elapsed_ns') / 1e6
    rt_queue, rt_service = D('reader_timing.queued_task_ns') / 1e6, D('reader_timing.service_task_ns') / 1e6
    sp_tasks = D('read_ahead_timing.speculative.tasks')
    sp_queue, sp_service = D('read_ahead_timing.speculative.queued_task_ns') / 1e6, D('read_ahead_timing.speculative.service_task_ns') / 1e6
    routed, resident = D('routed'), D('resident_hits')
    late = D('correct_but_late_predictions')
    loads = D('loads'); read = D('read')
    print(f"== {d}")
    print(f"tok={tok} wall={wall:.1f}s tok/s={tok/wall:.2f} cycles={cycles} wall/cycle={wall*1000/cycles:.1f}ms itl_p50={m['itl_ms']['p50']:.1f} itl_p95={m['itl_ms']['p95']:.1f}")
    print(f"bytes/token: total={(dem_bytes+spec_bytes)/tok/1e6:.1f} MB demand={dem_bytes/tok/1e6:.1f} MB spec={spec_bytes/tok/1e6:.1f} MB")
    print(f"spec useful={spec_useful/1e9:.1f} GB unused={spec_unused/1e9:.1f} GB ({100*spec_unused/max(spec_bytes,1):.0f}% of spec bytes)")
    print(f"routed={routed:.0f} resident_hit={100*resident/max(routed,1):.1f}% demand_loads={read:.0f} correct_but_late={late:.0f}")
    print(f"demand exposed wait (reader batch elapsed) = {rt_elapsed/1000:.1f}s = {100*rt_elapsed/1000/wall:.0f}% of decode wall, {rt_elapsed/cycles:.1f} ms/cycle, {rt_elapsed/max(rt_batches,1):.2f} ms/layer-batch")
    print(f"demand tasks={rt_tasks:.0f} per batch={rt_tasks/max(rt_batches,1):.1f} mean queue={rt_queue/max(rt_tasks,1):.3f} ms service={rt_service/max(rt_tasks,1):.3f} ms  mean read={dem_bytes/max(rt_tasks,1)/1e6:.2f} MB")
    print(f"spec tasks={sp_tasks:.0f} mean queue={sp_queue/max(sp_tasks,1):.3f} ms service={sp_service/max(sp_tasks,1):.3f} ms")
    print(f"avg reader concurrency (service-time / wall) = {(rt_service+sp_service)/1000/wall:.2f}  effective GB/s = {(dem_bytes+spec_bytes)/wall/1e9:.2f}")
