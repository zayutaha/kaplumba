#!/usr/bin/env python3
"""spec 73 P0b: split slot-trace reads into page-cache-fast vs SSD, and locate SSD idle time inside decode cycles.

usage: ssd_split.py TRACE.slots.jsonl [--fast-gbps 12]
A read whose own rate (bytes/duration) exceeds --fast-gbps is classed page-cache-served (an NVMe read of a 0.6 MB
piece cannot complete at >12 GB/s on this box: measured ceiling 6.69 GB/s aggregate, FACTS §SSD).
Idle location: each SSD-idle gap inside a cycle is attributed to the block whose route window contains it, and to
'boundary' when it falls after block 47's route_begin (draft/sample/accept + last layers).
"""
import json, sys, collections, statistics as st


def main():
    path = sys.argv[1]
    fast = float(sys.argv[sys.argv.index("--fast-gbps") + 1]) if "--fast-gbps" in sys.argv else 12.0
    open_ = collections.defaultdict(collections.deque)
    reads = []; rb = []   # rb: (t, block, phase, req, cyc)
    for line in open(path):
        if '"read_start"' not in line and '"read_finish"' not in line and '"route_begin"' not in line: continue
        d = json.loads(line); k = d.get("kind"); t = d.get("timestamp_ns")
        if k not in ("read_start", "read_finish", "route_begin"): continue
        if k == "route_begin":
            rb.append((t, d["block"], d["phase"], d["request"], d["cycle"])); continue
        key = (d["block"], d["pool"], d["expert_first"], d["expert_count"], d["projection"], d["piece_from"])
        if k == "read_start": open_[key].append((t, d["bytes"], d.get("speculative", False)))
        elif k == "read_finish" and open_[key]:
            t0, nb, sp = open_[key].popleft(); reads.append((t0, t, nb, sp))
    # decode cycles: block wraps / (req,cyc) change, decode phase only
    cyc = []; cur = None
    for x in rb:
        if x[2] != "decode": cur = None; continue
        if cur is None or (x[3], x[4]) != (cur[0][3], cur[0][4]) or x[1] <= cur[-1][1]:
            cur = [x]; cyc.append(cur)
        else: cur.append(x)
    spans = [(c[0][0], cyc[i + 1][0][0], c) for i, c in enumerate(cyc[:-1])
             if len(c) == 48 and cyc[i + 1][0][3] == c[0][3] and cyc[i + 1][0][0] - c[0][0] < 2e9]
    lo, hi = spans[0][0], spans[-1][1]
    R = [r for r in reads if r[1] > lo and r[0] < hi]
    rate = [(nb / max(1, (f - s))) for s, f, nb, sp in R]          # bytes/ns == GB/s
    fastR = [r for r, g in zip(R, rate) if g > fast]; slowR = [r for r, g in zip(R, rate) if g <= fast]
    tot = sum(r[2] for r in R); fb = sum(r[2] for r in fastR)
    print(f"cycles {len(spans)}  reads {len(R)}  piece MB mean {st.mean(r[2] for r in R)/1e6:.3f}")
    print(f"per-read rate GB/s: p10 {sorted(rate)[len(rate)//10]:.2f} p50 {st.median(rate):.2f} p90 {sorted(rate)[9*len(rate)//10]:.2f}")
    print(f"fast(>{fast} GB/s) share of bytes f_trace = {fb/tot:.3f}   (model BASE f = 0.301)")
    # physical SSD busy = union of slow reads, per cycle; idle gaps located by block
    loc = collections.Counter(); phys_busy = []; walls = []; phys_mb = []; conc = []
    slow_sorted = sorted((s, f, nb) for s, f, nb, sp in slowR)
    j0 = 0
    for c0, c1, c in spans:
        while j0 < len(slow_sorted) and slow_sorted[j0][1] < c0 - 5e8: j0 += 1
        iv = []; mb = 0; j = j0
        while j < len(slow_sorted) and slow_sorted[j][0] < c1:
            s, f, nb = slow_sorted[j]
            if f > c0:
                iv.append((max(s, c0), min(f, c1)))
                if c0 <= s: mb += nb
            j += 1
        iv.sort(); busy = 0; gaps = []; cur0 = cur1 = None; prev_end = c0
        for a, b in iv:
            if cur1 is None or a > cur1:
                if cur1 is not None: busy += cur1 - cur0
                if a > prev_end: gaps.append((prev_end, a))
                cur0, cur1 = a, b
            else: cur1 = max(cur1, b)
            prev_end = max(prev_end, cur1)
        if cur1 is not None: busy += cur1 - cur0
        if prev_end < c1: gaps.append((prev_end, c1))
        starts = [x[0] for x in c]
        for g0, g1 in gaps:
            # attribute gap time to blocks by overlap with each block's window
            for k, b0 in enumerate(starts):
                b1 = starts[k + 1] if k + 1 < 48 else c1
                ov = min(g1, b1) - max(g0, b0)
                if ov > 0: loc["boundary(47->next)" if k == 47 else f"b{k:02d}"] += ov
        walls.append(c1 - c0); phys_busy.append(busy); phys_mb.append(mb)
        conc.append(sum(b - a for a, b in iv) / max(1, busy))
    W = st.mean(walls); B = st.mean(phys_busy)
    print(f"wall/cycle mean {W/1e6:.1f} ms median {st.median(walls)/1e6:.1f}")
    print(f"PHYSICAL SSD busy {B/1e6:.1f} ms = {B/W:.3f} of wall; idle {(W-B)/1e6:.1f} ms")
    print(f"physical MB/cycle {st.mean(phys_mb)/1e6:.1f}; rate while busy {st.mean(phys_mb)/B:.2f} GB/s; over wall {st.mean(phys_mb)/W:.2f} GB/s; concurrency {st.mean(conc):.2f}")
    tot_idle = sum(loc.values()) / len(spans)
    print(f"idle per cycle {tot_idle/1e6:.1f} ms; top locations (ms/cycle):")
    for k, v in loc.most_common(10): print(f"   {k:20s} {v/len(spans)/1e6:6.2f}")


if __name__ == "__main__":
    main()
