#!/usr/bin/env python3
"""spec 73 P0: SSD duty cycle and per-block read-wait from an expert slot trace (SPLASH_EXPERT_SLOT_TRACE).

usage: ssd_duty.py TRACE.slots.jsonl [--phase decode|prefill] [--sabotage shift|drop] [--json OUT]

Event facts (runtime/model/ExpertStore.cpp in wt-59-t4i):
  route_begin/route_end  {route, block, phase, request, cycle}   host resolves one block's routes
  route_miss             {route, block, expert, slot}            demand miss -> a read must land before compute
  slot_published         {block, expert, slot}                   that expert is now usable
  read_start/read_finish {block, pool, expert_first, expert_count, projection, piece_from, bytes, speculative}
Per block L (one route), the host timeline is route_begin(L) -> reads -> slot_published -> GPU expert compute
-> ... -> route_begin(L+1). We split block time into
  wait_L = max(0, last slot_published of L's demand misses - route_begin(L))     (GPU cannot proceed: read-bound)
  rest_L = (route_begin(L+1) - route_begin(L)) - wait_L                          (compute/sync; reads COULD hide here)
SSD busy = union of [read_start, read_finish] intervals. Throughput-while-busy = bytes / busy time.
"""
import json, sys, collections, statistics as st, random


def load(path, phase, sabotage):
    reads, open_ = [], collections.defaultdict(collections.deque)
    routes, misses, pub = {}, collections.defaultdict(list), collections.defaultdict(list)
    order = []
    rng = random.Random(7)
    for line in open(path):
        d = json.loads(line)
        k = d.get("kind"); t = d.get("timestamp_ns")
        if k == "route_begin":
            routes[d["route"]] = dict(b=d["block"], ph=d["phase"], req=d["request"], cyc=d["cycle"], t0=t, t1=None)
            order.append(d["route"])
        elif k == "route_end" and d["route"] in routes:
            routes[d["route"]]["t1"] = t
        elif k == "route_miss":
            misses[d["route"]].append((d["block"], d["expert"]))
        elif k == "slot_published":
            pub[(d["block"], d["expert"])].append(t)
        elif k in ("read_start", "read_finish"):
            key = (d["block"], d["pool"], d["expert_first"], d["expert_count"], d["projection"], d["piece_from"])
            if k == "read_start":
                open_[key].append((t, d["bytes"], d.get("speculative", False)))
            elif open_[key]:
                t0, nb, spec = open_[key].popleft()
                if sabotage == "shift":
                    t = t + (t - t0) * 3          # reads look 4x longer -> busy and wait must rise
                if sabotage == "drop" and rng.random() < 0.5:
                    continue                      # half the reads vanish -> bytes/busy must fall
                reads.append((t0, t, nb, spec, d["block"]))
    return reads, routes, misses, pub, order


def union(iv):
    tot, cur0, cur1 = 0, None, None
    for a, b in sorted(iv):
        if cur1 is None or a > cur1:
            if cur1 is not None: tot += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    if cur1 is not None: tot += cur1 - cur0
    return tot


def main():
    a = sys.argv[1:]
    path = a[0]
    phase = a[a.index("--phase") + 1] if "--phase" in a else "decode"
    sab = a[a.index("--sabotage") + 1] if "--sabotage" in a else None
    reads, routes, misses, pub, order = load(path, phase, sab)
    # cycles: (req, cyc) groups of routes in the requested phase, ordered by first route_begin
    # a new pass starts when (request, cycle) changes or the block index wraps (prefill chunks share cycle 0)
    cyc = collections.OrderedDict(); prev = None; n = 0
    for r in order:
        x = routes[r]
        if x["ph"] != phase: continue
        if prev is not None and ((x["req"], x["cyc"]) != (prev["req"], prev["cyc"]) or x["b"] <= prev["b"]): n += 1
        cyc.setdefault((x["req"], n), []).append(r); prev = x
    keys = list(cyc)
    rows = []
    for i, ck in enumerate(keys[:-1]):
        rs = cyc[ck]; nxt = keys[i + 1]
        if nxt[0] != ck[0]: continue                      # request boundary: skip, not a steady cycle
        c0 = routes[rs[0]]["t0"]; c1 = routes[cyc[nxt][0]]["t0"]
        wall = c1 - c0
        if wall <= 0: continue
        wait = rest = 0; nmiss = 0
        for j, r in enumerate(rs):
            x = routes[r]
            nb = routes[rs[j + 1]]["t0"] if j + 1 < len(rs) else c1
            last = x["t0"]
            for (b, e) in misses.get(r, []):
                ts = [t for t in pub.get((b, e), []) if t >= x["t0"]]
                if ts: last = max(last, min(ts)); nmiss += 1
            w = min(max(0, last - x["t0"]), nb - x["t0"])
            wait += w; rest += (nb - x["t0"]) - w
        iv = [(max(s, c0), min(f, c1)) for s, f, nb_, sp, b in reads if f > c0 and s < c1]
        busy = union(iv)
        conc = sum(f - s for s, f in iv)
        nbytes = sum(nb_ for s, f, nb_, sp, b in reads if c0 <= s < c1)
        sbytes = sum(nb_ for s, f, nb_, sp, b in reads if c0 <= s < c1 and sp)
        rows.append(dict(wall=wall / 1e6, wait=wait / 1e6, rest=rest / 1e6, busy=busy / 1e6, conc=conc / max(1, busy),
                         mb=nbytes / 1e6, spec_mb=sbytes / 1e6, blocks=len(rs), demand_misses=nmiss))
    if not rows:
        print(f"no complete {phase} cycles in {path} (routes in trace: {len(routes)}, reads: {len(reads)})")
        sys.exit(2)
    def med(k): return st.median(r[k] for r in rows)
    def mean(k): return st.mean(r[k] for r in rows)
    W = mean("wall"); B = mean("busy"); MB = mean("mb")
    out = dict(trace=path, phase=phase, sabotage=sab, cycles=len(rows),
               wall_ms_mean=W, wall_ms_median=med("wall"), wait_ms_mean=mean("wait"), rest_ms_mean=mean("rest"),
               ssd_busy_ms_mean=B, ssd_busy_frac=B / W, ssd_idle_ms_mean=W - B,
               mb_per_cycle=MB, spec_mb_per_cycle=mean("spec_mb"), gbps_while_busy=MB / B if B else 0,
               gbps_over_wall=MB / W, mean_concurrency_while_busy=mean("conc"),
               demand_misses_per_cycle=mean("demand_misses"), blocks_per_cycle=mean("blocks"))
    for k, v in out.items():
        print(f"{k:32s} {v:.4f}" if isinstance(v, float) else f"{k:32s} {v}")
    if "--json" in a:
        json.dump(dict(summary=out, cycles=rows), open(a[a.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
