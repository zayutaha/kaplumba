#!/usr/bin/env python3
"""R4c/F3 exploration: per-block demand-set sequence structure.
Reads trace once via copied csim.py. Math mode only."""
import sys, collections
import csim

def main():
    trace = sys.argv[1]
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans)
    ncyc = len(spans)
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)  # (seq, block, route, cyc)

    # per (cycle, block) demand set of experts
    S = collections.defaultdict(set)
    routes_per_cb = collections.Counter()
    for seq, b, route, c in routes:
        for (bb, e) in dsets.get(route, ()):
            S[(c, b)].add(e)
        routes_per_cb[(c, b)] += 1
    blocks = sorted({b for (_, b) in S})
    print("ncyc", ncyc, "nreads", len(reads), "nblocks", len(blocks),
          "nroutes", len(routes))
    print("routes_per_cb distribution", collections.Counter(routes_per_cb.values()))
    sizes = [len(v) for v in S.values()]
    print("demand set size: min %d p50 %d mean %.1f max %d (over %d cb pairs)" % (
        min(sizes), sorted(sizes)[len(sizes)//2], sum(sizes)/len(sizes),
        max(sizes), len(sizes)))

    # per-block reuse across consecutive cycles
    # train = cycles 0..182 ; test = 183..365
    def stats(cycles, label):
        jac = []; prec = []; rec = []
        present = miss = 0
        for c in cycles:
            for b in blocks:
                a = S.get((c, b), set()); nxt = S.get((c+1, b), set())
                if not a or not nxt:
                    continue
                inter = len(a & nxt)
                jac.append(inter / len(a | nxt))
                prec.append(inter / len(nxt))
                rec.append(inter / len(a))
                present += len(a); miss += (len(a) - inter)
        n = max(1, len(jac))
        print("%s: pairs %d  mean Jaccard %.3f  P(next|this-as-prec) %.3f  "
              "reuse-rate(this in next) %.3f  present %d not-reused %d" % (
              label, n, sum(jac)/n, sum(prec)/n, sum(rec)/n, present, miss))
    stats(range(0, 182), "TRAIN cycles 1-182 pairs")
    stats(range(183, 365), "TEST cycles 184-365 pairs")

    # P(expert reused at c+1 | used at c), and gap distribution of reuse
    gaps = collections.Counter()
    reuse_one = [0, 0]
    for b in blocks:
        for e in range(512):
            cs = [c for c in range(ncyc) if e in S.get((c, b), set())]
            for i in range(len(cs)-1):
                gaps[cs[i+1]-cs[i]] += 1
    tot = sum(gaps.values())
    print("reuse gap distribution (top):", gaps.most_common(12), "total", tot)
    cg = 0
    for g, v in sorted(gaps.items()):
        cg += v
        if g <= 8:
            print("  gap<=%d cum %.3f" % (g, cg/tot))

    # how many distinct experts per block ever used
    ever = collections.defaultdict(set)
    for (c, b), ex in S.items():
        ever[b].update(ex)
    print("distinct experts ever per block: min %d p50 %d max %d" % (
        min(len(v) for v in ever.values()),
        sorted(len(v) for v in ever.values())[len(ever)//2],
        max(len(v) for v in ever.values())))

if __name__ == "__main__":
    main()
