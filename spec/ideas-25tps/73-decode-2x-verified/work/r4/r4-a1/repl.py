#!/usr/bin/env python3
"""
spec 73 / R4a (r4-a1): engine-steered PAGE-CACHE REPLACEMENT via msync eviction.

The calibrated OS page cache is a byte-capacity LRU at C=2.5 GB (c1-a).  Here the
ENGINE picks the eviction victim on each insert (using only PAST information),
which the msync(MS_INVALIDATE) primitive of r3-c makes physically possible.
Every region the policy evicts is paid for at 30 us/MB on a host thread.

Reuses the UNMODIFIED csim.py copy for load/decode_spans/assign_cycles/summarize,
so the LRU baseline must reproduce 739.5 phys MB/cycle and tau 2.4295.

usage: python3 repl.py TRACE [--out RESULT.json]
"""
import sys, json, math, collections, heapq, random, time

import csim

BYTES_PER_MB = 1e6
EVICT_MS_PER_MB = 0.030          # 30 us/MB (r3-c.md:9,75-84) -> ms per MB
TAU = 2.429548495247779         # c1-a calibrated (c1_result.json tau_calibrated)
BASE_PHYS = 739.5284130273224   # c1-a baseline phys MB/cycle (must reproduce)
BELADY_PHYS = 451.116           # r2-d oracle Belady@2.5 (451.1)


# ---------------------------------------------------------------------------
# heap with lazy deletion + rescale (for scored victim policies)
# ---------------------------------------------------------------------------
class ScoreHeap:
    """min-heap of (priority, key); priority cached in cur[key]."""
    def __init__(self):
        self.h = []
        self.cur = {}

    def set(self, k, prio):
        self.cur[k] = prio
        heapq.heappush(self.h, (prio, k))

    def remove(self, k):
        self.cur.pop(k, None)

    def min_key(self, resident):
        while self.h:
            prio, k = self.h[0]
            if k in resident and k in self.cur and self.cur[k] == prio:
                return k
            heapq.heappop(self.h)
        return None

    def rebuild(self, fn):
        self.cur = {k: fn(v) for k, v in self.cur.items()}
        self.h = [(v, k) for k, v in self.cur.items()]
        heapq.heapify(self.h)


# ---------------------------------------------------------------------------
# One policy simulation over the in-memory read list.
# ---------------------------------------------------------------------------
def run_policy(reads, arena_equiv, C, policy, rng_seed=7, half=2000.0):
    """arena_equiv[(block,expert)] = bool: arena-resident at this read time."""
    cache = collections.OrderedDict()   # region key -> size bytes (LRU order)
    used = 0
    fast = [False] * len(reads)
    evb = [0] * len(reads)              # bytes evicted while processing read i
    intb = [0] * len(reads)             # bytes evicted that DIFFER from OS-LRU victim

    freq = collections.defaultdict(int)
    last = collections.defaultdict(int)
    sh = ScoreHeap()                    # generic scored heap
    freq_block = collections.defaultdict(int)   # block -> access count
    expert_last = collections.defaultdict(int)  # (block,expert) -> last tick
    expert_gap = {}                     # (block,expert) -> EMA interarrival

    HALF = half                         # LRFU half-life in region accesses
    d = 0.5 ** (1.0 / HALF)
    G = [1.0]
    tick = [0]

    lr = 0.05                           # learned-score perceptron
    w = [0.0] * 6
    pending = collections.deque()
    H = 3000
    r_spec = [False]

    rng = random.Random(rng_seed)

    def features(k):
        e = (k[0], k[1])
        rec = tick[0] - last.get(k, 0)
        f = freq.get(k, 0)
        spec = 1.0 if r_spec[0] else 0.0
        arena = 1.0 if arena_equiv.get(e, False) else 0.0
        bact = math.log1p(freq_block.get(k[0], 0))
        return [1.0, math.log1p(rec), math.log1p(f), spec, arena, bact]

    def learned_score(k):
        return sum(a * b for a, b in zip(w, features(k)))

    def prio(k):
        if policy == "lfu":
            return (freq[k], last[k])
        if policy == "block":
            return (freq[k], freq_block[k[0]], last[k])
        if policy == "reuse":
            e = (k[0], k[1])
            gap = expert_gap.get(e, float(8 * HALF))
            return -(expert_last.get(e, 0) + gap)   # larger predicted-next evict first
        if policy == "learned":
            return learned_score(k)
        return 0

    def perceptron(ft, label_pos):
        p = 1.0 / (1.0 + math.exp(-max(-30, min(30, sum(a*b for a,b in zip(w, ft))))))
        sgn = 1.0 if label_pos else -1.0
        mag = (1.0 - p) if label_pos else p
        for j in range(6):
            w[j] += lr * sgn * mag * ft[j]

    for i, r in enumerate(reads):
        seq, t0, t1, nbytes, spec, block, ef, ec, proj, piece, pool = r
        keys = [(block, ef + x, proj, piece) for x in range(ec)]
        sz = max(1, nbytes // max(1, ec))
        fast[i] = all(kk in cache for kk in keys)
        r_spec[0] = spec

        for kk in keys:
            tick[0] += 1
            freq[kk] += 1
            last[kk] = tick[0]
            freq_block[block] += 1
            e = (block, kk[1])
            if e in expert_last:
                g = tick[0] - expert_last[e]
                old = expert_gap.get(e)
                expert_gap[e] = g if old is None else 0.7 * g + 0.3 * old
            else:
                expert_gap[e] = float(8 * HALF)
            expert_last[e] = tick[0]

            if policy == "lrfu":
                G[0] *= d
                s = sh.cur.get(kk, 0.0) + 1.0 / G[0]
                sh.set(kk, s)
            elif policy in ("lfu", "block", "reuse", "learned"):
                sh.set(kk, prio(kk))

            if kk in cache:
                cache.move_to_end(kk)
            else:
                cache[kk] = sz
                used += sz

            if policy == "learned":
                # resolve earliest pending label for this key as positive
                for _ in range(min(4, len(pending))):
                    if not pending:
                        break
                    ent = pending[0]
                    if ent[1] == kk:
                        pending.popleft()
                        perceptron(ent[2], True)
                        break
                    if ent[0] < tick[0] - H:
                        pending.popleft()
                        perceptron(ent[2], False)
                    else:
                        break

        if policy == "learned":
            while pending and pending[0][0] < tick[0] - H:
                ent = pending.popleft()
                perceptron(ent[2], False)
            for kk in keys:
                pending.append((tick[0], kk, list(features(kk)), kk))

        if policy == "lrfu" and G[0] < 1e-6:
            g = G[0]
            sh.rebuild(lambda v: v * g)
            G[0] = 1.0

        while used > C and cache:
            if policy in ("lru", "trace"):
                victim = next(iter(cache))
            elif policy == "lru_anti":
                victim = next(reversed(cache))
            elif policy == "arena":
                victim = None
                for kk in cache:
                    if arena_equiv.get((kk[0], kk[1]), False):
                        victim = kk
                        break
                if victim is None:
                    victim = next(iter(cache))
            elif policy == "sample":
                cand = rng.sample(list(cache), min(8, len(cache)))
                victim = min(cand, key=lambda k: (freq[k], last[k]))
            else:  # lfu/lrfu/block/reuse/learned
                victim = sh.min_key(cache)
                if victim is None:
                    victim = next(iter(cache))
            lru_victim = next(iter(cache))
            vsz = cache.pop(victim)
            used -= vsz
            evb[i] += vsz
            if victim != lru_victim:
                intb[i] += vsz   # a real msync intervention (OS would have evicted lru_victim)
            if policy in ("lfu", "lrfu", "block", "reuse", "learned"):
                sh.remove(victim)

    return dict(fast=fast, evicted_bytes=evb, intervene_bytes=intb, weights=w)


# ---------------------------------------------------------------------------
# arena residency per read
# ---------------------------------------------------------------------------
def build_arena_equiv(data, reads):
    changes = []
    NO_SLOT = 4294967295
    for c in data["claims"]:
        changes.append((c["sequence"], (c["block"], c["expert"]), 1))
        if c["evicted_expert"] != NO_SLOT:
            changes.append((c["sequence"], (c["evicted_block"], c["evicted_expert"]), -1))
    changes.sort()
    arena_now = set()
    ci = 0
    equiv = {}
    for i in sorted(range(len(reads)), key=lambda i: reads[i][0]):
        s = reads[i][0]
        while ci < len(changes) and changes[ci][0] <= s:
            _, k, delta = changes[ci]
            if delta > 0:
                arena_now.add(k)
            else:
                arena_now.discard(k)
            ci += 1
        equiv[(reads[i][5], reads[i][6])] = (reads[i][5], reads[i][6]) in arena_now
    return equiv


# ---------------------------------------------------------------------------
# ARC (standard, byte capacity)
# ---------------------------------------------------------------------------
def run_arc(reads, C):
    T1 = collections.OrderedDict(); T2 = collections.OrderedDict()
    B1 = collections.OrderedDict(); B2 = collections.OrderedDict()
    c = C; p = [0.0]
    fast = [False] * len(reads); evb = [0] * len(reads)
    n1 = n2 = b1sz = b2sz = 0
    cur_ev = [0]

    def ev_t1():
        nonlocal n1, b1sz
        k, v = T1.popitem(last=False); n1 -= v; B1[k] = v; b1sz += v; cur_ev[0] += v
    def ev_t2():
        nonlocal n2, b2sz
        k, v = T2.popitem(last=False); n2 -= v; B2[k] = v; b2sz += v; cur_ev[0] += v

    for i, r in enumerate(reads):
        seq, t0, t1_, nbytes, spec, block, ef, ec, proj, piece, pool = r
        keys = [(block, ef + x, proj, piece) for x in range(ec)]
        sz = max(1, nbytes // max(1, ec))
        fast[i] = all(kk in T1 or kk in T2 for kk in keys)
        cur_ev[0] = 0
        for kk in keys:
            if kk in T1:
                v = T1.pop(kk); n1 -= v; T2[kk] = v; n2 += v
            elif kk in T2:
                T2.move_to_end(kk)
            elif kk in B1:
                b1, b2 = max(1, b1sz), max(1, b2sz)
                p[0] = min(c, p[0] + max(1.0, b2 / b1))
                b1sz -= B1.pop(kk)
                T2[kk] = sz; n2 += sz
            elif kk in B2:
                b1, b2 = max(1, b1sz), max(1, b2sz)
                p[0] = max(0.0, p[0] - max(1.0, b1 / b2))
                b2sz -= B2.pop(kk)
                T2[kk] = sz; n2 += sz
            else:
                T1[kk] = sz; n1 += sz
            while n1 + n2 > c:
                if n1 > 0 and (n1 > p[0] or (kk in B2 and n1 == p[0])):
                    ev_t1()
                elif n2 > 0:
                    ev_t2()
                elif n1 > 0:
                    ev_t1()
                else:
                    break
            while b1sz > c and B1:
                b1sz -= B1.popitem(last=False)[1]
            while b2sz > c and B2:
                b2sz -= B2.popitem(last=False)[1]
        evb[i] = cur_ev[0]
    return fast, evb, dict(arc_p_final_bytes=p[0])


# ---------------------------------------------------------------------------
def summarize_policy(fast, evb, reads, cyc, ncyc):
    s = csim.summarize(fast, reads, cyc, "x")
    dem = sum(reads[i][3] for i in range(len(reads)) if cyc[i] >= 0
              and not reads[i][4] and not fast[i]) / max(1, ncyc) / BYTES_PER_MB
    spec = sum(reads[i][3] for i in range(len(reads)) if cyc[i] >= 0
               and reads[i][4] and not fast[i]) / max(1, ncyc) / BYTES_PER_MB
    ev_mb = sum(evb[i] for i in range(len(reads)) if cyc[i] >= 0) / max(1, ncyc) / BYTES_PER_MB
    return s, dem, spec, ev_mb


def main():
    path = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    t0 = time.time()
    data = csim.load(path)
    spans, passes = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    print("loaded reads=%d cycles=%d (%.1fs)" % (len(reads), ncyc, time.time()-t0), flush=True)

    arena_equiv = build_arena_equiv(data, reads)
    C = 2.5e9
    POLICIES = ["lru", "lfu", "lrfu", "arc", "arena", "reuse", "block",
                "learned", "sample", "lru_anti"]
    results = {}
    for pol in POLICIES:
        if pol == "arc":
            fast, evb, extra = run_arc(reads, C)
            meta = extra
        else:
            res = run_policy(reads, arena_equiv, C, pol)
            fast, evb = res["fast"], res["evicted_bytes"]
            meta = dict(weights=res["weights"])
        s, dem, spec, ev_mb = summarize_policy(fast, evb, reads, cyc, ncyc)
        cost_ms = ev_mb * EVICT_MS_PER_MB
        cycle_serial = s["phys_mb"] / 4.25 + 25.3 + cost_ms
        tok_serial = TAU * 1000.0 / cycle_serial
        tok_overlap = TAU * 1000.0 / (s["phys_mb"] / 4.25 + 25.3)
        gain_share = (BASE_PHYS - s["phys_mb"]) / (BASE_PHYS - BELADY_PHYS)
        results[pol] = dict(
            phys_mb=s["phys_mb"], fast_share=s["fast_share"],
            dem_phys_mb=dem, spec_phys_mb=spec,
            evicted_mb_per_cycle=ev_mb, evict_cost_ms_per_cycle=cost_ms,
            tok_s_serial=tok_serial, tok_s_overlap=tok_overlap,
            tok_s_nocost=tok_overlap,
            belady_gain_share_bytes=gain_share, **meta)
        print("%-9s phys %7.1f  dem %6.1f spec %6.1f  evict %6.1f MB/c (%6.2f ms)"
              "  tok(ser) %6.2f  tok(ovl) %6.2f  gain %+6.1f%%  [%.0fs]" % (
                  pol, s["phys_mb"], dem, spec, ev_mb, cost_ms, tok_serial,
                  tok_overlap, 100*gain_share, time.time()-t0), flush=True)

    # Belady@2.5 oracle sanity via copied oracle.py
    import oracle
    occ = oracle.build_occ(reads)
    fast_bel = oracle.belady_fast(reads, C, occ)
    sb = csim.summarize(fast_bel, reads, cyc, "belady@2.5")
    results["belady_oracle"] = dict(phys_mb=sb["phys_mb"], fast_share=sb["fast_share"],
                                    tok_s_nocost=TAU*1000.0/(sb["phys_mb"]/4.25+25.3))
    print("BELADY@2.5 phys %.1f tok %.2f  [%.0fs]" % (
        sb["phys_mb"], TAU*1000.0/(sb["phys_mb"]/4.25+25.3), time.time()-t0), flush=True)

    # combine best realisable policy with c1-a arena resbias (demand scaled by ratio)
    c1 = json.load(open("c1_result.json"))
    dem0, spec0 = c1["probes"]["dem_phys_mb"], c1["probes"]["spec_phys_mb"]
    ratio = (c1["probes"]["resbias_phys_mb"] - spec0) / dem0
    best = min((p for p in results if p not in ("lru_anti", "belady_oracle")),
               key=lambda p: results[p]["phys_mb"])
    bdem = results[best]["dem_phys_mb"]; bspec = results[best]["spec_phys_mb"]
    comb_phys = bdem * ratio + bspec
    comb_cost = results[best]["evict_cost_ms_per_cycle"]
    results["combined_resbias"] = dict(base_policy=best, arena_resbias_ratio=ratio,
        phys_mb=comb_phys,
        tok_s_serial=TAU*1000.0/(comb_phys/4.25+25.3+comb_cost),
        tok_s_overlap=TAU*1000.0/(comb_phys/4.25+25.3),
        belady_gain_share_bytes=(BASE_PHYS-comb_phys)/(BASE_PHYS-BELADY_PHYS))

    out = dict(trace=path, nreads=len(reads), ncycles=ncyc, C_gb=2.5,
               tau=TAU, evict_us_per_mb=30.0, base_phys_mb=BASE_PHYS,
               belady_phys_mb=BELADY_PHYS, results=results)
    if outpath:
        open(outpath, "w").write(json.dumps(out, indent=1))
    print("DONE %.0fs" % (time.time()-t0), flush=True)


if __name__ == "__main__":
    main()
