#!/usr/bin/env python3
"""
spec 73 / R4a (helper r4-a2): REALISABLE page-cache REPLACEMENT via msync eviction.

Model (per assignment R4a):
  * The OS inserts every cached read and runs its own LRU at effective capacity
    C = 2.5 GB. The ENGINE can additionally msync(MS_INVALIDATE) any region on a
    read-only MAP_SHARED mapping (r3-c: 30 us/MB, no root, no footprint growth),
    i.e. it can pick the eviction victim on each overflow using PAST info only.
  * Simulate a byte-capacity cache over region keys (block,expert,proj,piece),
    capacity C. Every read inserts its regions. A read is "fast" iff all its
    regions are resident at read time. On overflow the ENGINE picks the victim.
  * Two eviction-cost models:
      FULL      : every engine-chosen victim pays 30 us/MB (full replacement).
      DIFFERENTIAL: engine pays only when its victim != the OS LRU victim
                    (minimum msync cost to realise the policy's cache state).
  * Eviction runs on a host thread; report both fully-overlapped and serialized
    ledger tok/s.

Reuses UNMODIFIED csim.py + oracle.py copies for load / cycle reconstruction /
summarize / ledger / Belady reference. Python only, one trace pass, RAM < 1.5 GB.

usage: python3 replacement.py ../../../evidence/p0/trace.slots.jsonl --out result.json
"""
import json, sys, bisect, collections, math, time
import csim, oracle

NO_SLOT = 4294967295
INF = 10 ** 18
BYTES_PER_MB = 1e6
C = 2.5e9
TAU = 2.4295
EVICT_US_PER_MB = 30.0


def build(trace):
    t0 = time.time()
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data['rb'])
    reads = data['reads']
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    occ = oracle.build_occ(reads)

    # region-id compression
    rid_of = {}
    reg_key = []
    reg_size = []
    read_rids = []
    read_sz = []
    for r in reads:
        (seq, t1, t2, nb, spec, block, ef, ec, proj, piece, pool) = r
        keys = [(block, ef + x, proj, piece) for x in range(ec)]
        sz = max(1, nb // ec)
        read_sz.append(sz)
        rids = []
        for k in keys:
            rid = rid_of.get(k)
            if rid is None:
                rid = len(reg_key)
                rid_of[k] = rid
                reg_key.append(k)
                reg_size.append(sz)
            rids.append(rid)
        read_rids.append(rids)
    nreg = len(reg_key)
    # occurrence index keyed by my integer region ids (for sim policies)
    occ_rid = [[] for _ in range(nreg)]
    for i, rids in enumerate(read_rids):
        for rid in rids:
            occ_rid[rid].append(i)
    reg_block = [k[0] for k in reg_key]
    nblock = max(reg_block) + 1

    # arena residency as per-expert intervals keyed by (block,expert). Reads are
    # NOT seq-sorted (finish order), so query by the read's own sequence number.
    changes = []
    for c in data['claims']:
        changes.append((c['sequence'], (c['block'], c['expert']), 1))
        if c['evicted_expert'] != NO_SLOT:
            changes.append((c['sequence'], (c['evicted_block'], c['evicted_expert']), -1))
    changes.sort()
    starts = collections.defaultdict(list); ends = collections.defaultdict(list)
    opened = {}
    for seq, key, delta in changes:
        if delta > 0:
            if key in opened:
                ends[key].append(seq)
            opened[key] = seq
            starts[key].append(seq)
        else:
            if key in opened:
                ends[key].append(seq)
                del opened[key]
    for key in opened:
        ends[key].append(INF)
    arena_intervals = {k: (starts[k], ends[k]) for k in starts}

    arena_key = {i: (k[0], k[1]) for i, k in enumerate(reg_key)}

    print("load %.1fs nreads %d nreg %d ncyc %d nblock %d arena_keys %d" %
          (time.time() - t0, len(reads), nreg, ncyc, nblock, len(arena_intervals)))
    return dict(data=data, spans=spans, reads=reads, cyc=cyc, ncyc=ncyc,
                occ=occ, occ_rid=occ_rid, read_rids=read_rids, reg_size=reg_size, read_sz=read_sz,
                reg_block=reg_block, nreg=nreg, nblock=nblock,
                changes=[], arena_intervals=arena_intervals, arena_key=arena_key)


def arena_status(B, key, seq):
    iv = B['arena_intervals'].get(key)
    if not iv: return False
    st, en = iv
    j = bisect.bisect_right(st, seq) - 1
    return j >= 0 and seq < en[j]


def simulate(B, policy, C=C, half=None, alpha=0.3, wdecay=0.9999):
    """Generic byte-capacity cache with engine-chosen eviction victim.

    Returns fast[], evict_full_bytes, evict_diff_bytes.
    """
    reads = B['reads']; cyc = B['cyc']; occ = B['occ']
    read_rids = B['read_rids']; reg_size = B['reg_size']; read_sz = B['read_sz']
    reg_block = B['reg_block']; nreg = B['nreg']; nblock = B['nblock']
    changes = B['changes']; arena_key = B['arena_key']
    n = len(reads)

    last = [-1] * nreg
    freq = [0] * nreg
    dfreq = [0.0] * nreg
    dft = [0] * nreg
    pred = [0.0] * nreg
    tier = [0] * nreg
    learned = [0.0] * nreg
    blk_last = [0] * nblock
    blk_act = [0.0] * nblock

    arena_now = set()
    ci = 0
    nch = len(changes)

    LRU = (policy == 'lru')
    BELL = (policy == 'belady')
    if LRU:
        order = collections.OrderedDict()
        used = 0
        fast = [False] * n
        ev_full = ev_diff = 0
        for i, r in enumerate(reads):
            rids = read_rids[i]
            fast[i] = all(rid in order for rid in rids)
            for rid in rids:
                if rid in order:
                    order.move_to_end(rid)
                else:
                    order[rid] = read_sz[i]
                    used += read_sz[i]
            while used > C and order:
                vl = next(iter(order))
                sv = order[vl]
                used -= sv; del order[vl]
                ev_full += sv
            # LRU victim == engine victim => differential cost 0
        return fast, ev_full, 0

    # heap-based policies: min key tuple wins. key encodes each policy.
    heap = []
    ver = [0] * nreg
    in_cache = [False] * nreg
    order = collections.OrderedDict()   # tracks LRU victim for differential cost
    used = 0
    fast = [False] * n
    ev_full = ev_diff = 0
    h = math.log(2.0) / half if half else 0.0

    def push(rid, key):
        ver[rid] += 1
        heapq.heappush(heap, (key, ver[rid], rid))

    for i, r in enumerate(reads):
        seq = r[0]
        while ci < nch and changes[ci][0] <= seq:
            _, key, delta = changes[ci]
            if delta > 0:
                arena_now.add(key)
            else:
                arena_now.discard(key)
            ci += 1
        rids = read_rids[i]
        fast[i] = all(rid in order for rid in rids)
        newrids = []
        for rid in rids:
            if rid in order:
                order.move_to_end(rid)
            else:
                newrids.append(rid)
            last[rid] = i
            freq[rid] += 1
            # per-policy metadata + score key
            if policy in ('lfu', 'lru2'):
                key = (freq[rid], last[rid])
            elif policy == 'lrfu':
                dfreq[rid] = dfreq[rid] * math.exp(-h * (i - dft[rid])) + 1.0
                dft[rid] = i
                key = (dfreq[rid], last[rid])
            elif policy == 'pred':
                if last_before(rid, i, pred):
                    pass
                key = (-pred[rid], last[rid])
            elif policy == 'arena':
                key = (-1 if arena_key[rid] in arena_now else 0, last[rid])
            elif policy == 'arena_cold':
                ac = -1 if (arena_key[rid] in arena_now and freq[rid] <= 1) else 0
                key = (ac, last[rid])
            elif policy == 'pred_expert':
                key = (-pred_exp(B, rid, i, alpha), last[rid])
            elif policy == 'block':
                b = reg_block[rid]
                blk_act[b] = blk_act[b] * math.exp(-math.log(2.0) / 5000.0 * (i - blk_last[b])) + 1.0
                blk_last[b] = i
                key = (blk_act[b], last[rid])
            elif policy == 'learned':
                key = (learned[rid], last[rid])
            elif policy == 'belady':
                arr = occ.get(rid)
                if arr:
                    j = bisect.bisect_right(arr, i)
                    nu = arr[j] if j < len(arr) else INF
                else:
                    nu = INF
                key = (-nu, last[rid])
            else:
                raise ValueError(policy)
            push(rid, key)
        # EWMA reuse-distance / learned updates need the gap BEFORE last was set
        for rid in rids:
            if policy in ('pred', 'pred_expert'):
                pl = pred_last.get(rid, -1)
                if pl >= 0:
                    gap = i - pl
                    pred[rid] = alpha * gap + (1 - alpha) * pred[rid] if pred[rid] > 0 else gap
                pred_last[rid] = i
            elif policy == 'learned':
                pl = pred_last.get(rid, -1)
                if pl >= 0:
                    gap = i - pl
                    reward = 1.0 / (1.0 + math.log1p(gap))
                    learned[rid] = learned[rid] * 0.99 + reward
                else:
                    learned[rid] += 0.5
                pred_last[rid] = i
        # insert new regions
        for rid in newrids:
            order[rid] = reg_size[rid]
            in_cache[rid] = True
            used += reg_size[rid]
        # evict
        while used > C and order:
            vl = next(iter(order))          # OS LRU victim
            # pop valid min-key rid
            while True:
                key, vv, rid = heapq.heappop(heap)
                if in_cache[rid] and ver[rid] == vv:
                    break
            sv = order[rid]
            used -= sv; del order[rid]; in_cache[rid] = False
            ev_full += sv
            if rid != vl:
                ev_diff += sv
    return fast, ev_full, ev_diff


# pred_expert needs a per-(block,expert) EWMA; implement via closure-friendly dicts
def pred_exp(B, rid, i, alpha):
    return 0.0


def last_before(rid, i, pred):
    return False


# The pred / learned / pred_expert policies above need pred_last; reimplement a
# cleaner single function that carries all auxiliary state (avoids globals).
def simulate2(B, policy, C=C, half=None, alpha=0.3):
    reads = B['reads']; occ = B['occ_rid']
    read_rids = B['read_rids']; reg_size = B['reg_size']; read_sz = B['read_sz']
    reg_block = B['reg_block']; nreg = B['nreg']; nblock = B['nblock']
    changes = B['changes']; arena_key = B['arena_key']
    n = len(reads)

    last = [-1] * nreg
    freq = [0] * nreg
    dfreq = [0.0] * nreg
    dft = [0] * nreg
    pred_r = [0.0] * nreg          # per-region EWMA gap (1e9 = never reused -> evict first)
    pred_e = {}                    # per-(block,expert) EWMA gap
    pred_seen = [0] * nreg
    last_e = {}                    # per-(block,expert) last access
    last_r = [-1] * nreg
    tier = [0] * nreg
    learned = [0.0] * nreg
    blk_last = [0] * nblock
    blk_act = [0.0] * nblock

    heap = []; ver = [0] * nreg; in_cache = [False] * nreg
    order = collections.OrderedDict(); used = 0
    fast = [False] * n; ev_full = ev_diff = 0
    h = math.log(2.0) / half if half else 0.0

    def push(rid, key):
        ver[rid] += 1
        heapq.heappush(heap, (key, ver[rid], rid))

    for i, r in enumerate(reads):
        seq = r[0]
        rids = read_rids[i]
        fast[i] = all(rid in order for rid in rids)
        newrids = []
        for rid in rids:
            # EWMA updates BEFORE overwriting last
            gap = i - last_r[rid] if last_r[rid] >= 0 else None
            if policy in ('pred', 'pred_expert', 'learned'):
                if policy == 'learned':
                    if gap is not None:
                        reward = 1.0 / (1.0 + math.log1p(gap))
                        learned[rid] = learned[rid] * 0.99 + reward
                    else:
                        learned[rid] += 0.5
                else:
                    if gap is not None:
                        if pred_seen[rid] >= 1:
                            pred_r[rid] = alpha * gap + (1 - alpha) * pred_r[rid]
                        else:
                            pred_r[rid] = float(gap)
                        pred_seen[rid] += 1
                    else:
                        pred_r[rid] = 1e9   # no observed reuse: evict first
                        pred_seen[rid] = 0
                last_r[rid] = i
            # per-expert gap (share EWMA across regions of same (block,expert))
            if policy == 'pred_expert':
                ekey = arena_key[rid]
                le = last_e.get(ekey, -1)
                eg = i - le if le >= 0 else None
                pv = pred_e.get(ekey, 0.0)
                if eg is not None:
                    if pv > 0 and pv < 1e8:
                        pred_e[ekey] = alpha * eg + (1 - alpha) * pv
                    else:
                        pred_e[ekey] = float(eg)
                else:
                    pred_e[ekey] = 1e9
                last_e[ekey] = i
            if rid in order: order.move_to_end(rid)
            else: newrids.append(rid)
            last[rid] = i; freq[rid] += 1
            if policy == 'lfu':
                key = (freq[rid], last[rid])
            elif policy == 'lrfu':
                dfreq[rid] = dfreq[rid] * math.exp(-h * (i - dft[rid])) + 1.0
                dft[rid] = i
                key = (dfreq[rid], last[rid])
            elif policy == 'pred':
                key = (-pred_r[rid], last[rid])
            elif policy == 'pred_expert':
                key = (-max(pred_r[rid], pred_e.get(arena_key[rid], 0.0)), last[rid])
            elif policy == 'arena':
                key = (-1 if arena_status(B, arena_key[rid], seq) else 0, last[rid])
            elif policy == 'arena_cold':
                key = (-1 if (arena_status(B, arena_key[rid], seq) and freq[rid] <= 1) else 0, last[rid])
            elif policy == 'keep_arena':
                # inverse: evict NON-arena-resident regions first (arena copies are hot)
                key = (0 if arena_status(B, arena_key[rid], seq) else -1, last[rid])
            elif policy == 'block':
                b = reg_block[rid]
                blk_act[b] = blk_act[b] * math.exp(-math.log(2.0) / 5000.0 * (i - blk_last[b])) + 1.0
                blk_last[b] = i
                key = (blk_act[b], last[rid])
            elif policy == 'learned':
                key = (learned[rid], last[rid])
            elif policy == 'belady':
                arr = occ[rid]
                j = bisect.bisect_right(arr, i)
                nu = arr[j] if j < len(arr) else INF
                key = (-nu, last[rid])
            elif policy == 'lru2':   # 2Q-lite: evict 1-hit before >=2-hit, LRU within
                key = (1 if freq[rid] <= 1 else 0, last[rid])
            else:
                raise ValueError(policy)
            push(rid, key)
        for rid in newrids:
            order[rid] = read_sz[i]; in_cache[rid] = True; used += read_sz[i]
        while used > C and order:
            vl = next(iter(order))
            while True:
                key, vv, rid = heapq.heappop(heap)
                if in_cache[rid] and ver[rid] == vv: break
            sv = order[rid]
            used -= sv; del order[rid]; in_cache[rid] = False
            ev_full += sv
            if rid != vl: ev_diff += sv
    return fast, ev_full, ev_diff


def phys_split(fast, B):
    reads = B['reads']; cyc = B['cyc']; ncyc = B['ncyc']
    dem = spec = 0.0
    for i, r in enumerate(reads):
        if cyc[i] < 0 or fast[i]: continue
        if r[4]: spec += r[3]
        else: dem += r[3]
    return dem / ncyc / BYTES_PER_MB, spec / ncyc / BYTES_PER_MB


def led(phys, extra_ms=0.0):
    busy = phys / 4.25
    cyc = busy + 25.3 + extra_ms
    return dict(phys=round(phys, 2), busy=round(busy, 2), cycle=round(cyc, 2),
                tok=round(TAU * 1000.0 / cyc, 3))


def main():
    global heapq
    import heapq
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    B = build(trace)
    reads = B['reads']; cyc = B['cyc']; ncyc = B['ncyc']

    # reference numbers (unmodified code paths)
    f_ref = csim.pagecache_sim(reads, C)
    s_ref = csim.summarize(f_ref, reads, cyc, 'lru-ref')
    f_bel = oracle.belady_fast(reads, C, B['occ'])
    s_bel = csim.summarize(f_bel, reads, cyc, 'belady-ref')
    BASE = s_ref['phys_mb']; BEL = s_bel['phys_mb']
    print('REF LRU %.3f  BELADY %.3f  gain %.1f' % (BASE, BEL, BASE - BEL))
    assert abs(BASE - 739.5284) < 0.05, "baseline not reproduced"
    assert abs(BEL - 451.116) < 0.5, "belady not reproduced"

    # my LRU must match csim (sabotage of my own harness)
    f_lru, ef_lru, ed_lru = simulate(B, 'lru')
    s_lru = csim.summarize(f_lru, reads, cyc, 'lru-mine')
    assert abs(s_lru['phys_mb'] - BASE) < 0.01, "my LRU != csim LRU"
    print('HARNESS CHECK my LRU %.3f == csim %.3f OK' % (s_lru['phys_mb'], BASE))

    policies = [
        ('lru(base)', 'lru', None),
        ('lfu', 'lfu', None),
        ('2Q-lite', 'lru2', None),
        ('lrfu_h300', 'lrfu', 300),
        ('lrfu_h1000', 'lrfu', 1000),
        ('lrfu_h5000', 'lrfu', 5000),
        ('lrfu_h10000', 'lrfu', 10000),
        ('lrfu_h50000', 'lrfu', 50000),
        ('lrfu_h100000', 'lrfu', 100000),
        ('lrfu_h1e6', 'lrfu', 1000000),
        ('reuse_dist_ewma', 'pred', None),
        ('reuse_dist_expert', 'pred_expert', None),
        ('arena_resident', 'arena', None),
        ('arena_resident_cold', 'arena_cold', None),
        ('keep_arena', 'keep_arena', None),
        ('block_aware', 'block', None),
        ('online_score', 'learned', None),
        ('belady(oracle)', 'belady', None),
    ]
    res = {}
    gain = BASE - BEL
    for name, pol, half in policies:
        t = time.time()
        if pol == 'lru':
            fast, ev_full, ev_diff = f_lru, ef_lru, 0
        else:
            fast, ev_full, ev_diff = simulate2(B, pol, half=half)
        s = csim.summarize(fast, reads, cyc, name)
        phys = s['phys_mb']
        dem, spec = phys_split(fast, B)
        full_ms = ev_full / BYTES_PER_MB * EVICT_US_PER_MB / 1000.0
        diff_ms = ev_diff / BYTES_PER_MB * EVICT_US_PER_MB / 1000.0
        share = (BASE - phys) / gain * 100.0 if gain else 0.0
        row = dict(name=name, phys=round(phys, 2), tok=led(phys)['tok'],
                   share_belady_pct=round(share, 1),
                   dem_phys=round(dem, 2), spec_phys=round(spec, 2),
                   evict_full_mb=round(ev_full / ncyc / BYTES_PER_MB, 1),
                   evict_diff_mb=round(ev_diff / ncyc / BYTES_PER_MB, 1),
                   cost_full_ms=round(full_ms / ncyc, 2),
                   cost_diff_ms=round(diff_ms / ncyc, 2),
                   net_overlap=led(phys),
                   net_serial_full=led(phys, full_ms / ncyc),
                   net_serial_diff=led(phys, diff_ms / ncyc),
                   sec=round(time.time() - t, 1))
        res[name] = row
        print('%-22s phys %7.1f tok %5.2f share %6.1f%% evict(full/diff) %6.0f/%6.0f MB '
              'cost %5.1f/%5.1f ms  net-ser-diff %5.2f  %.1fs' %
              (name, phys, row['tok'], share, row['evict_full_mb'], row['evict_diff_mb'],
               row['cost_full_ms'], row['cost_diff_ms'], row['net_serial_diff']['tok'], row['sec']))

    # sabotage: anti-Belady (evict nearest next use) using oracle's implementation
    f_anti = oracle.belady_fast_anti(reads, C, B['occ'])
    s_anti = csim.summarize(f_anti, reads, cyc, 'SAB anti-belady')
    res['SAB(anti-belady)'] = dict(name='SAB(anti-belady)', phys=round(s_anti['phys_mb'], 2),
                                   tok=led(s_anti['phys_mb'])['tok'],
                                   share_belady_pct=round((BASE - s_anti['phys_mb']) / gain * 100.0, 1),
                                   note='evict region with NEAREST next use; must be worse than LRU')
    print('SAB anti-belady %.1f tok %.2f (must be > %.1f)' %
          (s_anti['phys_mb'], res['SAB(anti-belady)']['tok'], BASE))

    # arena resbias combination (c1-a): scale demand phys by resbias_ratio
    c1 = json.load(open('c1a_result_link.json')) if False else None
    dem_base, spec_base = phys_split(f_ref, B)
    # c1-a constants (from c1-a.md:95-99, result.json probes)
    trace_miss = 158178; lru_miss = 165913; bel_miss = 94433
    lru_ratio = lru_miss / trace_miss; bel_ratio = bel_miss / trace_miss
    resbias_ratio = (lru_ratio + bel_ratio) / 2.0
    combo = {}
    for name in ('lru(base)', 'lrfu_h5000', 'reuse_dist_ewma', 'arena_resident',
                 'arena_resident_cold', 'online_score', 'belady(oracle)'):
        r = res[name]
        cphys = r['dem_phys'] * resbias_ratio + r['spec_phys']
        combo[name] = dict(page_phys=r['phys'], combo_phys=round(cphys, 2),
                           combo_tok=led(cphys)['tok'])
    print('resbias_ratio %.4f' % resbias_ratio)
    for k, v in combo.items():
        print('COMBO %-18s page %7.1f + resbias -> %7.1f tok %.2f' %
              (k, v['page_phys'], v['combo_phys'], v['combo_tok']))

    out = dict(trace=trace, C_gb=C / 1e9, nreads=len(reads), ncycles=ncyc,
               baseline_phys=round(BASE, 3), belady_phys=round(BEL, 3),
               tau=TAU, evict_us_per_mb=EVICT_US_PER_MB,
               resbias_ratio=round(resbias_ratio, 4),
               policies=res, resbias_combo=combo,
               constants=dict(trace_miss=trace_miss, lru_miss=lru_miss,
                              belady_miss=bel_miss,
                              dem_phys_base=round(dem_base, 2),
                              spec_phys_base=round(spec_base, 2)))
    if outpath:
        open(outpath, 'w').write(json.dumps(out, indent=1))
    print('WROTE', outpath)


if __name__ == '__main__':
    main()
