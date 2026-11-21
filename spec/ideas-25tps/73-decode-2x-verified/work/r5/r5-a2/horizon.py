#!/usr/bin/env python3
"""R5 horizon-limited Belady simulator (math mode, spec 73).

Copied harness: csim.py, oracle.py, joint_oracle.py (unmodified).

Definitions (documented so gates are auditable):

  The guesser sits at read index i (decode cycle c(i)).  It is allowed to know
  the future uses of region keys that fall inside a visibility window.  The
  window is expressed as a READ-INDEX cut-off horizon_idx(i,H):

    H=0        -> horizon_idx = i+1            (NOTHING visible: pure LRU)
    within     -> horizon_idx = start(cycle c+1)  (rest of CURRENT cycle only)
    H>=1       -> horizon_idx = start(cycle c+H+1) (next H cycles, current excluded)
    H=inf      -> horizon_idx = n              (ALL real future uses visible)

  A cached key whose next real/predicted use nu >= horizon_idx is "unseen in
  the window" (set A); otherwise it is "seen" (set B).  Eviction victim:
    if A non-empty: LRU among A (smallest last-touch);
    else:           Belady among B (largest nu = farthest next use).
  Because A contains the largest nu values, a single priority
      pri(k) = last_touch(k)          if nu>=horizon_idx   (A)
             = BIG - nu(k)           otherwise            (B)
  with BIG >> n reproduces the rule: min-priority key is the victim.  Ties in
  nu (same nu value) are broken by version (insertion order), matching
  oracle.belady_fast's heap.

  H=0 -> all keys A -> LRU.  H=inf -> only never-used keys A (evicted first,
  LRU among them) -> identical to oracle.belady_fast.  Gates check both.
"""
import bisect, collections, heapq, random

INF = 10 ** 18
BIG = 10 ** 18 + 10 ** 7


def build_cycle_info(reads, cyc, ncyc):
    """cycle_start[j] = first read index of decode cycle j (j=0..ncyc-1);
    cycle_start[ncyc] = n.  Reads outside decode spans (cyc<0) are clamped to
    cycle 0 for horizon purposes (they are prefill / inter-cycle traffic)."""
    n = len(reads)
    clamped = [c if c >= 0 else 0 for c in cyc]
    starts = [-1] * (ncyc + 1)
    cur = 0
    for i, c in enumerate(clamped):
        while cur <= c and cur <= ncyc:
            if starts[cur] < 0:
                starts[cur] = i
            cur += 1
    if starts[0] < 0:
        starts[0] = 0
    for j in range(1, ncyc + 1):
        if starts[j] < 0:
            starts[j] = n
    return starts, clamped


def region_keys(r):
    (seq, t0, t1, nb, spec, block, ef, ec, proj, piece, pool) = r
    return [(block, ef + x, proj, piece) for x in range(ec)], max(1, nb // ec)


def build_occ(reads):
    occ = collections.defaultdict(list)
    for i, r in enumerate(reads):
        keys, _ = region_keys(r)
        for k in keys:
            occ[k].append(i)
    return occ


def window(i, H, mode, starts, clamped, n, ncyc, shift=None):
    """Return (lo, hi): a key's next use nu is VISIBLE iff lo <= nu < hi.
    Default windows are cumulative from now (lo=0); `shift` selects a single
    WRONG cycle band [start(c+H+shift), start(c+H+shift+1)) for sabotage."""
    if shift is not None:
        c = clamped[i]
        j = c + H + shift
        lo = starts[j] if j < ncyc else n
        hi = starts[j + 1] if j + 1 < ncyc else n
        return lo, hi
    hi = horizon_idx(i, H, mode, starts, clamped, n, ncyc)
    return 0, hi


def horizon_idx(i, H, mode, starts, clamped, n, ncyc):
    if mode == 'inf' or H == 'inf':
        return n
    if H == 0 and mode != 'within':
        return i + 1                      # nothing visible -> LRU
    c = clamped[i]
    if mode == 'within':
        j = c + 1
    else:
        j = c + H + 1
    return starts[j] if j < ncyc else n


def pri(nu, last_touch, lo, hi):
    # VISIBLE (lo<=nu<hi) -> set B: Belady priority BIG-nu (min = farthest).
    # UNSEEN -> set A: LRU priority last_touch (min = oldest).  A always wins.
    return (BIG - nu) if (lo <= nu < hi) else last_touch


def pagecache_horizon(reads, occ, C, starts, clamped, ncyc, H, mode='finite',
                      shift=None):
    """Belady-family page cache with a horizon-limited victim rule.

    Returns fast[] (bool per read).  `occ` may be a perturbed (predicted) map.
    `shift` (int) sabotages by using the WRONG cycle's use-set.
    """
    n = len(reads)
    cache = {}                  # key -> [size, nu, version, last_touch]
    heap = []
    used = 0
    ver = [0]
    fast = [False] * n
    for i, r in enumerate(reads):
        keys, sz = region_keys(r)
        # hit test BEFORE any update
        fast[i] = all(k in cache for k in keys)
        lo, hi = window(i, H, mode, starts, clamped, n, ncyc, shift)
        for k in keys:
            arr = occ.get(k)
            if arr:
                p = bisect.bisect_right(arr, i)
                nu = arr[p] if p < len(arr) else INF
            else:
                nu = INF
            if k in cache:
                e = cache[k]
                e[1] = nu
                ver[0] += 1
                e[2] = ver[0]
                e[3] = i
            else:
                ver[0] += 1
                cache[k] = [sz, nu, ver[0], i]
                used += sz
            heapq.heappush(heap, (pri(nu, i, lo, hi), ver[0], k))
        while used > C and cache:
            while True:
                p, vv, kk = heapq.heappop(heap)
                e = cache.get(kk)
                if e is None or e[2] != vv:
                    continue                       # stale version
                curp = pri(e[1], e[3], lo, hi)
                if curp != p:
                    heapq.heappush(heap, (curp, vv, kk))
                    continue
                break
            used -= e[0]
            del cache[kk]
    return fast


def phys_split(fast, reads, cyc, lo=None, hi=None):
    """Physical MB/cycle split demand/spec over decode cycles.  If lo/hi are
    given, restrict to decode cycles lo <= c < hi."""
    dp = sp = 0.0
    ncyc_used = 0
    seen = set()
    for i in range(len(reads)):
        c = cyc[i]
        if c < 0:
            continue
        if lo is not None and (c < lo or c >= hi):
            continue
        seen.add(c)
        if fast[i]:
            continue
        if reads[i][4]:
            sp += reads[i][3]
        else:
            dp += reads[i][3]
    ncyc_used = len(seen) if seen else 1
    return dp / ncyc_used / 1e6, sp / ncyc_used / 1e6, ncyc_used


def arena_horizon(data, spans, ncyc, H, mode='finite', upcoming_override=None,
                  shift=None):
    """Arena replay with horizon-limited victim rule.  Returns (misses, hits).

    Route stream from csim.ordered_decode_routes; each route has a cycle index.
    Candidate keys are (block,expert) demand keys per pool.  A lazy min-heap per
    pool (priority = last_touch if unseen-in-window else BIG-nu) keeps this O(n log n).
    """
    import csim
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)   # (seq, block, route, cycle)
    nrt = len(routes)
    block_pool = {}
    for pool, (slots, ab, blocks) in data['pools'].items():
        for b in blocks:
            block_pool[b] = pool
    cap = {p: data['pools'][p][0] for p in data['pools']}
    if upcoming_override is None:
        upcoming = collections.defaultdict(list)
        for idx, (_, b, route, cyc) in enumerate(routes):
            for key in dsets.get(route, ()):
                upcoming[key].append(idx)
    else:
        upcoming = upcoming_override
    # cycle start in ROUTE index space
    rstarts = [-1] * (ncyc + 1)
    cur = 0
    rclamped = [c if c >= 0 else 0 for (_, _, _, c) in routes]
    for i, c in enumerate(rclamped):
        while cur <= c and cur <= ncyc:
            if rstarts[cur] < 0:
                rstarts[cur] = i
            cur += 1
    for j in range(ncyc + 1):
        if rstarts[j] < 0:
            rstarts[j] = nrt

    def rwband(now):
        if shift is not None:
            c = rclamped[now]
            j = c + H + shift
            lo = rstarts[j] if j < ncyc else nrt
            hi = rstarts[j + 1] if j + 1 < ncyc else nrt
            return lo, hi
        if mode == 'inf' or H == 'inf':
            return 0, nrt
        if H == 0 and mode != 'within':
            return 0, now + 1
        c = rclamped[now]
        j = c + 1 if mode == 'within' else c + H + 1
        return 0, (rstarts[j] if j < ncyc else nrt)

    # resident[pool][key] = [last_touch, nu, version]
    resident = {p: {} for p in cap}
    heaps = {p: [] for p in cap}
    ver = [0]
    hits = misses = 0
    for ridx, (_, b, route, cyc) in enumerate(routes):
        pool = block_pool.get(b, 0)
        res = resident[pool]
        hp = heaps[pool]
        lohi = rwband(ridx)
        miss_keys = []
        for key in sorted(dsets.get(route, ())):
            if key in res:
                touch = ridx
                e = res[key]
                e[0] = touch
                arr = upcoming.get(key, ())
                pp = bisect.bisect_right(arr, ridx)
                e[1] = arr[pp] if pp < len(arr) else INF
                ver[0] += 1
                e[2] = ver[0]
                heapq.heappush(hp, (pri(e[1], e[0], lohi[0], lohi[1]), ver[0], key))
                hits += 1
            else:
                miss_keys.append(key)
                misses += 1
        for key in miss_keys:
            if len(res) >= cap[pool]:
                while hp:
                    p, vv, kk = heapq.heappop(hp)
                    e = res.get(kk)
                    if e is None or e[2] != vv:
                        continue
                    curp = pri(e[1], e[0], lohi[0], lohi[1])
                    if curp != p:
                        heapq.heappush(hp, (curp, vv, kk))
                        continue
                    del res[kk]
                    break
            arr = upcoming.get(key, ())
            pp = bisect.bisect_right(arr, ridx)
            nu = arr[pp] if pp < len(arr) else INF
            ver[0] += 1
            res[key] = [ridx, nu, ver[0]]
            heapq.heappush(hp, (pri(nu, ridx, lohi[0], lohi[1]), ver[0], key))
    return misses, hits
