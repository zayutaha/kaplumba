#!/usr/bin/env python3
"""
spec 73 / R2d — ORACLE CEILING (impossibility test), math mode.

Reuses the calibrated csim.py (copied next to this file, unmodified) for trace
loading / cycle reconstruction / summarize / ledger. Adds:

  * belady_fast(reads, C): optimal (Belady/MIN) replacement over a UNIFIED
    byte-capacity cache of region keys (block,expert,projection,piece).
    Every read whose regions are all resident is served without an SSD byte;
    otherwise the full read bytes count as physical (identical accounting to
    csim.pagecache_sim, so the C=2.5 sanity check is directly comparable).

  * compulsory floor: Belady with C=infinity (each region read from SSD once).

  * sabotages: (a) shuffle expert ids within block, (b) effective capacity
    equal to the calibrated 2.5 GB instead of the oracle 9.52 GB,
    (c) anti-Belady (evict nearest next use).

Usage:
  python3 work/r2/r2-d/oracle.py work/c1/c1-a/../.../trace.slots.jsonl \
      --out work/r2/r2-d/oracle_result.json

No model load, no build, no engine run. Python analysis only.
"""
import json, sys, bisect, heapq, random, collections
import csim

INF = 10 ** 18
BYTES_PER_MB = 1e6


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


def shuffle_reads(reads, seed=1234):
    """Assign each read a fresh random expert id from its block (destroys the
    identity->region association; a sabotage of the cache model)."""
    rng = random.Random(seed)
    ex_by_block = collections.defaultdict(set)
    for r in reads:
        ex_by_block[r[5]].add(r[6])
    ex_by_block = {b: sorted(s) for b, s in ex_by_block.items()}
    out = []
    for r in reads:
        rr = list(r)
        rr[6] = rng.choice(ex_by_block[r[5]])
        out.append(tuple(rr))
    return out


def belady_fast(reads, C, occ=None):
    """Belady (optimal) replacement over region keys, capacity C bytes.

    fast[i] = True iff every region of read i is resident when it is issued.
    C=None -> infinite cache (compulsory-miss floor).
    """
    if occ is None:
        occ = build_occ(reads)
    # cache[key] = [size, nextuse, version]
    cache = {}
    heap = []                 # (-nextuse, version, key)
    used = 0
    ver = [0]
    fast = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, sz = region_keys(r)
        # hit test BEFORE any update
        fast[i] = all(k in cache for k in keys)
        # compute next use of each key AFTER current read i, then insert/touch
        for k in keys:
            arr = occ.get(k)
            if arr:
                j = bisect.bisect_right(arr, i) - 1
                nu = arr[j + 1] if (j + 1 < len(arr)) else INF
            else:
                nu = INF
            if k in cache:
                cache[k][1] = nu
                ver[0] += 1
                cache[k][2] = ver[0]
                heapq.heappush(heap, (-nu, ver[0], k))
            else:
                cache[k] = [sz, nu, 0]
                ver[0] += 1
                cache[k][2] = ver[0]
                used += sz
                heapq.heappush(heap, (-nu, ver[0], k))
        # evict until within capacity (C=None => never evict)
        if C is not None:
            while used > C and cache:
                negnu, vv, kk = heapq.heappop(heap)
                cur = cache.get(kk)
                if cur is None or cur[1] != -negnu or cur[2] != vv:
                    continue                      # stale heap entry
                used -= cur[0]
                del cache[kk]
    return fast


def belady_fast_anti(reads, C, occ=None):
    """Sabotage: evict the region whose next use is NEAREST (worst policy).
    Small cache so eviction actually happens; uses a sorted scan (slow but
    only run on a reduced capacity for the sabotage)."""
    if occ is None:
        occ = build_occ(reads)
    cache = {}                 # key -> [size, nextuse]
    used = 0
    fast = [False] * len(reads)
    for i, r in enumerate(reads):
        keys, sz = region_keys(r)
        fast[i] = all(k in cache for k in keys)
        for k in keys:
            arr = occ.get(k)
            j = bisect.bisect_right(arr, i) - 1 if arr else -1
            nu = arr[j + 1] if (arr and j + 1 < len(arr)) else INF
            cache[k] = [sz, nu]
            used += sz
        while used > C and cache:
            # find min next-use (nearest) -> the WORST victim
            vk = min(cache, key=lambda k: cache[k][1])
            used -= cache[vk][0]
            del cache[vk]
    return fast


def ledger(phys_mb, rate, idle_ms, tau):
    busy = phys_mb / rate
    cyc = busy + idle_ms
    return dict(phys_mb=phys_mb, rate=rate, idle_ms=idle_ms, tau=tau,
                busy_ms=busy, cycle_ms=cyc, tok_s=tau * 1000.0 / cyc)


def main():
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    occ = build_occ(reads)

    # ---- sanity: LRU at C=2.5 must reproduce csim baseline (739.5) ----
    fast_lru25 = csim.pagecache_sim(reads, 2.5e9)
    lru25 = csim.summarize(fast_lru25, reads, cyc, "LRU@2.5(sanity)")

    # ---- Belady capacity sweep over the UNIFIED oracle cache ----
    # headline oracle capacity: arena 4.74 GB (assignment) + Cached Files 4.78 GB
    caps = {
        "C=2.5GB(calibrated-effective)": 2.5e9,
        "C=4.74GB(arena-only)": 4.74e9,
        "C=4.97GB(arena measured bytes)": 4.968955904e9,
        "C=7.24GB(arena+eff.pagecache)": 7.24e9,
        "C=9.52GB(ORACLE unified)": 9.52e9,
        "C=9.75GB(unified, measured arena)": 9.750985504e9,
        "C=12GB": 12e9,
        "C=24GB": 24e9,
        "C=inf(compulsory floor)": None,
    }
    sweep = {}
    for name, C in caps.items():
        fast = belady_fast(reads, C, occ)
        s = csim.summarize(fast, reads, cyc, name)
        sweep[name] = dict(phys_mb=s["phys_mb"], fast_share=s["fast_share"],
                           cycles=s["cycles"])

    oracle_phys = sweep["C=9.52GB(ORACLE unified)"]["phys_mb"]
    floor_phys = sweep["C=inf(compulsory floor)"]["phys_mb"]

    # ---- sabotages ----
    reads_shuf = shuffle_reads(reads)
    sab_shuffle = csim.summarize(
        belady_fast(reads_shuf, 9.52e9, build_occ(reads_shuf)), reads_shuf, cyc,
        "SAB shuffle ids")
    sab_small = csim.summarize(
        belady_fast(reads, 2.5e9, occ), reads, cyc, "SAB C=2.5")
    sab_anti = csim.summarize(
        belady_fast_anti(reads, 2.5e9, occ), reads, cyc, "SAB anti-belady@2.5")

    # ---- τ_max justification inputs (from FACTS acceptance data) ----
    p = 0.805                 # FACTS.md:15 acceptance
    def geom(R):
        return sum(p ** k for k in range(R + 1))   # 1 forced + R drafts, constant p
    tau_now = 2.4295          # csim calibrated P0 τ
    tau_sampled_cap = geom(4)  # kSampledMaxRows=4 (FACTS.md:75)
    tau_all_pos = geom(7)      # 7 proposal positions (FACTS.md:74)
    tau_spec30_scaled = tau_now * (2.38 / 1.93)   # spec30 all-rows/prod ratio (FACTS.md:28)
    # MEASURED τ ceiling directly from the shipped adaptive-sampled cycle log:
    # max retained (committed tokens/cycle) and its distribution.
    cyc_path = "spec/splash-exactness-recheck/evidence/auto/cycles.jsonl"
    ret = collections.Counter(); ncyc_log = 0
    try:
        for line in open(cyc_path):
            d = json.loads(line)
            if d.get("type") != "cycle":
                continue
            ncyc_log += 1
            ret[d.get("retained", 0)] += 1
        tau_measured_max = max(ret)
        tau_measured_mean = sum(k * v for k, v in ret.items()) / ncyc_log
    except Exception:
        tau_measured_max = None; tau_measured_mean = None; ret = {}

    # ---- ORACLE LEDGER: cumulative levers ----
    # step 0 baseline P0 ledger (rate 4.25, idle 25.3, tau 2.4295)
    base_led = ledger(lru25["phys_mb"], 4.25, 25.3, tau_now)
    # step 1 + Belady unified 9.52 GB (still P0 rate/idle/tau)
    bel_led = ledger(oracle_phys, 4.25, 25.3, tau_now)
    # step 2 + SSD 4.8 GB/s
    bel_r48 = ledger(oracle_phys, 4.8, 25.3, tau_now)
    # step 3 + idle=0
    bel_r48_idle0 = ledger(oracle_phys, 4.8, 0.0, tau_now)
    # step 4 + tau options (fully stacked oracle)
    taus = {
        "tau=P0 2.4295": tau_now,
        "tau=spec30-scaled 2.99": tau_spec30_scaled,
        "tau=sampled-cap 3.40": tau_sampled_cap,
        "tau=all-positions 4.22": tau_all_pos,
        "tau=measured max retained 8": tau_measured_max,
    }
    tau_led = {k: ledger(oracle_phys, 4.8, 0.0, v) for k, v in taus.items()
               if v is not None}
    # floor + everything + tau_now (most generous possible cache)
    floor_led = ledger(floor_phys, 4.8, 0.0, tau_now)
    # partial-oracle rows: cache capacity only (Belady) with full rate/idle0
    partial = {}
    for nm, key in (("Belady@2.5GB", "C=2.5GB(calibrated-effective)"),
                    ("Belady@4.74GB", "C=4.74GB(arena-only)"),
                    ("Belady@7.24GB", "C=7.24GB(arena+eff.pagecache)")):
        partial[nm] = ledger(sweep[key]["phys_mb"], 4.8, 0.0, tau_now)
    # GPU floor: fixed GPU+host work G=32.73 ms/cycle (FACTS.md:131) is a hard
    # lower bound on cycle time even if all SSD bytes were free.
    G = 32.73
    gpu_floor_cycle = max(oracle_phys / 4.8, G)
    gpu_floor = dict(busy_ms=oracle_phys / 4.8, G_ms=G, cycle_ms=gpu_floor_cycle,
                     tok_s=tau_now * 1000.0 / gpu_floor_cycle)

    out = dict(
        trace=trace, ncycles=ncyc, nreads=len(reads),
        cached_files_gb_measured=4.781985576421053,  # recomputed below assertion
        lru25_sanity=dict(phys_mb=lru25["phys_mb"], fast_share=lru25["fast_share"]),
        belady_capacity_sweep=sweep,
        oracle_phys_mb=oracle_phys, compulsory_floor_mb=floor_phys,
        sabotages=dict(
            shuffle=dict(phys_mb=sab_shuffle["phys_mb"]),
            small_c25=dict(phys_mb=sab_small["phys_mb"]),
            anti_belady=dict(phys_mb=sab_anti["phys_mb"])),
        tau_inputs=dict(p=p, tau_now=tau_now, geom_R1=geom(1), geom_R2=geom(2),
                        geom_R4=tau_sampled_cap, geom_R7=tau_all_pos,
                        spec30_ratio=2.38 / 1.93, tau_spec30_scaled=tau_spec30_scaled,
                        measured_cycles_log_n=ncyc_log,
                        measured_retained_mean=tau_measured_mean,
                        measured_retained_max=tau_measured_max,
                        measured_retained_dist={str(k): v for k, v in sorted(ret.items())}),
        ledger=dict(
            baseline_P0=base_led,
            plus_belady=bel_led,
            plus_ssd48=bel_r48,
            plus_idle0=bel_r48_idle0,
            tau_options=tau_led,
            floor_all=floor_led,
            partial_cache_only=partial,
            gpu_floor=gpu_floor,
        ),
    )
    # recompute cached files from BASE result.json if available (assert source)
    try:
        b = json.load(open("evidence/p0/BASE_1/result.json"))
        fv = [x["file_backed_bytes"] for x in b["sysm"] if "file_backed_bytes" in x]
        out["cached_files_gb_measured"] = sum(fv) / len(fv) / 1e9
        out["cached_files_n"] = len(fv)
    except Exception as e:
        out["cached_files_note"] = "could not recompute: %r" % (e,)

    if outpath:
        open(outpath, "w").write(json.dumps(out, indent=1))

    print("ncycles", ncyc, "nreads", len(reads))
    print("SANITY LRU@2.5 phys_mb %.1f (csim baseline 739.5)" % lru25["phys_mb"])
    print("cached_files_gb MEASURED %.3f (n=%d)" %
          (out["cached_files_gb_measured"], out.get("cached_files_n", -1)))
    print("--- Belady capacity sweep (phys MB/cycle) ---")
    for k, v in sweep.items():
        print("  %-34s %8.1f  fast %.3f" % (k, v["phys_mb"], v["fast_share"]))
    print("ORACLE phys_mb %.1f  COMPILSORY floor %.1f" % (oracle_phys, floor_phys))
    print("--- sabotages (phys MB/cycle) ---")
    for k, v in out["sabotages"].items():
        print("  %-16s %8.1f" % (k, v["phys_mb"]))
    print("--- tau inputs ---")
    for k, v in out["tau_inputs"].items():
        if isinstance(v, dict):
            print("  %-22s %s" % (k, v))
        else:
            print("  %-22s %.4f" % (k, v))
    print("--- ORACLE LEDGER (cumulative) ---")
    for k in ("baseline_P0", "plus_belady", "plus_ssd48", "plus_idle0", "floor_all"):
        v = out["ledger"][k]
        print("  %-14s phys %7.1f busy %6.1f idle %5.1f cycle %6.1f tok/s %6.2f" %
              (k, v["phys_mb"], v["busy_ms"], v["idle_ms"], v["cycle_ms"], v["tok_s"]))
    print("--- tau options at full oracle (Belady 9.52 + 4.8 + idle0) ---")
    for k, v in tau_led.items():
        print("  %-26s tau %.3f -> %6.2f tok/s" % (k, v["tau"], v["tok_s"]))
    print("--- partial oracle (cache capacity only, full rate/idle0, tau 2.4295) ---")
    for k, v in partial.items():
        print("  %-16s phys %7.1f -> %6.2f tok/s" %
              (k, v["phys_mb"], v["tok_s"]))
    print("GPU floor cycle %.2f ms (max(busy,G=32.73)) -> %.2f tok/s" %
          (gpu_floor["cycle_ms"], gpu_floor["tok_s"]))


if __name__ == "__main__":
    main()
