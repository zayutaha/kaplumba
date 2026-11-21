#!/usr/bin/env python3
"""
spec 73 / R3b — JOINT ORACLE: arena (2362 slots, Belady) AND page cache
(Belady contents) both optimal at TODAY's capacities. Math mode.

Reads the 629 MB trace once via copied csim.py; reuses copied oracle.py's
Belady/anti-Belady region-key cache code. No model, no build, no engine run.

Two-tier model (primary, "streaming two-tier"):
  * Arena tier: Belady over experts at the real per-pool slot capacities
    (368/320/394/320/320/320/320 = 2362, engine 320-slot floor). Replay gives
    arena misses under optimal replacement; ratio = belady_misses/trace_misses.
  * Page-cache tier: Belady over region keys (block,expert,proj,piece) at C bytes.
    fast_pc[i] = all regions of read i resident in the optimal page cache.
  * Physical SSD bytes = (page-cache-physical DEMAND bytes) * arena_ratio
                         + (page-cache-physical SPECULATIVE bytes).
    This is exactly c1-a's belady_phys_mb formula (demand bytes scaled by the
    arena miss ratio, speculative bytes unchanged) with the page cache promoted
    from LRU to Belady. Speculative prefetches are left as a fixed stream (they
    are the mechanism that fills the arena), so this is a conservative choice.

Generous upper bound (secondary, "unified Belady"):
  Belady over a single region-key cache of capacity arena_bytes + C, i.e. the
  two tiers merged with perfect exclusivity. R2d computed 7.24 GB -> 213.1.

Sabotages: anti-Belady page cache (evict nearest next use) and worst-case arena
(evict nearest next use) must both drive physical bytes ABOVE the 739.5 baseline.
Sanity: LRU@2.5 must reproduce 739.5.

Usage:
  python3 work/r3/r3-b/joint_oracle.py \
      evidence/p0/trace.slots.jsonl --out work/r3/r3-b/result.json
"""
import json, sys, bisect, collections
import csim, oracle

INF = 10 ** 18
BUSY_GBPS = 4.25
IDLE_MS = 25.3
TAU = 2.4295
BASE_PHYS = 739.5284130273224   # LRU@2.5 sanity, c1 result.json / R2d
C_FLOOR = 2.5e9                 # calibrated effective page-cache capacity
C_BIG = 4.781985576421053e9     # measured full Cached Files (R2d recompute)
LEDGER_TARGET = 24.4


def arena_replay_policy(data, spans, policy="belady"):
    """Mirror of csim.arena_replay with an extra 'anti' (worst) victim rule.
    Returns (misses_total, hits_total)."""
    dsets = csim.demand_sets(data)
    routes = csim.ordered_decode_routes(data, spans)
    block_pool = {}
    for pool, (slots, ab, blocks) in data["pools"].items():
        for b in blocks:
            block_pool[b] = pool
    cap = {p: data["pools"][p][0] for p in data["pools"]}
    upcoming = collections.defaultdict(list)
    for idx, (_, b, route, cyc) in enumerate(routes):
        for key in dsets.get(route, ()):
            upcoming[key].append(idx)
    resident = {p: collections.OrderedDict() for p in cap}
    touch = [0]
    hits = misses = 0
    for ridx, (_, b, route, cyc) in enumerate(routes):
        pool = block_pool.get(b, 0)
        res = resident[pool]
        miss_keys = []
        for key in sorted(dsets.get(route, ())):
            if key in res:
                touch[0] += 1
                res[key] = touch[0]
                res.move_to_end(key)
                hits += 1
            else:
                miss_keys.append(key)
                misses += 1
        for key in miss_keys:
            if len(res) >= cap[pool]:
                cand = list(res.keys())
                def nu(k, now=ridx):
                    for idx in upcoming.get(k, ()):
                        if idx > now:
                            return idx
                    return INF
                if policy == "belady":
                    victim = max(cand, key=nu)     # evict farthest next use
                else:                              # anti: evict nearest next use
                    victim = min(cand, key=nu)
                del res[victim]
            touch[0] += 1
            res[key] = touch[0]
    return misses, hits


def ledger(phys_mb, rate=BUSY_GBPS, idle=IDLE_MS, tau=TAU):
    busy = phys_mb / rate
    cyc = busy + idle
    return dict(phys_mb=phys_mb, rate=rate, idle_ms=idle, tau=tau,
                busy_ms=busy, cycle_ms=cyc, tok_s=tau * 1000.0 / cyc)


def pct(x):
    return 100.0 * (x / BASE_PHYS - 1.0)


def main():
    trace = sys.argv[1]
    outpath = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None

    data = csim.load(trace)
    spans, _ = csim.decode_spans(data["rb"])
    reads = data["reads"]
    cyc = csim.assign_cycles(reads, spans, seq_idx=0)
    ncyc = len(spans)
    n = len(reads)
    spec = [r[4] for r in reads]
    occ = oracle.build_occ(reads)
    arena_bytes = sum(v[1] for v in data["pools"].values())

    # ---- SANITY: LRU@2.5 must reproduce csim baseline 739.5 ----
    fast_lru = csim.pagecache_sim(reads, C_FLOOR)
    s_lru = csim.summarize(fast_lru, reads, cyc, "LRU@2.5 sanity")
    sanity_phys = s_lru["phys_mb"]

    # ---- Arena replay: Belady (optimal) and anti (worst) ----
    mpr_trace, htr, mtr, _ = csim.arena_replay(data, spans, policy="trace")
    mb_bel, hb = arena_replay_policy(data, spans, policy="belady")
    mb_anti, ha = arena_replay_policy(data, spans, policy="anti")
    ratio_bel = mb_bel / mtr
    ratio_anti = mb_anti / mtr

    # ---- Page-cache Belady / anti-Belady at both capacities ----
    def phys_split(fast):
        """Physical MB/cycle split demand/spec over decode cycles."""
        dp = sp = 0.0
        for i in range(n):
            if cyc[i] < 0 or fast[i]:
                continue
            if spec[i]:
                sp += reads[i][3]
            else:
                dp += reads[i][3]
        return dp / ncyc / 1e6, sp / ncyc / 1e6

    results = {}
    for label, Cbytes in (("C=2.5GB", C_FLOOR), ("C=3.5GB", 3.5e9),
                          ("C=4.78GB", C_BIG)):
        fast_pc = oracle.belady_fast(reads, Cbytes, occ)
        dp, sp = phys_split(fast_pc)
        pc_only = dp + sp
        joint = dp * ratio_bel + sp
        sab_joint = dp * ratio_anti + sp
        results[label] = dict(
            C_bytes=Cbytes, dem_phys_pc=dp, spec_phys_pc=sp,
            pc_only_phys=pc_only, joint_phys=joint,
            sab_joint_phys=sab_joint,
            pc_only_ledger=ledger(pc_only), joint_ledger=ledger(joint),
            sab_joint_ledger=ledger(sab_joint))

    # anti-Belady page cache @2.5 (matches R2d sabotage)
    fast_anti_pc = oracle.belady_fast_anti(reads, C_FLOOR, occ)
    dpa, spa = phys_split(fast_anti_pc)
    anti_pc_phys = dpa + spa
    # full inversion of the JOINT claim: worst arena AND worst page cache
    sab_full_invert = dpa * ratio_anti + spa

    # LRU page cache + Belady arena (arena-only gain, matches c1-a 598.9)
    dl, sl = phys_split(fast_lru)
    arena_only = dl * ratio_bel + sl

    # Generous upper bound: unified Belady at arena_bytes + C
    unified = {}
    for label, Cbytes in (("C=2.5GB", C_FLOOR), ("C=4.78GB", C_BIG)):
        fast_u = oracle.belady_fast(reads, arena_bytes + Cbytes, occ)
        dp, sp = phys_split(fast_u)
        unified[label] = dict(cap_gb=(arena_bytes + Cbytes) / 1e9,
                              phys_mb=dp + sp, ledger=ledger(dp + sp))

    # unified at R2d's 4.74 GB arena assignment for cross-check
    fast_u474 = oracle.belady_fast(reads, 4.74e9 + C_FLOOR, occ)
    dp, sp = phys_split(fast_u474)
    unified["C=7.24GB(R2d cross-check)"] = dict(cap_gb=7.24, phys_mb=dp + sp,
                                                ledger=ledger(dp + sp))

    out = dict(
        trace=trace, ncycles=ncyc, nreads=n, arena_bytes=arena_bytes,
        pools={str(k): v for k, v in data["pools"].items()},
        sanity=dict(lru25_phys=sanity_phys, target=BASE_PHYS,
                    pass_abs_lt_1=abs(sanity_phys - BASE_PHYS) < 1.0),
        arena=dict(trace_misses=mtr, trace_hits=htr,
                   belady_misses=mb_bel, belady_hits=hb, ratio_bel=ratio_bel,
                   anti_misses=mb_anti, anti_hits=ha, ratio_anti=ratio_anti),
        baseline_ledger=ledger(BASE_PHYS),
        arena_only_LRU_pc=dict(phys=arena_only, ledger=ledger(arena_only),
                               note="Belady arena + LRU page cache @2.5 (c1-a ~598.9)"),
        anti_pc=dict(phys=anti_pc_phys, ledger=ledger(anti_pc_phys),
                     dem= dpa, spec=spa),
        sab_full_invert=dict(phys=sab_full_invert,
                             ledger=ledger(sab_full_invert),
                             note="worst arena (ratio_anti) AND anti-Belady page cache @2.5"),
        tiers=results, unified=unified,
        ledgers=dict(
            baseline=ledger(BASE_PHYS),
            pc_only_C25=results["C=2.5GB"]["pc_only_ledger"],
            joint_C25=results["C=2.5GB"]["joint_ledger"],
            joint_C478=results["C=4.78GB"]["joint_ledger"],
            sab_joint_C25=results["C=2.5GB"]["sab_joint_ledger"],
            sab_anti_pc_C25=ledger(anti_pc_phys),
            arena_only_LRU=ledger(arena_only),
        ),
    )
    if outpath:
        open(outpath, "w").write(json.dumps(out, indent=1))

    # ---- console ----
    print("ncycles %d  nreads %d  arena_bytes %.4f GB" % (ncyc, n, arena_bytes / 1e9))
    print("SANITY LRU@2.5 phys %.1f (target %.1f) pass=%s" %
          (sanity_phys, BASE_PHYS, out["sanity"]["pass_abs_lt_1"]))
    print("ARENA trace m/h %d/%d  belady m/h %d/%d ratio %.4f  anti m/h %d/%d ratio %.4f" %
          (mtr, htr, mb_bel, hb, ratio_bel, mb_anti, ha, ratio_anti))
    print("BASELINE  phys %.1f -> %.2f tok/s" % (BASE_PHYS, ledger(BASE_PHYS)["tok_s"]))
    print("ARENA-ONLY (Belady arena + LRU@2.5) phys %.1f -> %.2f tok/s" %
          (arena_only, ledger(arena_only)["tok_s"]))
    for label in ("C=2.5GB", "C=3.5GB", "C=4.78GB"):
        r = results[label]
        print("--- %s ---" % label)
        print("  PC-only (arena shipped)  phys %.1f (%.1f%%) -> %.2f tok/s" %
              (r["pc_only_phys"], pct(r["pc_only_phys"]), r["pc_only_ledger"]["tok_s"]))
        print("  JOINT (arena+PC optimal) phys %.1f (%.1f%%) -> %.2f tok/s" %
              (r["joint_phys"], pct(r["joint_phys"]), r["joint_ledger"]["tok_s"]))
        print("    dem_phys_pc %.1f  spec_phys_pc %.1f  ratio %.4f" %
              (r["dem_phys_pc"], r["spec_phys_pc"], ratio_bel))
        print("  SAB worst-arena joint     phys %.1f (%.1f%%) -> %.2f tok/s" %
              (r["sab_joint_phys"], pct(r["sab_joint_phys"]), r["sab_joint_ledger"]["tok_s"]))
    print("SAB anti-Belady PC@2.5       phys %.1f (%.1f%%) -> %.2f tok/s" %
          (anti_pc_phys, pct(anti_pc_phys), ledger(anti_pc_phys)["tok_s"]))
    print("SAB FULL INVERT (worst arena + worst PC) phys %.1f (%.1f%%) -> %.2f tok/s" %
          (sab_full_invert, pct(sab_full_invert), ledger(sab_full_invert)["tok_s"]))
    print("--- UNIFIED Belady (generous upper bound) ---")
    for k, v in unified.items():
        print("  %-26s cap %.2f GB phys %.1f -> %.2f tok/s" %
              (k, v["cap_gb"], v["phys_mb"], v["ledger"]["tok_s"]))


if __name__ == "__main__":
    main()
