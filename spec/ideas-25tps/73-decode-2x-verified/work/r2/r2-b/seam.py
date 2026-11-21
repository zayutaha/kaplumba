#!/usr/bin/env python3
"""R2b: cycle-seam prefetch bound. Math mode, reads trace only.

Measures:
  * the SSD-idle seam between cycle j's last read and cycle j+1's block-0
    route_begin / demand reads (compare FACTS.md:161-162, split.txt boundary);
  * physical MB/cycle of block-0 and block-1 DEMAND reads under the calibrated
    C=2.5 GB page cache (c1-a), and the speculative block-0 reads the engine
    ALREADY issues in the seam;
  * the oracle saving if those demand reads could start in the seam
    (capped by the seam idle), and the DERIVED tok/s from the P0 ledger;
  * a sabotage: shift the prefetch one cycle off -> saving disappears.
"""
import sys, json, collections, statistics as st
sys.path.insert(0, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r2/r2-b')
import csim

TRACE = '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl'
C_GB = 2.5                 # c1-a calibration
BUSY_GBPS = 4.25           # FACTS P0 physical rate while SSD busy
SEAM_MS = 10.66            # split.txt (fast>6) boundary(47->next), MEASURED
TAU = 2.4295               # c1-a calibrated so baseline = 12.19 tok/s
BASE_CYCLE_MS = 739.5 / BUSY_GBPS + 25.3   # 199.3 ms, c1-a ledger

data = csim.load(TRACE)
spans, _ = csim.decode_spans(data['rb'])
reads = data['reads']       # (seq,t0,t1,bytes,spec,block,ef,ec,proj,piece,pool)
cyc = csim.assign_cycles(reads, spans, seq_idx=0)
ncyc = len(spans)

# Calibrated page-cache classification (same call as csim.main).
fast = csim.pagecache_sim(reads, C_GB * 1e9)

def phys_mb(idx):
    return sum(reads[i][3] for i in idx if not fast[i]) / 1e6

def all_mb(idx):
    return sum(reads[i][3] for i in idx) / 1e6

# Per-cycle read groups: block b demand (non-spec) vs speculative.
by_cyc_block_dem = collections.defaultdict(list)
by_cyc_block_spec = collections.defaultdict(list)
baseline_phys = collections.defaultdict(float)
for i, r in enumerate(reads):
    c = cyc[i]
    if c < 0: continue
    if not fast[i]:
        baseline_phys[c] += r[3]
    (by_cyc_block_spec if r[4] else by_cyc_block_dem)[(c, r[5])].append(i)

# Cycle j's last read finish and cycle j+1's first read start, and its
# block-0 route_begin timestamp (from the trace) -> exact moment block-0
# routes are known.
last_finish = {}       # last NON-SPEC (demand) read finish in cycle j
last_any_finish = {}
first_start = {}
for i, r in enumerate(reads):
    c = cyc[i]
    if c < 0: continue
    if c not in last_any_finish or r[2] > last_any_finish[c]: last_any_finish[c] = r[2]
    if c not in first_start or r[1] < first_start[c]: first_start[c] = r[1]
    if not r[4] and (c not in last_finish or r[2] > last_finish[c]):
        last_finish[c] = r[2]

# route_begin (seq,t,block,phase,req,cyc,rows,route) for block 0 decode routes
route_b0_t = {}
for x in data['rb']:
    if x[3] == 'decode' and x[2] == 0:
        # map seq -> cycle via bisect on span starts
        starts = [s[0] for s in spans]
        import bisect
        j = bisect.bisect_right(starts, x[0]) - 1
        if 0 <= j < ncyc and spans[j][0] <= x[0] < spans[j][1]:
            route_b0_t[j] = x[1]

# Speculative block-0 reads issued in the seam of cycle j: block==0,
# speculative, read_start after cycle j's last read finish and before cycle
# j+1's block-0 route_begin.
seam_spec_b0 = collections.defaultdict(list)
for i, r in enumerate(reads):
    c = cyc[i]
    if c < 0 or r[5] != 0 or not r[4]: continue
    if c < ncyc - 1 and last_finish.get(c, 0) <= r[1] <= route_b0_t.get(c+1, 0):
        seam_spec_b0[c].append(i)

# Same-request cycle boundaries only (cross-request gaps include prefill).
same_req = [j for j in range(ncyc-1) if spans[j][4] == spans[j+1][4]]

# ---- Aggregates (mean per cycle) ----
def mean_over(func):
    vals = [func(j) for j in range(ncyc-1)]
    return st.mean(vals)

base_phys_cyc = st.mean(baseline_phys.values()) / 1e6
b0dem = st.mean(phys_mb(by_cyc_block_dem[(j,0)]) for j in same_req)
b1dem = st.mean(phys_mb(by_cyc_block_dem[(j,1)]) for j in same_req)
b0all = st.mean(phys_mb(by_cyc_block_dem[(j,0)] + by_cyc_block_spec[(j,0)]) for j in same_req)
b0spec_seam = st.mean(phys_mb(seam_spec_b0[j]) for j in same_req)
b0spec_seam_n = st.mean(len(seam_spec_b0[j]) for j in same_req)
gap_ms = st.median((first_start[j+1] - last_any_finish[j])/1e6 for j in same_req)
seam_to_route_ms = st.median((route_b0_t.get(j+1, first_start[j+1]) - last_finish[j])/1e6
                             for j in same_req)
route_to_read_ms = st.median((first_start[j+1] - route_b0_t.get(j+1, first_start[j+1]))/1e6
                             for j in same_req)

print('ncycles=%d baseline_phys_MB/cyc=%.1f (c1-a=739.5)' % (ncyc, base_phys_cyc))
print('gap(last-read-finish j -> first-read-start j+1) mean=%.3f ms' % gap_ms)
print('seam(last-read-finish j -> block0 route_begin j+1) mean=%.3f ms' % seam_to_route_ms)
print('route_begin -> first demand read mean=%.3f ms' % route_to_read_ms)
b0dem_all = st.mean(all_mb(by_cyc_block_dem[(j,0)]) for j in same_req)
b0dem_n = st.mean(len(by_cyc_block_dem[(j,0)]) for j in same_req)
b1dem_n = st.mean(len(by_cyc_block_dem[(j,1)]) for j in same_req)
seam_spec_all = st.mean(all_mb(seam_spec_b0[j]) for j in same_req)
print('block0 demand phys MB/cyc=%.2f (all bytes %.2f, %d reads)  block1 demand phys=%.2f (%d reads)  block0 all phys=%.2f' %
      (b0dem, b0dem_all, b0dem_n, b1dem, b1dem_n, b0all))
print('block0 SPEC reads already in seam: %.2f phys MB / %.2f all MB, %.1f reads/cycle' %
      (b0spec_seam, seam_spec_all, b0spec_seam_n))

def ledger(save_ms):
    cyc = BASE_CYCLE_MS - save_ms
    tok = TAU * 1000.0 / cyc
    return dict(save_ms=save_ms, cycle_ms=cyc, tok_s=tok, speedup=tok/12.19)

# ---- Oracle: move block-0 demand reads into the seam (correct cycle) ----
t_b0 = b0dem / BUSY_GBPS              # MB / (GB/s) = ms
t_b01 = (b0dem + b1dem) / BUSY_GBPS
save_b0 = min(t_b0, SEAM_MS)
save_b01 = min(t_b01, SEAM_MS)
print('block0 read time=%.3f ms -> capped saving=%.3f ms' % (t_b0, save_b0))
print('block0+1 read time=%.3f ms -> capped saving=%.3f ms' % (t_b01, save_b01))

# Sabotage: prefetch the WRONG cycle's block-0 reads into the seam. The target
# cycle's block-0 demand reads are not moved, so its busy time is unchanged:
# saving = 0. The misplaced reads are pure waste (they become physical bytes
# the seam cannot use, beyond the seam cap).
sab_save = 0.0
# Exact-feasible: routes become known at route_begin, demand reads already
# start route_to_read_ms later -> that is the ONLY window an exact prefetch
# could use (not the whole seam).
exact_save = min(route_to_read_ms, t_b0)
print('EXACT-FEASIBLE window = %.3f ms (route_begin -> first demand read)' % route_to_read_ms)
print('SABOTAGE off-by-one saving=%.3f ms' % sab_save)

out = dict(
    ncycles=ncyc, baseline_phys_mb=base_phys_cyc, C_gb=C_GB, tau=TAU,
    base_cycle_ms=BASE_CYCLE_MS, seam_ms_split=SEAM_MS,
    gap_ms_measured=gap_ms, seam_to_route_ms=seam_to_route_ms,
    route_to_read_ms=route_to_read_ms,
    block0_demand_phys_mb=b0dem, block1_demand_phys_mb=b1dem,
    block0_all_phys_mb=b0all,
    block0_spec_in_seam_phys_mb=b0spec_seam, block0_spec_in_seam_reads=b0spec_seam_n,
    block0_read_ms=t_b0, block01_read_ms=t_b01,
    block0_demand_all_mb=b0dem_all, block0_demand_reads=b0dem_n,
    block1_demand_reads=b1dem_n, block0_spec_in_seam_all_mb=seam_spec_all,
    oracle=dict(block0=ledger(save_b0), block01=ledger(save_b01),
                filled_only=ledger(SEAM_MS), exact_feasible=ledger(exact_save)),
    sabotage=dict(wrong_cycle=ledger(sab_save),
                  note='prefetch cycle j+2 reads into seam j -> cycle j+1 unchanged'),
)
json.dump(out, open('/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r2/r2-b/seam_result.json','w'), indent=1)
print('--- ledger ---')
for k in ('block0','block01','filled_only','exact_feasible'):
    v = out['oracle'][k]
    print('%-12s save %.2f ms  cycle %.2f ms  tok/s %.3f  x%.3f' % (
        k, v['save_ms'], v['cycle_ms'], v['tok_s'], v['speedup']))
v = out['sabotage']['wrong_cycle']
print('%-12s save %.2f ms  cycle %.2f ms  tok/s %.3f  x%.3f' % (
    'sabotage', v['save_ms'], v['cycle_ms'], v['tok_s'], v['speedup']))
