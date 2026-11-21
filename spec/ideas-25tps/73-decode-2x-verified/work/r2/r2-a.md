# R2a — slot rebalancing across the 7 format pools (hy4 helper r2-a)

## Headline

**Realisable gain = ZERO.** Per-pool demand is hugely skewed (pool 2 takes 30.7% of decode accesses,
pool 5 only 2.2%), and 31% of arena bytes sit in the two 1-block pools that generate 4.5% of demand —
so an *unconstrained* byte-optimal split cuts misses ~20% and physical bytes **−9.4%** (670.0 MB/cycle,
13.28 tok/s). **But the engine hard-floors every pool at 320 slots**
(`minimumStreamedSlots = kCycleRows(32) × top_k(10) = 320`, `ExpertStore.cpp:610-619`;
`Model.hpp:589 maximumBatchWidth=4`, `Model.hpp:605 targetVerifyRows=8`,
`ExpertStore.cpp:346 kCycleRows=32`). The shipped split is already 320/320/394/320/320/320/320 plus
the 48/74 extra slots for pools 0/2 — i.e. almost all of the redistributable budget (250 MB of
"extra" slots) is already parked in the two high-demand pools. Re-optimising **under the real floor**
gives `[378,320,381,320,320,320,321]` → **739.3 MB/cycle (−0.03%), 12.19 tok/s (×1.00)** — a null.
The inverse split is +5.8% worse, which confirms the demand asymmetry is real but unexploitable
without lowering the floor (a separate, exactness-unproven config change — see caveats).

## 1. Per-pool measurement (MEASURED from `evidence/p0/trace.slots.jsonl`, 3.3 M lines, one streamed pass)

Decode-only routes: 17,568; demands 324,258 = csim's decode 166,080 hits + 158,178 misses
(`work/c1/c1-a.md:31`). Slot bytes = pool_init `arena_bytes/slots` (`trace.slots.jsonl:2-8`, DERIVED).
Reuse distance = distinct-key LRU stack distance (Fenwick, one pass per pool); quantiles over repeat
accesses. "LRU miss@base" = accesses with distance ≥ baseline slots.

| pool | blocks | slots (bytes/slot) | accesses (share) | trace hit% | distinct experts | reuse med / p90 / max | LRU miss@base |
|---|---|---|---|---|---|---|---|
| 0 | 14 | 368 (2,176,045) | 95,929 (0.296) | 0.394 | 4,479 | 551 / 2,029 / 4,479 | 64,099 |
| 1 | 5 | 320 (1,510,400) | 34,493 (0.106) | 0.561 | 1,813 | 201 / 836 / 1,813 | 13,923 |
| 2 | 15 | 394 (1,971,278) | 99,638 (0.307) | 0.474 | 4,675 | 462 / 1,910 / 4,675 | 58,427 |
| 3 | 3 | 320 (1,715,200) | 20,929 (0.065) | 0.776 | 968 | 117 / 430 / 968 | 4,669 |
| 4 | 9 | 320 (2,585,600) | 58,818 (0.181) | 0.537 | 2,682 | 265 / 1,073 / 2,682 | 26,887 |
| 5 | 1 | 320 (2,124,800) | 7,069 (0.022) | 0.964 | 383 | 49 / 170 / 383 | 405 |
| 6 | 1 | 320 (2,662,400) | 7,382 (0.023) | 0.962 | 320 | 45 / 141 / 320 | 320 |

Total arena bytes = **4,968,955,904** (DERIVED from pool_init; = 4.969 GB, matches FACTS.md:53).
Note the byte skew: pools 5+6 hold 680 M + 852 M = **1.53 GB (31%)** of the arena for **4.5%** of
demand — because their slot byte sizes are the 2nd/1st largest, not because of demand.

Validation: the LRU stack-distance curve at baseline gives 168,730 misses vs csim's independent
LRU arena replay 165,913 (**+1.70%**) — close enough for a bound (`work/r2/r2-a/result.json:validation`).

## 2. Optimisation (fixed total ARENA BYTES; slot sizes differ per pool)

Method: for each λ, each pool picks the global argmin of `misses(k) + λ·k·slot_bytes`;
binary-search λ so `Σ k·s_k ≤ 4,968,955,904`, then single-slot exchange refinement.
(A sequential marginal-greedy is broken here — the miss curve is flat below the smallest reuse
distance, so the first marginals are 0 and the greedy never starts. I hit this bug; see §5.)

| split | slots [0..6] | arena bytes | LRU misses vs 168,730 |
|---|---|---|---|
| baseline | 368/320/394/320/320/320/320 | 4,968,955,904 | — |
| **best, engine floor 320** | **378/320/381/320/320/320/321** | 4,967,752,136 | −115 (−0.07%) |
| inverse sabotage, floor 320 | 320/322/320/387/320/382/320 | 4,968,307,997 | +20,913 (+12.4%) |
| unconstrained bound (infeasible) | 686/334/710/200/360/55/68 | 4,968,610,700 | −33,605 (−19.9%) |

All three respect the byte budget (≤ target); best leaves 1.2 MB unused. The unconstrained split
moves pools 5/6 to 55/68 slots — below the 320 engine floor → `SPLASH_EXPERT_SLOTS_BY_LAYOUT`
throws (`ExpertStore.cpp:706-711`), so it is a **bound only**, not a shippable configuration.

## 3. Physical MB/cycle — P0 ledger

`phys = 348.95 × (miss_model / miss_LRU_base) + 390.57` MB/cycle. 348.95 (demand) and 390.57
(speculative) are the csim-calibrated physical byte anchors (`work/c1/c1-a/result.json:probes`);
their sum = 739.52 = the measured 742.1 within 0.35% (`FACTS.md:160`). Anchoring on the LRU-model
baseline makes that row reproduce 739.5 exactly. Ledger: `busy = phys/4.25`, `cycle = busy + 25.3 ms`,
`tok/s = 2.4295×1000/cycle` (`FACTS.md:160-162`, csim `tau_calibrated=2.4295`).

## 4. Final table (lever / phys MB·cycle⁻¹ / Δ / DERIVED tok/s) — mandatory sabotage row included

| lever | slots [0..6] | phys MB/cycle | Δ vs 739.5 | busy ms | cycle ms | DERIVED tok/s (×base) |
|---|---|---|---|---|---|---|
| baseline (shipped) | 368/320/394/320/320/320/320 | 739.5 | — | 174.0 | 199.3 | 12.19 (1.00) |
| **best, engine floor 320 (implementable)** | 378/320/381/320/320/320/321 | **739.3** | **−0.03%** | 173.9 | 199.2 | **12.19 (1.00)** |
| **SABOTAGE — inverse split, floor 320** | 320/322/320/387/320/382/320 | **782.8** | **+5.8% (worse)** | 184.2 | 209.5 | **11.60 (0.95)** |
| unconstrained bound LRU (infeasible) | 686/334/710/200/360/55/68 | 670.0 | −9.4% | 157.7 | 183.0 | 13.28 (1.09) |
| baseline Belady (shipped split) | 368/320/394/320/320/320/320 | 585.9 | −20.8% | 137.9 | 163.2 | 14.89 (1.22) |
| **best split Belady (engine floor 320)** | 378/320/381/320/320/320/321 | **586.2** | −20.7% | 137.9 | 163.2 | **14.88 (1.22)** |
| unconstrained bound Belady (infeasible) | 686/334/710/200/360/55/68 | 542.7 | −26.6% | 127.7 | 153.0 | 15.88 (1.30) |
| SABOTAGE — inverse split Belady | 320/322/320/387/320/382/320 | 600.8 | −18.8% | 141.4 | 166.7 | 14.58 (1.20) |

Belady is an independent csim `arena_replay(policy="belady")` at each allocation, not a curve
extrapolation. Cross-check: csim's own trace-anchored Belady baseline is 598.9 MB/cycle / 14.62 tok/s
(`work/c1/c1-a.md:101,129`); my LRU-anchored 585.9 differs by 2.2%, inside the bound caveat.
Belady confirms the direction: the best split is −0.16% worse than baseline Belady at the real
floor, and −22% better at the unconstrained floor.

The sabotage does break the lever: inverse LRU is +5.8% (11.60 tok/s, below today's 12.19) and
inverse Belady gives back most of the Belady gain (600.8 vs 542.7). So the optimiser is genuinely
exploiting the measured demand asymmetry, not fitting noise.

## 5. Caveats / limits (all numbers are BOUNDS, not calibrated predictions)

- **Arena replacement is not calibrated.** Shipped policy is LRFU; LRU agrees with the trace's
  `slot_claim` victim on only **3.6%** of 181,194 evictions (`work/c1/c1-a.md:54`,
  `result.json:arena.eviction_agreement_pct=3.567`). Aggregate LRU vs LRFU hit rate at baseline
  differs by only 2.4 pt (165,913 vs 158,178 misses), and Belady is policy-independent, so the
  *direction* is robust; the exact magnitude under LRFU is unmeasured.
- **Byte scaling is first-order.** `phys = dem·(m/m_base) + spec` holds the page-cache fast share
  fixed; changing arena residency also changes which reads the page cache serves (they are
  complementary — csim P-excl is +14%, `c1-a.md:98`). This is the same approximation csim uses for
  its Belady bound.
- **Lowering the 320 floor is the only way to get the −9.4%, and it is not proven exact.**
  `SPLASH_EXPERT_CACHE_ROWS` can lower `minimumStreamedSlots` (`ExpertStore.cpp:370-386,610-619`),
  but the recycler "rejects a route whose pinned unique set cannot fit rather than evicting a live
  slot" (`ExpertStore.cpp:608-609`); with in-flight prefetch that behaviour, and any output effect
  of a rejection, is unproven here. Do not claim the −9.4% as shippable.
- **Exactness of the implementable split:** changing slot counts changes only cache residency, not
  expert values, routing, or sampling — hits vs misses move bytes between SSD/arena/page cache, the
  same weights are read and the same math runs. Total arena bytes ≤ baseline (4.968 GB < 10.7 GB), no
  new memory, no output change. The 1-block pools keep 320 slots, so the engine floor and the
  recycler's rejection guarantee are untouched.
- **Optimiser bug found and fixed during this task (sabotage-backed):** the initial sequential
  marginal-greedy produced `[2277,2,1,1,1,1,1]` with phys **886.0 MB/cycle (+19.8%, 10.39 tok/s)** —
  catastrophically worse — because flat zero marginals at low k prevented it from starting. Replaced
  with global-argmin-per-λ; the final optimiser's inverse-split sabotage also degrades, so both the
  broken and reversed variants are demonstrably bad and the chosen split is the only improving one.

## 6. Dead-list check (WORKER-RULES §7)

Closest kill: **D29 — "spend reclaimed bytes on miss-heavy layers", KILL**
(`70-sixteen-at-10gb/ideas/SIXTY_LOG.md:265-270`): that was the per-**layer** table
(`SPLASH_EXPERT_SLOTS_BY_LAYER`, needs block isolation), killed because per-layer traffic is uniform
and the shipped 48-layer table already handles it. R2a is the per-**format-pool** table
(`SPLASH_EXPERT_SLOTS_BY_LAYOUT`, `ExpertStore.cpp:397-418`) — a different env var and axis; the new
measurement is that per-*pool* demand IS skewed (0.296 vs 0.022) while bytes are inversely skewed.
What changed since the kill: this byte-level trace measurement plus the discovery of the 320-slot
floor. Result reinforces the kill: **under the floor the lever is a null; the gain exists only in an
infeasible bound.** Also checked: `ideas-25tps/README.md`, `67-decode-2x/spec.md`,
`70…/SIXTY_SHORTLIST.md` (D07 exclusivity already killed in csim P-excl), `72…/tasks.md`,
`FACTS.md:111-122` — nothing else applies.

## 7. reproducible scripts / outputs

```
cd spec/ideas-25tps/73-decode-2x-verified
python3 work/r2/r2-a/r2a.py evidence/p0/trace.slots.jsonl --out work/r2/r2-a/result.json
```
- `work/r2/r2-a/csim.py` — unmodified copy of `work/c1/c1-a/csim.py`.
- `work/r2/r2-a/r2a.py` — stream/measure/optimise/ledger (uses `state.pkl` cache after first run).
- `work/r2/r2-a/optimize2.py`, `work/r2/r2-a/debug.py` — corrected optimiser + bug reproduction.
- `work/r2/r2-a/state.pkl`, `result.json`, `run.log` — intermediate state, full numbers, console log.
- No model load, no build, no engine run, no file edits outside `work/r2/r2-a/`, no new hardware.
