# implementation notes — 37

## Phase A (offline, Haiku) — A1 to A3
Scope: no model runs, no builds, no splash processes. All sims: `nice -n 19 ruby`, one at a time.
Simulator: `~/.kaplumba/scratch/r37/sim37.rb` (outside repo; copied sim17 semantics, extended). Raw TSVs: `evidence/`.
Traces: `~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl` (468 decode cycles, 4 requests) and
`~/.kaplumba/scratch/bogus0/trace1k/routes.jsonl` (487 decode cycles, 4 requests). Model: 48 layers, 93 slots per layer pool.

### A1 — baseline reproduction (evidence/a1-baseline-*.tsv)
| trace | LRU hit | Belady hit | LRU MB/decode-cycle | Belady MB/decode-cycle |
|---|---|---|---|---|
| trace-b0 | 74.99% | 87.64% | 1127.4 | 557.2 |
| trace1k | 74.60% | 87.54% | 1141.5 | 559.9 |
sim17 notes reported 75.0 / 87.6 on trace-b0; reproduced. MB/token in sim17 = MB/cycle / 2.46 (assumed tokens per cycle).

### Held-out protocol (A2)
- Decode cycles split in half: tuning = cycles 1..C/2 (234), held-out = cycles C/2+1..C (234). Policy state is causal and runs
  over the whole trace; only the scored accesses differ by half. The param is chosen by tuning-half hit rate; the reported
  number is held-out only. Full-trace numbers are in the grid TSVs for reference.
- Sim17 check: the file's LRU and Belady numbers match sim17 exactly (LRU 0.7499, Belady 0.8764 on trace-b0).

### A2 — policy results, held-out hit % (tuning-selected param in brackets)
| policy | trace-b0 | trace1k | notes |
|---|---|---|---|
| LRU | 74.64 | 74.76 | sim17 baseline |
| Belady (offline ceiling) | 87.53 | 87.60 | |
| (d) LRU + current-batch protection [lrup] | 76.74 | 76.74 | evict LRU among residents NOT in the current record's expert set |
| (a) Hawkeye/OPTgen predictor, plain [hawk 4] | 74.90 | 75.04 | |
| (a) Hawkeye + batch protection [hawk 2] | **77.17** | **77.25** | winner |
| (b) W-TinyLFU [20% window] | 71.40 | 71.03 | |
| (b) W-TinyLFU, admission off (diagnostic) [20%] | 74.89 | 74.75 | admission filter costs about 3.5 pt |
| (c) reuse-distance EWMA, plain [alpha 0.125] | 48.28 | 48.91 | |
| (c) reuse EWMA + stale-first for overdue predictions [0.125] | 68.97 | 69.19 | diagnostic |
| (c) reuse EWMA + stale + batch protection [0.125] | 74.37 | 74.44 | |
Misses vs LRU (held-out, trace-b0): LRU 128,171; lrup 117,566 (-8.3%); Hawk+protect 115,403 (-10.0%); Belady 63,011 (-50.8%).
Misses vs LRU (held-out, trace1k): LRU 133,692; lrup 123,178 (-7.9%); Hawk+protect 120,499 (-9.9%); Belady 65,681 (-50.9%).
Metadata (Hawk+protect, m=2): counter 1 B/key (24,576 keys) + last-access 4 B/key + OPTgen ring 48x186x4 B ≈ 160 KB total (<1 MB).
Metadata (W-TinyLFU): 4x4096 4-bit sketch = 16 KB. Metadata (reuse EWMA): ~300 KB (8 B float + last per key). All under the 1 MB limit.

### Sanity band (spec A2: must lie between LRU-ish and Belady)
- In the band: lrup, Hawk plain, Hawk+protect, reuse+stale+protect (74.4, slightly below LRU).
- BELOW LRU, so they fail the band: W-TinyLFU (71.4) and reuse EWMA plain (48.3) and reuse stale (69.0). Their losses are
  explained: W-TinyLFU's frequency admission rejects a candidate that will be reused within a few cycles (recency-driven
  workload); with admission turned off it recovers to 74.9. The EWMA predictor is noisy (per-key reuse distances vary
  widely), and the overdue case (prediction already past) keeps stale lines alive; stale-first helps (48 -> 69) but
  still does not beat LRU.

### Sabotage (inverted victim choice; AGENTS.md section 3) — evidence/a2-sabotage-*.tsv
| policy | normal (held-out, trace-b0) | inverted (held-out, trace-b0) | inverted trace1k |
|---|---|---|---|
| LRU | 74.64 | 15.52 (MRU eviction) | 16.43 |
| lrup | 76.74 | 62.60 | 63.26 |
| Hawk+protect | 77.17 | 76.74 (= lrup numbers) | 76.74 |
| W-TinyLFU 20% | 71.40 | 13.78 (admission inverted) | 13.79 |
| reuse EWMA 0.25 | 48.28 (0.125) | 10.86 | 9.79 |
Honest caveat: the Hawk+protect sabotage drops only 0.43 pt. Inverting it equals the protection-only policy, so the OPTgen
predictor adds about 0.4 pt on top of batch protection (its averse-first override fires on 15.5% of evictions on trace-b0
and 16.1% on trace1k: 38,019/245,736 and 41,418/257,690, from the diagnostic run). The protection is what does most of the work.

### A3 — pick and gate
- Winner: Hawkeye-style predictor (OPTgen labels, 3-bit per-(layer,expert) counters) + current-batch protection, m=2 history window.
- Gate (spec A3): held-out >= +2.5 pt over LRU on BOTH traces.
  - trace-b0: 77.17 - 74.64 = +2.53 pt — PASS
  - trace1k: 77.25 - 74.76 = +2.49 pt — FAIL by 0.01 pt
  - Overall: FAIL (strict reading). Misses are -10.0% and -9.9%, which is the spec's "~10% fewer misses" target, so the gap is marginal.
- Verdict per spec A3: KILL as scoped (Phase B not started). The user may waive the 0.01 pt miss; that is their call.
- Simpler lrup (batch protection alone) fails more clearly: +2.10 (trace-b0), +1.98 (trace1k).

### Assumptions and open questions for any follow-up (not resolved here)
1. Batch protection needs the engine to know the full expert set of a layer before its eviction decisions. The routes record is
   the per-layer, per-cycle demand, so it is consistent with this, but I did not confirm it in engine code.
   `runtime/model/SlotRecycler.cpp` already skips slots with `lastLoad_[slot] == load` (current-load protection, around lines 130-140).
   Open: does that guard also cover experts that hit the cache in this batch, or only newly loaded ones? If it covers hits too,
   the live baseline already includes most of the protection gain, and the sim's LRU would be the wrong comparator.
2. (d) "draft/lookahead routes": the routes records carry only the current cycle's demand (keys: selected, inverse,
   row_contexts, tiles, live_grouped_routes, ...). No future-cycle or draft-row routing exists in the trace at decision time,
   so the lookahead variant is skipped for that reason. The only pre-decision information used is the current batch.
3. Sim uses a per-layer pool of 93 slots and scores decode only; prefetch, idle time and KV trade-offs are not modelled (as in sim17).
4. Hawkeye uses all pools (no set sampling); the OPTgen window is 2x slots per layer.
5. Only two traces, and both are 4-request decode runs; the live engine's LRU hit is ~82% (sim17 note), so absolute gains may differ live.

### Commands
- `cd ~/.kaplumba/scratch/r37 && nice -n 19 ruby sim37.rb <routes.jsonl> 93 lru,lrup,hawk:2,hawk:4,hawk:8,wtl:0.2,reuse:0.25,belady`
- Variants: `PROT=1 ruby sim37.rb ... hawk:2`; `OVERDUE=stale ruby sim37.rb ... reuse:0.125`; `ADMIT=always ruby sim37.rb ... wtl:0.2`; sabotage: `INVERT=1 ruby sim37.rb ... lrup`.

## Coordinator verdict (2026-11-15)
- Checked the open item: the live engine ALREADY protects the current batch. SlotRecycler.cpp:133/153/181 skip any slot with
  lastLoad_[slot]==load, and lastLoad_ is set on touch (SlotRecycler.cpp:292, hits included) and on fill (332, 385).
  So the live baseline corresponds to sim "(d) LRU + current-batch protection" (76.74), not plain LRU (74.64).
- Real remaining gain of the winner (Hawkeye + protection) over the live-equivalent baseline: 77.17-76.74 = +0.43 pt
  (trace-b0), 77.25-76.74 = +0.51 pt (trace1k) ≈ 2% fewer misses ≈ <1% tg/s. KILL; Phase B not started.
- Conclusion: online eviction policy is exhausted on these traces (7 earlier + 4 here). The remaining 10+ pt to Belady needs
  future knowledge, i.e. prediction/prefetch, not replacement. Follow-up lives in ideas-25tps/36 (late-read trace).
