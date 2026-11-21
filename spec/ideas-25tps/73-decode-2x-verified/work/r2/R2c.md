# R2c — memory reshuffle into arena slots (bound only)

Math mode. No model load, no build, no edits outside `work/r2/r2-c/`. All numbers MEASURED
(from files on disk / script output shown) or DERIVED (arithmetic).

Scripts/outputs: `work/r2/r2-c/r2c_slots.py` (imports a verbatim copy of `work/c1/c1-a/csim.py`),
`r2c_result.json`, `r2c_run.log`, `csim.py`. Run: `python3 r2c_slots.py` (~40 s, 629 MB trace,
one streaming pass, RAM <1.5 GB). Reconstructed 366 decode cycles / 632,403 reads, reused
coordinator-calibrated C = 2.50 GB (c1-a `result.json:fitted_C_gb`), τ = 2.429548
(`tau_calibrated`). Sanity: `dem_phys 348.95 + spec_phys 390.57 = 739.53 MB/cycle` = c1-a baseline.

## 1. Every byte that could become an arena slot, with evidence

| candidate | bytes | movable without output change? | evidence |
|---|---|---|---|
| token-embedding "banked" | 287 MiB | **Exact in itself** (streamed rows re-read from same file), but ALREADY not resident. Reinvesting *adds* 287 MiB to `phys_footprint`: idle 10.60 + 0.287 = **10.89 GB > 10.7** → violates A3. It is slack only in the internal plan's accounting, not free at the footprint gate. ≈ +143 slots. | `evidence/p0/BASE_1/server.log:10`; source `wt-59-t4i/runtime/engine/RuntimeResources.mm:402-409` ("the plan above still holds the embedding's bytes as resident … not reinvested in expert slots"); plan code `wt-59-t4i/runtime/engine/MemoryPlan.cpp:236-252`. |
| drafter codebook int8 | −125 MB Metal alloc / **−79 MB `phys_footprint`** (MEASURED, 3 reps, spread <1 MB) | **NOT proven**: greedy identity is *vacuous* for a draft-only change (it cannot catch a broken drafter); sampled-exactness proof required. MEASURED tg/s −1.5% (inside spread); split arm with +30 slots −0.8%; not deployed. ≈ +39 slots after footprint is returned. | `spec/ideas-25tps/34-memory-split/implementation_notes.md` (C2, r4, r5 sabotage, VERDICT). |
| GDN state write-staging | −119 / −133 MB (`--max-cache-disk 0`) | **NO**: drops the SSD prefix/state cache tier = feature loss (user parked it). | `server.log:13`; `spec/ideas-25tps/48-harvest-buffers-into-slots/implementation_notes.md` T0/T5g. |
| expert staging | 0.220 GB | NO: shrinking makes cycles with >4 verify rows take 2 SSD rounds (slowdown). | `48-harvest…/implementation_notes.md` T0. |
| prefill scratch (shared 389.7 + scratch 101.9 MB) | ~0.49 GB | NO: **peak only**; resting footprint unchanged (D06), cannot fund permanent slots. | `48-harvest…/implementation_notes.md` T0; `FACTS.md:59`; 72 T08. |
| dense target weights | ~3.62 GB | NO: any format change changes output. | `FACTS.md:55`. |
| KV resident | 0.109 GB idle | NO: context-sized; cutting it streams KV to SSD (exact but slower, no gain). | `FACTS.md:58`. |
| PLE row cache | 23 MiB | NO: already minimal. | `server.log:9`. |
| unattributed Malloc Large / graphics | 173 / 102 MB | NO: unverified "C3 hunt", no evidence. | `34-memory-split/implementation_notes.md` (Ideas not built). |

**Conclusion:** at ≤10.7 GB the genuinely movable-without-output-change footprint is
**≈0 bytes** (287 MiB is already banked and cannot be reinvested without breaking A3; the
79 MB int8 option needs a sampled-exactness proof and is not deployed). The +N sweeps below
are therefore *upper bounds*, not an actionable budget.

## 2. Arena +N slots in csim (the bound)

`phys_mb(N) = (dem_phys · misses(N)/158,178 + spec_phys)/1e6`; ledger
`busy = phys/4.25`, `cycle = busy + 25.3`, `tok/s = 2.4295·1000/cycle` (c1-a method).
At N=0, ratio=1 reproduces 739.53 MB/cycle. LRU N=0 is 756.59 (misses 165,913 > trace
LRFU 158,178) — the csim's known 3.6% victim-agreement artifact (c1-a §2); read LRU as a
relative bound from its own N=0, Belady as the oracle bound. Distribution = proportional
to current slots (368/320/394/320/320/320/320); "equal" is a sensitivity check.
Avg slot = 4738 MiB/2362 = 2.006 MiB → N=50/125/250/500 ≈ 100/251/502/1003 MiB.

| lever (N slots) | phys MB/cycle | Δ vs baseline 739.5 | DERIVED tok/s | vs 12.19 |
|---|---|---|---|---|
| **Baseline (trace LRFU, N=0)** | **739.53** | — | **12.19** | ×1.00 |
| LRU replay, N=0 (sim artifact) | 756.59 | +2.3% | 11.95 | ×0.98 |
| LRU +50 (≈100 MiB) | 750.74 | +1.5% (Δ −0.8% vs LRU-N0) | 12.03 | ×0.99 |
| LRU +125 (≈251 MiB) | 743.05 | +0.5% (Δ −1.8% vs LRU-N0) | 12.14 | ×1.00 |
| LRU +250 (≈502 MiB) | 731.58 | −1.1% (Δ −3.3% vs LRU-N0) | 12.31 | ×1.01 |
| LRU +500 (≈1003 MiB) | 710.71 | −3.9% (Δ −6.1% vs LRU-N0) | 12.62 | ×1.04 |
| Belady N=0 (oracle, no new RAM) | 598.90 | −19.0% | 14.62 | ×1.20 |
| Belady +50 | 595.89 | −19.4% (Δ −0.5%) | 14.68 | ×1.20 |
| Belady +125 | 591.72 | −20.0% (Δ −1.2%) | 14.77 | ×1.21 |
| Belady +250 | 585.04 | −20.9% (Δ −2.3%) | 14.91 | ×1.22 |
| **Belady +500 (max bound)** | **573.06** | **−22.5% (Δ −4.3%)** | **15.17** | **×1.24** |
| SAB inverse: −250 slots (LRU) | 793.77 | +7.3% | 11.46 | direction flips ✓ |
| SAB inverse: −250 slots (Belady) | 614.86 | −16.9% | 14.29 | direction flips ✓ |
| SAB cold-pool: +500 all to pool 5 (LRU) | 756.54 | +2.3% (≈LRU-N0) | 11.95 | gain vanishes ✓ |
| SAB cold-pool: +500 all to pool 5 (Belady) | 598.90 | −19.0% (=Belady-N0) | 14.62 | gain vanishes ✓ |
| SAB shuffle-expert-ids +500 (LRU) | 999.50 vs 1015.29 @N0 | only −1.6% (vs −6.1% real) | 9.33 | reuse destroyed ✓ |

Equal-per-pool distribution is within ~0.3% of proportional at every N (e.g. +500: LRU
713.19 vs 710.71; Belady 574.33 vs 573.06). Per-pool distinct demand keys over the
decode stream: pool0 5798, pool1 2105, pool2 6019, pool3 1248, pool4 3715, pool5 464,
pool6 328 — the cold-pool sabotage puts all +500 slots where no pressure exists and the
miss count is **identical** to N=0 (94,433 Belady), proving the gain is capacity-driven.

## 3. Verdict

Even the impossible oracle — +500 slots (~1 GB, 3× the budget headroom) *and* perfect
Belady replacement — reaches only **15.17 tok/s (+24%)**, far below 24.4. At the funding
that is even conceivably exact (≈ +125 slots from the already-banked embedding, and that
breaks A3), the bound is **591.7 MB/cycle → 14.77 tok/s**. The three sabotage rows all
behave correctly (inverse flips direction, cold-pool gives exactly zero gain, shuffle
collapses the gain), so the script is sensitive to the lever and not to noise.

Dead-list check (WORKER-RULES §7): this is a re-proposal and stays killed.
`README.md` (#16 +300 MB slots → +0.9 pt; #22 cache curve is @15 GB);
`72-sixteen-live-tests/tasks.md` T04 D23 (+0.39 inside spread, cache grow→shrinks),
T06 D05 (arena fixed 2362 slots for 1/2/4 lanes, zero reclaim), T08 D06 (−449 MB →
footprint 10.69→10.65, lend inert because `Runtime.cpp:4011-4013` skips `growExpertArena`
when `slotsLent()!=0`); `48-harvest…` (+58 slots +5% only with SSD state cache dropped,
parked by user); `34-memory-split` (split arm −0.8%). `FACTS.md:111-122` §Dead confirms
prefetch/replacement/reserve-right-sizing kills. Nothing changed since those kills except
this bound, which is *below* the target. No new hardware, no output change, no footprint
growth proposed.
