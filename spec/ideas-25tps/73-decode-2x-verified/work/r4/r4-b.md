# R4b — best EXACT stack forecast at 10.7 GB (r4-b)

Math mode. No model load, no build, no engine/benchmark run. Script `work/r4/r4-b/stack.py`
(pure arithmetic, prints the whole table below). Ledger is the P0 form mandated by `assign/R4.md:6`:

```
busy_ms = phys_MB / R        (R in GB/s == MB/ms)
cycle_ms = busy_ms + 25.3
tok/s    = tau * 1000 / cycle_ms ,   tau = 2.4295
anchors: 739.5 MB/cycle -> 12.19 tok/s ; Belady 451.1 -> 18.48 ; target 24.4
```

All numbers MEASURED (cited from saved reports/files) or DERIVED (`stack.py` arithmetic).
Baseline reproduced exactly: `739.5/4.25 = 174.0 + 25.3 = 199.3 ms -> 2429.5/199.3 = 12.190`
(`stack.py` assert PASS). Sabotage and single-lever sensitivity in §3.

---

## 1. VERDICT (lead)

**The best stack of levers that are both still alive AND exact at ≤10.7 GB lands at
12.9 tok/s (LOW) to 15.2 tok/s (HIGH), central ≈14.1 — i.e. +6% to +25% over today's
12.19, far short of 24.4.** Only ONE lever (expert-major layout) has a live
production-file measurement behind it (+0.69..+0.93 tok/s); the other two that carry
any gain (arena resbias bound +0..+0.96, stop-on-non-chain multi-candidate verify
+0..+0.91) are respectively a rough bound with live evidence of ≈0, and an
unmeasured τ lift on ESTIMATE cells. Page-cache steering (`msync`), memory reshuffle,
and all six prediction families (F1–F6) contribute **0** by direct simulation.

```
tok/s
24.4 target  ─────────────────────────────────────────────────────  (short 9.2–11.5)
15.2 HIGH    ────────────────────────────── E+R+I21 all bounds
14.1 central ──────────────────────────
12.9 LOW     ───────────────────────── E measured floor only
12.19 today  ───────────────────────
```
The gap is structural: every byte-cutting exact lever is on the dead list or bound at
≈0; the only large byte pool (page cache, 739.5→451.1) is proven unrealisable at fixed
capacity by r3-a1, r4-a1, r4-a2, F1–F6. Even the *unattainable* joint oracle is only
22.0 tok/s (r3-b.md:52). Reaching 24.4 requires a rule-bend (R7/coordinator's call), not a
stack of exact levers.

---

## 2. STACK TABLE — every lever still alive and exact at ≤10.7 GB

Gain = standalone tok/s change vs 12.19 in the P0 ledger. LOW = what live/causal evidence
supports; HIGH = the quoted bound if every favourable assumption holds. Ledger factor = which
factor of `tok/s = tau·1000/(phys/R + idle)` the lever moves (bytes / rate / tau) — this is
how double-counting is avoided.

| Lever | Mechanism | Gain LOW–HIGH (tok/s) | Ledger factor | Overlap with other stacked levers | Engine touchpoints (path:line) | Exactness | Risk |
|---|---|---|---|---|---|---|---|
| **E — expert-major layout** | Co-locate gate/up/down of an expert so one SSD read serves 3 projections; raises busy-time rate. P1b MEASURED FAR/NEAR on the real 51 GB file: run ratios 0.935/0.919/0.939 → rate gain 1.065–1.088 (median 1.068). P1b verdict "NOT PROVEN" *only* because the NEAR1 arm was VOID (one merged 2.1 MB F_NOCACHE pread left 49% resident); the core FAR-vs-NEAR comparison is intact. | **+0.69 .. +0.93** (12.88..13.12) | **rate** R: 4.25→4.526..4.624; bytes unchanged | None in bytes. Multiplies cleanly with resbias (`busy=phys_new/R_new`) and with τ. | `ExpertStore.cpp:303-330` (`SPLASH_EXPERT_PACKED`, "Same bytes, read adjacent"); `:869` (`SPLASH_PACKED_MERGE`); offset map at `:330`. | Byte layout + offset map only; repack consumes identical native bytes → bit-identical (w2-I13-exac.md:8, spec.md:21). | **MED.** Requires one-time re-pack of 51 GB experts.bin (not steady footprint — allowed). Verification gap: NEAR1 VOID; re-run P1b with 3×0.7 MB separate preads before committing to the re-pack. |
| **R — arena resbias victim rule** | Arena victim prefers page-cache-resident experts, cutting demand physical bytes by ratio 0.82295: phys 739.5→677.7. c1-a `P-resbias` (bound). | **0 .. +0.96** (12.19..13.15) | **bytes** (demand only): 348.954×0.82295+390.574=677.7 | Partially overlaps page-cache hits (arena-resident experts' rereads ARE the cache's best hits — c1-a P-excl +14% worse). Does NOT overlap E (rate) or I21 (τ). | `GlobalSlotPool.hpp:306-340` (`findL2Victim`/`findOwnL1Victim`, lastTouch LRU); `:119-130` (claim/direct replace); `SlotRecycler.hpp:31-44` (shipped LRFU policy). | Only which clean expert slot is evicted; values/order unchanged — shipped LRFU already reshuffles residency every cycle (w2-I13-exac.md:7). | **HIGH bound uncertainty.** LRU-victim agreement with shipped LRFU only 3.2–3.6% (c1-b, c1-a.md:54-56); live replacement ≤1%, D30 hit +5pt→tok/s flat (FACTS.md:115, 72 tasks). Treat HIGH as an upper bound, not a forecast. |
| **P — R4a msync page-cache steering** | Engine picks the page-cache victim via `msync(MS_INVALIDATE)` on a never-faulted mapping. | **0** (both reports agree) | none | None — but any byte gain would overlap R (arena/page-cache double count). | `ExpertStore.cpp:386-395` (`expertReadsCacheable`); `splash-chat:32,35` (policy=lrfu, READ_CACHE=1); r3-c.md:5-12 (msync primitive). | Exact (clean read-only pages; bytes preserved). | **DEAD by simulation.** r4-a1: best realisable = LRU = 739.5, all other policies 790–971 MB; r4-a2: best 740.0 (noise), −0.2% of Belady gain. Cost 30 µs/MB (r3-c.md:9) only adds loss. Do not stage. |
| **M — R2c memory reshuffle** | Move footprint into arena slots at 10.7 GB. | **0** | none | Would overlap R if it added slots (it cannot). | `MemoryPlan.cpp:236-252`; `RuntimeResources.mm:402-409`; `48-harvest…/T0`, `34-memory-split` C2. | Exact in isolation but A3-breaking. | **DEAD.** Exact+memory-neutral movable bytes ≈0: 287 MiB embedding already banked (reinvest → 10.89 GB > 10.7, breaks A3); int8 codebook needs sampled proof, not deployed, −1.5% tg/s (r2-c.md:16-29). |
| **I13 — mincore-biased victim / page-cache L2** | Evict arena slots whose pages are still page-cache resident; raise hit fraction f 0.268→0.45. | **0** (killed) [discarded upside +2.5..+3.1 on impossible h=1/R=6.69 + f GUESS] | bytes | Overlaps R (arena↔cache hit double count) and the unused-prefetch byte cut (w2-I13-phys.md:15-17) — cannot stack linearly. | `ExpertStore.cpp:386-395`; D07 gate `SIXTY_SHORTLIST.md:83-85`; `WeightSource.cpp:102-124`. | Exact (exac angle SURVIVES). | **KILLED on physics.** f=0.45 is a GUESS (P0 MEASURED f=0.268), D07 ≥300 MB overlap gate never run, zero-sum vs arena misses, whole gain needs h=1/R=6.69 (w2-I13-phys.md:3-9). r4-a1/a2 confirm steering neutral. Do not stage. |
| **I21 — stop-on-non-chain multi-candidate verify** | RRSw: sample among k candidates in a verify row for exact distribution; the ONLY exact form is "emit accepted candidate, then end the cycle" (stop on non-chain accept). τ lever, bytes flat (Δunion=0). | **0 .. +0.91** (12.19..13.10) | **tau** 2.4295→2.4295×(1+0..0.075) | Bytes flat, so no byte double count with E/R. Higher τ means fewer cycles → slightly less seam idle (unbooked upside); stop-on-non-chain ends some cycles early → fewer rows/bytes but lower τ (net unmeasured). | `sampling.metal:1655-1672` (accept loop, `if (!(uniforms[..]*q<p)) break;`); `:1527-1528` (chain predecessor); `:763-769` (residual); `VerifyBudget.hpp:120-138` (row stop rule, not multi-candidate). | **NOT exact as designed** (exac KILL): accepting a non-chain candidate makes later target rows/GDN-KV condition on the wrong prefix. Stop-on-non-chain is the exact fix but collapses the gain (continuation prob `P(accept ∧ accepted==chain)`, unmeasured). | **MED-HIGH.** Gain input (+4.2..+7.5% at ~2.3 rows) is a DERIVED ratio over ESTIMATE cells (wt-70-t7 summary.md:13,20-22,27-28); stop-on-non-chain is strictly less. Spec 70 T10–T12 never done; no 10.7 GB live measurement. Cheap code, but needs exactness unit test + same-seed sampled regression first. |

**Dead-list check (WORKER-RULES §7):** `README.md:17,21,28-30`; `67-decode-2x/spec.md:19-23`;
`70…/SIXTY_SHORTLIST.md:82-85`; `72-sixteen-live-tests/tasks.md:30,50`; `FACTS.md:111-122` §Dead.
Every re-proposal here either (a) is the named exception allowed by spec.md:20-21 (multi-candidate
verify; SSD layout with offline proof), or (b) reproduces the old kill rather than overturning it
(P/R/M/I13). No new hardware, no mlock, no Cached Files growth, no quality loss, no KV quant.

---

## 3. STACKED FORECAST, SABOTAGE, SENSITIVITY

Since E moves `R`, R moves `phys`, and I21 moves `tau`, they occupy different ledger factors
and combine as `tok/s = tau·1000/(phys/R + idle)` with no byte double count. P/M/I13 = 0.

| Stage | LOW (tok/s) | HIGH (tok/s) |
|---|---|---|
| S0 today | 12.19 | 12.19 |
| S1 + E expert-major (rate 4.526 / 4.624) | 12.88 | 13.12 |
| S2 + R arena resbias (phys 739.5 / 677.7) | 12.88 | 14.14 |
| S3 + I21 stop-on-non-chain (tau ×1 / ×1.075) | **12.88** | **15.20** |
| **FULL STACK** | **12.88 (+0.69, ×1.06)** | **15.20 (+3.01, ×1.25)** |

Central illustration (E 1.068, R half-way, I21 +5%): **14.06 tok/s**.
Short of 24.4 by **11.52 (LOW)** / **9.20 (HIGH)** tok/s. Even granting the unattainable
joint-oracle bytes (361.7 MB/cycle) *instead of* the real stack, r3-b.md:52 gives 22.0 < 24.4.

**Mandatory sabotage (all levers inverted → gain must collapse):**
rate inverted to FAR (R=4.25/1.068=3.979), bytes inverted to c1-a P-excl 844.0 MB/cycle
(c1-a.md:98), τ inverted to 2.4295/1.075=2.260 → **9.52 tok/s < baseline 12.19**
(`stack.py` PASS). The stack is sensitive to every lever, not a constant.

**Single-lever sensitivity of the HIGH stack** (drop one lever): minus E → 14.13,
minus R → 14.10, minus I21 → 14.14. No single lever carries the HIGH band; it is the
product of all three, and each standalone upper bound is ≤+0.96 tok/s. Dropping all three
returns 12.19. This is why the exact stack cannot approach a 2× gain.

---

## 4. STAGED SONNET IMPLEMENTATION ORDER (by gain/risk, with pilot gate)

Spec R8 pilot gate: *if a stage's live gain is <70% of its forecast, stop, re-calibrate R2,
re-plan.* All stages flag-gated, default off; each gets ABAB ≥3 pairs at the guarded 10.7 GB
config + exactness suite + memory gate. Order:

1. **Stage 1 — E expert-major layout.** Biggest *measured* gain and the only trustworthy
   forecast (+0.69..+0.93). Gate BEFORE coding: re-run P1b with the NEAR1 arm fixed
   (3×0.7 MB separate F_NOCACHE preads, not one merged 2.1 MB read) and confirm NEAR/FAR
   ≥1.06 with SABOTAGE≈FAR. Pilot gate: live ≥ +0.48 tok/s (70% of LOW +0.69).
   Risk: 51 GB re-pack; verify `experts.bin` bytes + offset map bit-identical, footprint
   flat (re-pack is one-time I/O, not resident).
2. **Stage 2 — R arena resbias victim rule.** Small, local change in `GlobalSlotPool.hpp`
   (victim tie-break toward page-cache-resident experts). Forecast LOW=0 so a tok/s pilot
   gate is meaningless — gate on the *byte* signal instead: measured phys reduction
   ≥70% of the 61.8 MB/cycle bound (≥43 MB/cycle) in a byte-level A/B before believing a
   tok/s claim. Expect ≈0 live (D30/FACTS.md:115); if the byte gate fails, KILL, do not
   iterate. Exactness: victim choice cannot change values/order.
3. **Stage 3 — I21 stop-on-non-chain verify.** Cheapest code (`sampling.metal` accept loop),
   but exactness-critical. FIRST land the proof: (a) replay `multicand_bound.py` on the
   shipped preset at W=2,3 to get an honest τ ratio, (b) assert Δunion=0 on `routes.jsonl`,
   (c) accept-rule unit test vs brute-force enumeration + same-seed sampled regression.
   Only then pilot; gate: measured τ lift ≥70% of +7.5% (≥+5.25%, i.e. ≥2.557 τ). Strip the
   row-adding sub-mechanisms (GB1-05/GB2-03) — they are D15 again (w2-I21-hist.md:17).

P/M/I13 are **not staged** (0 gain / killed). Do not start Stage 2 or 3 until Stage 1's
pilot gate passes; cumulative forecast assumes all three compose, which is unproven live.

---

## 5. NOTES / handover

- The dominant byte pool (page cache 739.5→451.1 MB/cycle, 63–76% of joint gain — r3-b.md:79)
  is closed: admission (r3-a1: oracle captures only 28.4%, all realisable neutral/worse),
  replacement via msync (r4-a1/a2: best = LRU = 0), and F1–F6 prediction (0% or negative,
  r4-c1..c6). Do not re-launch any of those families in a new wave.
- The seam idle (25.3 ms/cycle, of which 10.7 ms unreachable by reads — FACTS.md:161-162) is
  outside "policy at fixed memory" and is not a byte/τ lever in this ledger; r3-b.md:92 shows
  removing it only gets the *joint oracle* to 24.37. It cannot rescue an exact stack at 15.2.
- Caveat on P1b's "NOT PROVEN": the void arm is an artifact of the test read size, not of the
  FAR/NEAR physics; but per R5 a void arm means the official verdict is withheld — hence the
  explicit pre-stage re-run in §4 Stage 1.
- Reproduce: `cd work/r4/r4-b && python3 stack.py` (no dependencies, <1 s).
