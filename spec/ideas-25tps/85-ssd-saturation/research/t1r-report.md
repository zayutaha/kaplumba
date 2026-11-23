# Spec 85 — T1r research report (from existing evidence, no new measurements)

Scope: read-only research over `spec/ideas-25tps/*` notes, evidence and memory notes. No model, server,
gpujob, benchmark, build or code edit was run. Labels: **MEASURED** (a number taken from a run),
**DERIVED** (arithmetic on MEASURED inputs, assumptions stated), **GUESS** (no number behind it).

Paths are repo-relative to `/Users/zayaantaha/coding/kaplumba/`.

Two access notes:
- Spec 73's `work/` and `evidence/` folders are deleted in the working tree (`git status` shows `D`) but are
  still tracked in HEAD. Read them with `git show HEAD:<path>`. Spec 84's `/tmp/test-*` logs are ephemeral.
- Several cited sources disagree on τ (tokens per cycle: 2.055 in spec 73 FACTS, about 2.3–2.4 in spec 84, 1.95 in
  spec 70). Every ceiling below states which τ it uses.

---

## 0. Bottom line (short)

- The SSD is not idle most of the time. At the 10.7 GB config it is busy **87%** of wall time, at **4.25 GB/s**
  while busy, which is about **90%** of what this box delivers for this read mix (**4.5–4.8 GB/s**, measured).
  The gap the user sees in Activity Monitor is mostly **duty cycle**: about 25 ms of every ~200 ms cycle is idle
  (10.7 ms at the cycle seam, ~14.6 ms inside blocks).
- The old "6.69 GB/s ceiling" is **not valid** for decode reads (page-cache contamination; spec 73 FACTS §SSD-corrected).
- Every lever measured so far that touches this path moved tok/s by less than about 1 tok/s, or was a loss.
  No untried lever I found is worth more than about +1 tok/s exact at 10.7 GB on its own.
- **18 tok/s at 10.7 GB exact is NOT ruled out by physics.** It is ruled out only for the levers already measured.
  Perfect SSD use at today's bytes and τ gives 15.7 (DERIVED). Reaching 18 needs SSD saturation **plus** about 12%
  fewer bytes per token (or a τ gain) at the same time. See §3 and §5.

```text
cycle at 10.7 GB (MEASURED, spec 73 FACTS §P0, 366 cycles):

 |<-------------- ~200 ms per cycle -------------->|
 [ SSD busy 175 ms: 742 MB at 4.25 GB/s           ][idle 25 ms]
                                                    seam 10.7 | in-block ~14.6
 today:     12.2 tok/s
 SSD busy 100% at 4.78 GB/s (MEASURED ceiling):  15.7 tok/s   (DERIVED)
 ... and 12% fewer bytes/token:                  17.9 tok/s   (DERIVED)
 target:                                         18.0 tok/s
```

---

## 1. (1) Measured facts about SSD reads during decode

| # | Fact | Value | Source | Label |
|---|---|---|---|---|
| 1a | Device ceiling, random 2.1 MB reads on the full 51 GB `experts.bin`, F_NOCACHE, 0% resident | FAR 4.48 GB/s, NEAR 4.78, MERGED 2.1 MB 4.74–4.79 (spot-check) vs FAR 4.47–4.51 | `spec/ideas-25tps/73-decode-2x-verified/FACTS.md:177-180`; `spec/ideas-25tps/74-expert-major-layout/implementation_notes.md:84-88` (T1b: FAR 4.487, NEAR 4.762, NEAR1 4.485, SABOTAGE 4.497) | MEASURED |
| 1b | Old 6.69 GB/s ceiling (spec 72 T05, 2.2 MB rand) | **Invalid**: macOS does not honour F_NOCACHE for ≥2 MB reads; one 2.1 MB read left 52.6% resident | `FACTS.md:86`, `FACTS.md:179-181` | MEASURED (invalidated) |
| 1c | Duty cycle at 10.7 GB, traced run (spec 73 P0) | busy **87.3%** of wall; rate while busy **4.25 GB/s** at mean concurrency 6.6; idle **25.3 ms/cycle** | `FACTS.md:160-163` | MEASURED |
| 1d | Gate-0 re-run (spec 74, P0 convention `--fast-gbps 6`) | busy 0.876, rate 4.13 GB/s, physical 746.6 MB/cycle, idle 25.6 ms (seam 11.0) | `spec/ideas-25tps/74-expert-major-layout/implementation_notes.md` (2026-11-21 T0 Gate 0) | MEASURED |
| 1e | Seam idle | last read of cycle j → first read of j+1 = **10.59 ms** median; last demand read → block-0 `route_begin` = 12.69 ms; `route_begin` → first demand read = 0.173 ms | `spec/ideas-25tps/73-decode-2x-verified/work/r2/r2-b.md` (git HEAD only) | MEASURED |
| 1f | Physical vs logical bytes | 742–747 MB/cycle physical (`FACTS.md:160`); 971 MB/cycle logical (`FACTS.md:13`); page cache serves f ≈ 0.27–0.30 of bytes | `FACTS.md:13,163,131` | MEASURED / model |
| 1g | Four-turn totals at 10.7 GB (t9 BASE, one rep) | 650.76 GB read; **unused prefetch 80.78 GB = 12.4% of reads**; 472.6 MB/token; 196.5 reads/token; hit 52.0%; 81.85 ms/token | `FACTS.md:11-13` | MEASURED (pre-spec-84 config) |
| 1h | After `PREFETCH_LIMIT=4` + `READ_AHEAD=bounded:4` (spec 84 M3) | unused prefetch **83.4 → 36.8 GB (−56%)**; TTFT 3472 → 2975 ms | `spec/ideas-25tps/84-max-exact-14tps/implementation_notes.md:29-36` | MEASURED |
| 1i | Late speculative reads | correct-but-late = 43.3% of demand loads (37,624 / 86,985); 32.8% of spec pieces finish after route time; 99.4% of late ones had already **started** before the route, so lateness is in-flight wait, not submit order | `spec/ideas-25tps/35-late-prediction-rescue/implementation_notes.md:50`; `spec/ideas-25tps/46-ready-95-stack/implementation_notes.md` (point a) | MEASURED |
| 1j | Deferred in-flight wait | 9.76 ms/cycle host stall in `W,F` waits (36.8 waits/cycle, p50 0.235 ms); demand wait 34.6 ms/cycle | `spec/ideas-25tps/36-late-read-trace/implementation_notes.md` (Results) | MEASURED |
| 1k | Read shape | 3 reads per expert (gate/up/down), 448–896 KiB pieces, mean 0.70 MB; `experts.bin` is tensor-major, so an expert's projections are far apart | `FACTS.md:162-163`; `spec/ideas-25tps/73-decode-2x-verified/FACTS.md` §P0 | MEASURED |
| 1l | Readers | 8 SSD readers + 4 ahead; 12 readers = 11.63 vs 12.11 tok/s (loss) | `spec/ideas-25tps/84-max-exact-14tps/implementation_notes.md:Measurement 12` | MEASURED |
| 1m | Page cache as L2 | `WEIGHT_NOCACHE=1` = 9.34 tok/s vs 12.11 with cache on (+29.7%); Cached Files ≈ 3.7–3.9 GB with flags on | `implementation_notes.md` Measurement 13; `FACTS.md:14` | MEASURED |
| 1n | Unused-read cost per token (cap4, 15 GB-era trace) | demand 84.9 MB/token (99% needed); unused speculative 39.9 MB/token of 212.8 | `spec/ideas-25tps/41-lost-and-duplicate-reads/implementation_notes.md` (Phase A); `spec/ideas-25tps/38-precise-prefetch-95/implementation_notes.md` | MEASURED (other config) |
| 1o | Layer-0 speculation waste | block-0 spec groups: 85 of 2105 consumed (waste 95.96%); 4.66 GB = **7.7 MB per decode cycle** | `spec/ideas-25tps/46-ready-95-stack/implementation_notes.md` (point b; code at `runtime/model/ExpertStore.cpp:3211`) | MEASURED |
| 1p | Memory, steady | phys_footprint 10.70 GB; arena 2362 slots × 2.006 MiB = 4738 MiB; expert staging 0.22 GB | `FACTS.md` §Memory ledger | MEASURED |

**Spec 85 question on gaps.** Activity Monitor's average (≈3.7 GB/s over wall, 1c) is about 77% of the 4.8 GB/s
ceiling. That average is the duty cycle (87%) times the rate while busy (4.25 vs ~4.8). Both parts are roughly 10–13%
short, and the duty part is larger.

**Unresolved contradiction (for T1).** Spec 73's frame model (`FACTS.md:131-136`) says overlap o ≈ 0, meaning the
33 ms of GPU/host work does not overlap SSD reads. The P0 trace (`FACTS.md:160-163`) says the SSD is busy 87% of
wall. Both cannot be fully true. The P0 trace is the only direct measurement. T1 must check whether GPU/host time
falls inside SSD-busy windows (per-read `read_start`/`read_finish` from `SPLASH_EXPERT_SLOT_TRACE`,
`ExpertStore.cpp:100`).

---

## 2. (2) Levers already tried toward decode tok/s at ≤10.7 GB

Numbers are tg4 sampled multi-turn medians unless marked. Baseline for spec 84 is 12.11 tok/s (median, peak 13.30).

### 2a. Kept (shipped in `splash-chat` today)

| Lever | Result | Source |
|---|---|---|
| LRFU replacement (vs LRU) | 11.20 vs 9.02 tok/s (+24%) | spec 84 notes, Measurement 2 |
| LRFU half-life 512 (2048 gave 11.77; 512 gave 11.83, same range) | kept at 512 | spec 84 Measurement 11 |
| Prefetch limit 4 + `bounded:4` read-ahead | unused −56%; tok/s in the 12.11 config | spec 84 Measurement 3 |
| Page-cache read path (`WEIGHT_NOCACHE=0`, F_RDAHEAD) | 12.11 vs 9.34 (+29.7%) | spec 84 Measurement 13 |
| Sequential sampled verify (`SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1`) | 12.11 vs 10.94 (+10.7%) | spec 84 Measurement 8 vs 6 |
| `SPLASH_DRAFT_MATCH_PENALTIES=1` + `VERIFY_PRIOR=calibrated` (sampler alignment; the cause of ~2.0 tok/cycle clamp) | recovered τ; exact | spec 84 Measurement 15 |
| `SAMPLED_MAX_ROWS=4` (Pareto point) | 6 rows = 10.91 (late 110 vs 24) | spec 84 Measurement 14 |
| Exploration clamp to 4 rows (T01/T05) | removed 1.77 GB read spikes | spec 84 Measurement 4 |
| Page-cache flags, Cached Files | +1.72 tok/s (spec 72 D-flags, `FACTS.md:87-90`) | spec 72 |
| Multi-turn identity (greedy) | md5 identical on short/mid/paste5k | spec 84 Measurement 5 |

### 2b. Rejected (measured, with numbers)

| Lever | Result | Source |
|---|---|---|
| `SSD_READERS=12` | 11.63 (loss) | spec 84 M12 |
| `EXPERT_PREFETCH_LIMIT=3` (+ 3 ahead readers) | 10.60 | spec 84 T18 |
| `WEIGHT_NOCACHE=1` (direct I/O) | 9.34 | spec 84 M13 |
| `SAMPLED_MAX_ROWS=6` | 10.91 | spec 84 M14 |
| `VERIFY_PRIOR=wide` / `fixed_high` | 11.46 / 10.95 | spec 84 M9, T21 |
| `VERIFY_EXPLORE_CYCLES=0` | 9.15 (M1, pre-clamp) / 11.00 (T20) | spec 84 M1, T20 |
| `LOOKAHEAD_DEPTH=2` (unused 8.8 → 10.4 GB) | 11.13 | spec 84 M10 |
| `LRFU_HALF_LIFE=2048` | 11.77 (no gain) | spec 84 M11 |
| `DRAFT_MATCH_PENALTIES=2` | 10.76 | spec 84 T17 |
| Submit-before-deferred-wait (spec 39, lever of spec 36) | −0.5% (3×3 ABAB, ranges overlap) — KILL | `spec/ideas-25tps/39-submit-before-deferred-wait/implementation_notes.md:18` |
| Precise prefetch / scorer threshold 0.35 (spec 38) | unused 39.9 → 25.6 MB/token; total 212.8 → 208.0; tok/s unchanged (−3% in a ABAB arm, inside spread) | `spec/ideas-25tps/38-precise-prefetch-95/implementation_notes.md` |
| Confidence-based drop of spec reads (spec 36 lever c) | net −0.46 to −12 ms/cycle — KILL | `spec/ideas-25tps/36-late-read-trace/implementation_notes.md` |
| Consumed-first reorder (spec 36 lever b) | oracle 1.72 ms/cycle; real confidence −1.01 — KILL | same |
| Never-started predicted reads re-ordered (spec 41) | ceiling 2.0 ms/cycle (+1.8%) < +3% keep bar — KILL | `spec/ideas-25tps/41-lost-and-duplicate-reads/implementation_notes.md:16` |
| Eviction by router-score predictors / Belady gap (spec 37, 38) | kept-hit headroom +0.5 pt; eviction cannot reach 95 — KILL | spec 37 / 38 notes |
| Global pool + eviction (spec 46 ready-95) | best +0.17 pt ≈ +0.5% tg/s — KILL | `spec/ideas-25tps/46-ready-95-stack/implementation_notes.md` |
| Expert-major layout (spec 74 S1) | T1b: NEAR1/FAR 0.999, FAIL the 1.06 gate; layout alone forecast ≈0 — stopped pre-code | `spec/ideas-25tps/74-expert-major-layout/implementation_notes.md:88,112` |
| Page-cache admission control / msync steering (spec 73 R3, R4) | realisable 0 | `spec/ideas-25tps/73-decode-2x-verified/FACTS.md` (HANDOVER §3) |
| Six next-use predictor families F1–F6 (spec 73 R4c) | all ≈0 or negative | HANDOVER §3 |
| Memory reshuffle / pool rebalancing (spec 73 R2) | ≈0 (320-slot engine floor) | HANDOVER §3 |
| Layer-0 spec read deletion — not yet tested | see §4 | — |
| 2-layer-ahead prefetch (prefill, spec 57) | ~10% slower prefill, bit-exact | `spec/ideas-25tps/57-moe-kloop-nobarrier-and-2layer-ahead/implementation_notes.md` |
| One command buffer per cycle (spec 61) | zero stale reads (GO on correctness), timing gain ~1%; **PARKED** 2026-11-17 | `spec/ideas-25tps/61-decode-one-command-buffer/tasks.md:14` |
| Fused dispatch (spec 70 T16) | 0.041 ms/cycle, KILL | `spec/ideas-25tps/70-sixteen-at-10gb/implementation_notes.md` |
| SSD state cache drop (spec 48 t5g / spec 60 idea 1) | measured +5.0% (16.02 vs 15.25) but drops a feature; approved 2026-11-17, **not applied** (no gain reproduced in spec 60 T4) | `spec/ideas-25tps/48-harvest-buffers-into-slots/evidence/t5g.log`; memory `ssd-state-cache-trade-approved.md` |
| Drafter retrain / α-up (specs 77–80) | α1 0.76 today; published chat drafters 0.74–0.86; 0.95 not defensible; spec 80 paused by user | `spec/ideas-25tps/79-drafter-95-path/implementation_notes.md:3` |
| Memory bends (+1 GB / +5 GB) | +9% / ~19 tok/s — rejected by the 10.7 GB rule | `spec/ideas-25tps/73-decode-2x-verified/HANDOVER.md` §1 |

---

## 3. (3) Ceilings (tok/s), with their assumptions

Ledger used for all rows (spec 73 P0, `FACTS.md:135` and `:159`):

```text
tok/s = τ · 1000 / ( MB_per_cycle / R + idle_ms )      τ = 2.4295 tokens/cycle (spec 73 P0 constant)
```

Check: 742 MB, R 4.25, idle 25.3 gives **12.15**, against 12.19 measured (spec 73 BASE). Agrees within 0.5%.

| Scenario | MB/cycle | R (GB/s) | idle (ms) | τ | tok/s | Label |
|---|---|---|---|---|---|---|
| Today (P0 trace) | 742 | 4.25 | 25.3 | 2.43 | **12.15** | MEASURED (check) |
| Seam idle filled, oracle routes only (not exact-feasible) | 742 | 4.25 | 14.6 | 2.43 | 12.84 | DERIVED; oracle-only |
| Exact-feasible seam fill (0.173 ms) | 742 | 4.25 | ~25.1 | 2.43 | ≈12.2 | DERIVED from 1e |
| SSD never idle, rate as measured | 742 | 4.25 | 0 | 2.43 | **13.92** | DERIVED |
| SSD never idle, FAR rate | 742 | 4.48 | 0 | 2.43 | 14.67 | DERIVED |
| SSD never idle, NEAR / MERGED rate (best measured) | 742 | 4.78 | 0 | 2.43 | **15.65** | DERIVED |
| Above + 12.4% bytes cut (t9 unused share; current share unknown) | 650 | 4.78 | 0 | 2.43 | 17.87 | DERIVED |
| Above + τ +5% (I21 realizable) | 650 | 4.78 | 0 | 2.55 | 18.76 | DERIVED |
| Above, bytes flat, τ +5% only | 742 | 4.78 | 0 | 2.55 | 16.43 | DERIVED |
| Replacement oracle (Belady arena + page cache, today's capacities) | 361.7 | 4.25 | 25.3 | 2.43 | 22.01 | DERIVED; `spec/ideas-25tps/73-decode-2x-verified/work/r3/r3-b.md` (git HEAD); realisable 0 |
| Drafter perfect (τ = K), K = 8, bytes (222 + 196·K) MB, ledger as today | 1790 | 4.25 | 25.3 | 8 | **17.92** | DERIVED; `spec/ideas-25tps/76-forced-rows-sweep/evidence/report.md:20` |
| Same as above, but R 4.78 and idle 0 | 1790 | 4.78 | 0 | 8 | 21.36 | DERIVED (my recompute) |
| Perfect drafter K → ∞, R 4.78, idle 0 | 196/row | 4.78 | 0 | ∞ | 24.4 asymptote | DERIVED (my recompute) |

**Ceiling statement.** With perfect SSD use (no idle, measured best rate) and today's bytes and τ, decode tops out
at about **15.7 tok/s** (DERIVED). Only a combination of (a) about 12% fewer bytes per token and (b) a τ gain gets
past 18.

**Assumptions that drive these numbers:**
- R = 4.25 is the live busy rate. R = 4.78 is a best-case microbenchmark (P1b NEAR, F_NOCACHE, 0% resident). Live
  decode has not been measured near 4.78.
- τ = 2.43 is the spec 73 P0 constant. Spec 73 FACTS uses 2.055 for the same era (its "perfect SSD" ceiling would
  be lower by about 15%). Spec 84 uses 2.3–2.4. Treat τ as ±15%.
- The 12.4% bytes cut is from t9 (pre-spec-84). Spec 84 M3 already cut unused prefetch by 56%, so the current
  remaining share is unknown. Spec 38 also showed that removing ~14 MB/token of unused reads moved tok/s by 0.

**Spec 76's "24 unreachable" depends on the ledger.** Under the current duty (R 4.25, idle 25.3) a perfect drafter
at K = 8 gives 17.9, and the K → ∞ asymptote is 21.7. If the SSD were saturated (R 4.78, idle 0), K = 8 gives 21.4 and
the asymptote is 24.4. So the 24 claim holds only for today's duty cycle. That is a real constraint, but it is not a
physical proof.

---

## 4. (4) Levers NOT yet tried, ranked by expected tok/s gain (exact, 10.7 GB, no new hardware)

No lever here is expected to exceed about +1 tok/s on its own. The ranking uses the expected gain, then how
testable it is.

| Rank | Lever | Mechanism | Expected tok/s gain | Label | Evidence | Status |
|---|---|---|---|---|---|---|
| 1 | **I21 stop-on-non-chain multi-candidate verify** (accept rule over the 16 drafter candidates per position; keeps the same row set) | τ rises with flat bytes per cycle; RRSw acceptance rule | +0.2 to +0.6 realizable (τ +4–7.5% → 12.4–12.8), up to ~+1.1 if the offline τ at W ≥ 3 holds | DERIVED from offline τ (`spec/ideas-25tps/70-sixteen-at-10gb/implementation_notes.md:30-41`, T7 τ(k=8,W=8) = 3.14 vs 1.95 today — **ESTIMATE** at W ≥ 3); realizable re-derivation in `spec/ideas-25tps/73-decode-2x-verified/work/w2/w2-I21-phys.md` (git HEAD) | Accept rule proven by brute force (max \|exact−p\| ≤ 1.001e-13, `spec/ideas-25tps/70-sixteen-at-10gb/implementation_notes.md:31-34`). **Not in the engine**. Gate in spec 73 S3: τ lift ≥ +5.25%. |
| 2 | **k-major projection emission order** (put gate_k and up_k in flight together, as NEAR did) | NEAR vs FAR rate +6% (1.061) when adjacent reads are in flight together | ≤ +0.7 (≤ +5–6%) | DERIVED from P1b NEAR (`FACTS.md:177`) and T1b (`74-…/implementation_notes.md:88,112`) | Expert-major **layout** alone was FAIL (NEAR1/FAR 0.999). The **emission-order** change is an engine change, not yet built or measured live. Spec 84 lever 1 named it, but no measurement is recorded. |
| 3 | **Layer-0 speculative read removal** (no unscored fallback when no token table) | removes 7.7 MB/cycle of 95.96%-wasted reads | +0.1 to +0.15 (≈ +1%) | DERIVED: 7.7 MB × (1/4.25 ms) = 1.8 ms/cycle → 12.27 (`46-…/implementation_notes.md` point b; code `runtime/model/ExpertStore.cpp:3211`) | Untried live. Cheapest A/B on the list. Possibly a `SPLASH_*` flag. |
| 4 | **Remaining unused-prefetch cut** (the remaining share after spec 84 M3) | fewer wasted bytes | up to +1.4 at a 12% cut; realised ≈ 0 when measured (spec 38: −6 MB/token → 0) | DERIVED ceiling; realised **MEASURED null** | The t9 share (12.4%) is from before spec 84. A current-config measurement of the unused share is needed. |
| 5 | **Fill the 25 ms idle with exact reads** (seam and inside blocks) | keeps the SSD busy while GPU/host work runs | ceiling +14% (idle → 0 at 4.25 → 13.9, DERIVED); exact-feasible fill is only 0.17 ms at the seam | Oracle DERIVED; exact-feasible MEASURED 0.173 ms (`73-…/work/r2/r2-b.md`, git HEAD) | Blocked for the seam by the exactness rule. Inside-block idle (~14.6 ms) is untested. GUESS for what is fillable exactly. |
| 6 | **Overlap GPU/host work with SSD in the same window** (spec 73 frame, h) | hide fixed 33 ms under reads | model value 14.7 (`FACTS.md:139`) | GUESS (h is uncalibrated) | Contradicts the P0 duty figure (see §1). **T1 should resolve this first.** |

**Not ranked (already dead, do not re-propose without a new root cause):** SSD reader counts, read merging alone
(P1b: 4.74 vs 4.47, same as NEAR), page-cache admission, msync steering, 6 predictor families, lookahead depth 2+,
verify rows above 4, memory moves, drafter retrain without user approval.

**Candidates not in any existing spec and worth a line in T1's report** (GUESS, no evidence yet): reading experts
in the order the next verify needs them (cycle-N+1 layer-0 routes are known only after sampling, so this is not
exact); a short-read mode on the 8-reader queue to lower per-read latency (spec 84 M12 suggests the queue is not the
limit).

---

## 5. (5) Is 18 tok/s at 10.7 GB exact ruled out?

**Not ruled out, but not reachable with any single lever measured or proposed.**

| Route to 18 | Derived tok/s | Needs | Ruled out? |
|---|---|---|---|
| Today's SSD use, any exact lever in §4 | 12.2–12.8 | — | yes, for these |
| SSD never idle at measured best rate | 15.7 | perfect scheduling (not exact-feasible at seam) | no, but needs item 5 |
| SSD never idle + bytes −12% | 17.9 | ~12% fewer physical bytes at same τ | close; not ruled out |
| SSD never idle + bytes −12% + τ +5% | 18.8 | all three | not ruled out |
| Replacement oracle (every read perfectly placed) | 22.0 | perfect predictor (spec 73 r3/r4: realisable 0) | not ruled out in principle; realisable 0 |
| Perfect drafter K = 8, today's duty | 17.9 | a drafter that accepts all 8 rows (impossible at α 0.76) | ruled out in practice |

**The basis, precisely:**
- Spec 73 ruled out **2× (24.4) at 10.7 GB exact**. That is correct for today's duty cycle (`PLAN-BEST-EXACT.md`,
  HANDOVER §3).
- Spec 76 ruled out **24** for a perfect drafter. That is correct only for today's duty (§3 above).
- **No measurement or derivation in the repo rules out 18** for the combined case (SSD saturated plus fewer bytes
  plus τ gain). Every individual lever is below 1 tok/s, so the combined case is the open question.
- Spec 84's plan states a ceiling of 13.8–14.1 tok/s at the same memory (`84-…/plan.md`, implementation notes
  2026-11-22). That matches the "SSD never idle at 4.25" row (13.9). It does not rule out 18.

---

## 6. Data-quality flags (affect every number above)

1. **Kernel library mismatch (MEASURED, spec 85 T0):** the deployed
   `~/.kaplumba/bin/stack/splash.metallib` is 111,948,595 B, but `build-wt77` and `build-wt85` produce 100,196,237 B.
   Binary sha1 matches. So the live baseline may run an older kernel library. T1 must baseline both (the spec 85 T0
   notes already require this; `spec/ideas-25tps/85-ssd-saturation/implementation_notes.md:18`).
2. **6.69 GB/s "ceiling" is invalid** (page-cache contamination). Do not use it in any ceiling (`FACTS.md:179-181`).
3. **τ disagrees across specs** (2.055 / 2.3–2.4 / 1.95). Ceilings are ±15% until one definition is fixed.
4. **Logical vs physical bytes:** the spec 73 "5.77 GB/s" (`FACTS.md:13`) includes page-cache hits. Use physical
   (742 MB/cycle at 4.25 GB/s) for ceilings.
5. **Spec 84 "~8.3 GB unused per chat"** (`spec/ideas-25tps/85-ssd-saturation/spec.md`) comes from the
   `[lookahead]` log line (`unused=8306.7 MB`, `MB/token=839.9`). The units are not reconciled with the 650 GB
   t9 totals.
6. **Spec 73 `work/` and `evidence/` deleted in the working tree.** Read via `git show HEAD:<path>` (listed above).

---

## 7. Sources read

- Spec 85: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`, `workers/t1-diagnose.md`.
- Spec 73: `FACTS.md`, `HANDOVER.md`, `PLAN-BEST-EXACT.md`, `implementation_notes.md`; `work/r2/r2-b.md`, `work/r5/r5-a2.md`,
  `work/w2/w2-I21-phys.md` (all from git HEAD).
- Spec 74, 84, 70, 76, 36, 41, 35, 38, 39, 46, 61, 79 `implementation_notes.md` / `tasks.md` / `evidence/report.md`.
- Memory notes: `decode-2x-hy4-goal.md`, `spec70-sixteen-at-10gb.md`, `drafter-95-goal.md`, `memory-must-decrease.md`.
- Not opened (over 5 MB or raw traces): `trace.slots.jsonl` files (608 MB and 600 MB, spec 73/74).
