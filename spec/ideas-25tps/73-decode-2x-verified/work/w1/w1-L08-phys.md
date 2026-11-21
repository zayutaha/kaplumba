# L08 — Prefill/decode interplay inside a turn — stance: physicist

## Verdict up front

L08 has a small, **real** problem (a cold-start hit deficit at the start of every reply) but a tiny
physics ceiling. The absolute oracle bound for this lens is **+0.15 to +0.24 tok/s (+1.3–2.0%)**, i.e.
12.19 → ≈12.4 tok/s. That is inside run-to-run spread and is **not a path to 24.4**. L08 can only be a
stackable minor. One mechanism (phase-tagged demotion of prefill fills) is not yet measured-dead, but
its realisable fraction is unknown and the closest measured intervention (protect-decode) landed
inside spread. Confidence that L08 contributes anything measurable: **low**.

---

## 1. The premise is real — correct source (do not use a naive trace proxy)

The cold start at reply start is MEASURED with the engine's own kept-hit telemetry at the 10.7 GB
config in `/Users/zayaantaha/.kaplumba/dev/wt-70-t14/out/R0-verdict.md:70-116`:

- first-64-token kept-hit of follow-up turns is **5–12 pt below that same turn's 65+ tokens**, median
  **−6.9 pt** over 12 observations (`R0-verdict.md:110-116`).
- first-16 tokens are colder still; e.g. turn 4: 0.239 / 0.213 vs 65+ 0.491 / 0.502 (**−25 to −29 pt**,
  `R0-verdict.md:70-80`). Corresponding `tg 1-16` is 7.09–7.34 vs `tg 65+` 8.15–9.80 in follow-up
  turns (10–25% slower).
- Mechanism in source: a long expert-major prefill chunk routes ≥3× a block's experts — nearly all
  512 (`ExpertStore.cpp:447-457`, `kLongChunkRoutes=3` at `:450`) — so the prompt churns the whole
  2362-slot shared pool; the reply then starts on a largely non-resident expert set.

**Caution to the coordinator (self-correction):** I first measured the `inverse` field of
`routes.jsonl` (fraction of inverse entries ≠ kNoSlot) and got the *opposite* sign — first 8 cycles
after the timestamp gaps at cycles 152/308/436 looked warmer (miss entries 2100/2160/1560/2340 vs
rest 2480/2530/2256/2452). That proxy is **confounded**: all 28416 records have `verify_rows=[1]`
(one active row) yet carry 88 inverse entries (8 rows × 11 routes); the 77 inactive-row entries are
not the active-row hits that kept-hit measures. I DISCARD that proxy. The authoritative MEASURED
source is R0-verdict above. (No code or file was changed.)

---

## 2. Physics bound for L08 (DERIVED from MEASURED facts)

Inputs (all MEASURED): BASE hit 52.0%, 472.6 MB/token, 1377 tokens, 12.19 tok/s
(`FACTS.md:12,14-15`); first-64 deficit −6.9 pt (`R0-verdict.md:110-116`); speed relation
`wall = 14.76 + 0.142·MB` (`FACTS.md:20-24`). Bytes scale with miss fraction (52% hit → 48% miss).

| slice fixed perfectly | affected tokens | bytes ratio for slice | total bytes saved | tok/s | gain |
|---|---|---|---|---|---|
| first-64, 3 follow-ups, −6.9 pt | 192/1377 = 13.9% | 1.144 | 1.75% | 12.43 | **+0.24 (+1.99%)** |
| first-16, turn 4, −25 pt | 64/1377 = 4.6% | 1.521 | 1.59% | 12.41 | **+0.22 (+1.82%)** |
| first-16, all 4 turns, −14 pt | 64/1377 = 4.6% | 1.292 | 1.05% | 12.34 | **+0.15 (+1.26%)** |

So even **perfectly eliminating** the cold-start deficit yields ≤ +0.24 tok/s. This is a hard ceiling
for L08 because the affected token slice is at most ~14% of tokens (first 64 of 3 follow-ups) and the
hit deficit is bounded by the 100% miss limit. To get the +12.2 tok/s needed for 24.4 from this lens
alone would require fixing a deficit over ~90% of tokens, which does not exist. Consistent with the
global bound (Belady@2362 ≈ 19.7 tok/s, `FACTS.md:36-38`).

---

## 3. The one structural prefill→decode coupling, and why it gives L08 no lever

Post-prefill arena growth is implemented but **inactive** at 10.7 GB. MEASURED in
`69…/BASE_1/result.json`: `status_idle.streamed_experts.decode_grows = 0`,
`prefill_shrinks = 0`, `arena_bytes = 4968955904` (4738 MiB), `slots = 2362`;
`shared_prefill_release_reports = 3` (scratch is released after each prompt). Source: growth target
is the 18.75 GB decode cap (`ExpertDecodeBudget.hpp:76-79`, `MemoryPlan.hpp:25`); the incremental
allocation (~13.6 GB) exceeds governor headroom (MEASURED `headroom_bytes = 7,736,381,164`), so
admission refuses it and `decode_grows` stays 0 (`Runtime.cpp:808-866`,
`ExpertStore.cpp:4354-4375`).

Physicist conclusion: growing the arena into the freed prefill scratch (0.789 GB,
`result.json:…shared_prefill_bytes=788807680`) would **raise steady phys_footprint from 10.70 GB to
~11.4 GB**, violating the 10.7 GB cap — the scratch is already absent from the 10.70 GB steady
ledger (`FACTS.md:50-62`). So this coupling cannot be harvested under the memory rule. The only way
to grow the cache is to shrink another movable part (drafter codebook −0.125 GB, state staging
−0.119 GB, `FACTS.md:61-62`) — those are L02/L43, not L08.

---

### IDEA L08-phys-1 — Phase-tagged demotion of prefill fills (evict-first)

- lens / stance: L08 (prefill/decode inside a turn) / physicist — bounded, stackable minor only.

- mechanism: Tag each arena slot with the `MoePhase` of the load that filled it (already available at
  the store access point: `ExpertStore.cpp:1502`, static_assert Prefill=0/Decode=1 at `:475-477`).
  On a **prefill** miss, seed its LRFU score to the recycler minimum (`move_to-end(front)` analogue);
  decode fills keep the normal score. Over a long prompt, victims are other prefill fills, so experts
  resident from the previous decode survive the prompt and the reply starts warmer. One bit/slot
  (2362 bits) reuses existing score fields; flag-gated, default off. Same mechanism as L08-lite I4
  (from `lean-qwenflash` I4, `reference/lean-qwenflash/.../nv_tier.py:596-601`) — expect coordinator
  de-dup.

- exact because: eviction order changes only *which bytes are resident*, never routing or weights;
  a miss takes the same preload+repack path. No output-dependent branch reads the LRFU seed. Verified
  analogous bit-exactness in `reference/omlx/docs/MoE_Expert_Offload.md:254-259`. Watch: no
  timing/deadline fallback may key off the extra misses.

- memory delta: **0 MB** total (one phase bit/slot); peak footprint and Cached Files unchanged.

- gain arithmetic: ORACLE ceiling = +0.24 tok/s (+1.99%) from §2 (MEASURED −6.9 pt, 192/1377 slice,
  DERIVED). Realisable fraction is unknown; the closest measured intervention (`protect-decode`,
  below) shifted first-64 hit ≤2 pt and lost −0.15 tok/s, so a realistic estimate is **0 to +0.2
  tok/s (GUESS)** — inside spread. Phase-tagging reserves no capacity (unlike protect), so TTFT read
  volume is unchanged; that is the one structural reason it is not already killed. Even 100% success
  is 12.43 tok/s, not 24.4.

- dead-list check: closest kills — (a) **P23 / 45(a) / 70 R10a protect-decode**: MEASURED dead,
  8.65 vs 8.80 tok/s (−0.15, inside spread), first-64 hit Δ≤2 pt, TTFT +12.7% for some turns
  (`R0-verdict.md:48-52,118-122`; `SIXTY_LOG.md:455-460`). Changed condition: protect RESERVED N slots
  (capacity partition → TTFT guardrail breach); this demotes scores in a unified pool, reserves
  nothing, no TTFT volume change — different mechanism, but same deficit, so expect <+0.2. (b)
  **38 eviction predictors** (prefill-topic −1.3/−1.9 pt, `w0-F8a-a.md:100`) — this is a phase tag,
  not a next-use predictor. (c) **LRFU/hot-pin/frequency** killed (`FACTS.md:114-115`) — this does not
  change the policy, only the seed for prefill fills.

- cheapest offline test: offline replay of `routes.jsonl` with a LRFU simulator seeded to minimum on
  prefill-tagged fills (no prefill routes in the trace — only decode, `routes.jsonl` phase counts all
  28416 = "decode"). To model prefill fills, synthesise them from `ExpertStore.cpp:447-457`'s
  near-all-experts routing per prefill chunk and measure kept-hit of the first 64 routes of each of
  the 4 turns (boundaries detectable from `timestamp_ns` gaps at cycles 152/308/436). Sabotage test:
  invert the seed (promote prefill fills) — kept-hit early-turn must get worse.

- confidence: **low** — oracle is only +0.24 tok/s, the nearest measured intervention failed, and a
  different helper already proposed the same mechanism (de-dup).

---

## 4. What the coordinator should take from L08

- The lens is **not** a path to 24.4; hard ceiling +0.24 tok/s. Spend kill-test and offline-proof
  budget on the bigger levers in `FACTS.md:144-147` (SSD overlap h/R, page-cache share f, wasted
  bytes).
- If phase-tagged demotion is kept, cap its forecast at +0.24 tok/s and require a live ABAB ≥3 pairs
  with gain > spread before believing any of it (the protect-decode precedent shows the sign can be
  negative).
- Idle-refill between turns (the other half of the R0-verdict recommendation, variant b / I3) is
  **L07** territory, not L08.
