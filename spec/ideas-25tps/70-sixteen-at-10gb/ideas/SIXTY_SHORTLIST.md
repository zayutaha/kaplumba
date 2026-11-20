# Curated shortlist of the 60 ideas — spec 71 (2026-11-20)

Source: 60 read-only kill-test agents, one per idea in `SIXTY.md`. Full reports: `SIXTY_LOG.md`.
Verdicts: **43 KILL**, **16 SURVIVES-NEEDS-LIVE**, **1 WAIVER-REQUIRED**. No agent built, loaded a model,
edited a file, or committed anything. All numbers below are agent findings from code/data inspection,
not coordinator-verified or built into any engine.

Big picture: 43 of 60 ideas died cheaply — most because the engine already does them (typeahead, persistent
prefix cache, QSA indexer skip, expert page-cache flags, drafter head-sharing, 4-bit drafter), or because they
duplicate a prior measured kill (drafter fine-tune, merged-chunk prefill, protect-decode, cost-min width). The
survivors are mostly things that need one live A/B to price, and the two biggest user-visible prizes are both on
prefill: moving work off the **Enter key** (P10, P12) and **fixed split-K** (P29, which unlocks that typeahead
at any chunk cut). Nothing here is proven faster yet.

---

## RANKED SURVIVORS (ordered by expected payoff ÷ cost)

### Tier A — run first (high payoff, low-to-moderate cost)

1. **P10 — Prefill a long paste while it is arriving/edited** (EXACT, TTFT)
   Refinement of shipped typeahead: use 2048-row-aligned cuts. Split-invariance already bitwise-proven for all
   cuts ≥33 rows; mechanism already in the shipped client. Prior measured 382-token case cut Enter TTFT
   5.806 s → 0.706 s (8.2×); ~4–5 s off Enter for a 5k paste is the realistic target. Cost: one live ABAB×5
   (answer md5 + post-Enter TTFT); watch the +86–156 ms flag tax and peak RSS. Not a killed duplicate.

2. **D23 — Measure I1: lend +0.8 GB prefill scratch during decode** (WAIVER approved for measuring, tg/s)
   Flag already exists (`SPLASH_EXPERT_DECODE_BYTES`, no engine change). Cache curve predicts +1.2 tok/s (+8–12%);
   spec 69 found a fixed-slot-table limiter that may cap it. Cost: one ABAB×3; resting footprint rises ~11.5 GB,
   approved for measurement only — do NOT make default without a new user decision. No data collected yet (the one
   attempt died from an infrastructure memory incident).

3. **P29 — Fixed split-K everywhere** (WAIVER already approved in spec 59, TTFT)
   Same as open spec-59 T4r. Fixed K partition → chunk-invariant answers, unlocks P09/P10 at any cut, and recovers
   ~0.173 s paste5k + ~150 ms warm remainder. +8.5 MB transient partials. Cost: bitwise-across-M gate (M=1..1664)
   + speed ABAB. The strategic prize (typeahead at any cut) is the real reason to do it.

4. **D05 — Use only the lanes that are used** (EXACT, tg/s + memory)
   3 of 4 hard-coded lanes are permanently unused in a single-user chat (all traces show active_lanes ≤1). Cutting
   to 2 could return ~0.5–0.8 GB to the arena (bounded ~+5% tok/s). Cost: rebuild with batch width 2 + A/B; must
   revalidate kCycleRows=32 and forecloses idle-lane sibling ideas (LOG.md:327, EXTREME_LOG.md:68,74).

### Tier B — promising, single gate each (do second)

5. **D06 — Right-size prefill scratch, lend the gap** (EXACT, memory + tg/s)
   Right-size half is VERIFIED −517 MiB; offline arithmetic shows resting stays ≤10.27 GB (≤10.70 cap) even after
   lending the ~241 MB remainder — no memory waiver needed on paper. Cost: one live A/B of the decode-lend footprint
   delta (currently disabled to hold footprint). If it lands at ~11.5 GB instead, it collapses into waived I1.

6. **P12 — Background-prefill an attached file on attach** (EXACT, TTFT)
   Not yet implemented, but all primitives exist (background score job, cache_salt, prefix-cache reuse, kept-lane
   rollback). Upper bound ~4–5 s off Enter at unchanged peak. Depends on the attach→Enter gap covering the ~12 s
   cold prefill; cost: client wiring + one live cached_tokens/TTFT A/B.

7. **D20 — Bundle VERIFIED small items, A/B once** (EXACT, tg/s)
   Cheap and low-risk; but relabel item 3 (GDN phase-B) as an unverified GUESS and treat "+2–5%" as an aspiration —
   offline arithmetic suggests ~1%. Two of three items are exactness-verified. Cost: one A/B + identity run.

8. **D30 — PLE gather fully off critical path** (EXACT, tg/s)
   Spec 25 never implemented it; PLE rows still stage in a blocking host node. Wait is MEASURED 2.0–8.2 ms/cycle
   (~3% of a 64 ms cycle). Cost: moderate C++ (draft-time hash + prefetch, reuse existing row cache), no memory
   increase, exactness gate on prefetched-row invalidation.

9. **D11 — Resident one-pass proofreader** (EXACT, tg/s, high risk)
   τ gain 1.94× passes offline (q_res modelled, sabotage 1.31×), but the 25 ms step-time gate has never been measured
   and the drafter's forward cost was never counted. Cost: implement the probe first; prior exactness-preserving
   variant is distinct from the killed non-exact self-draft. KILL if the 8-row forward >25 ms.

### Tier C — small, risky, or informational (do only if Tier A/B stall)

10. **D19 — Re-measure the SSD ceiling now** (EXACT, informational gate)
    One ~40 s offline microbench resolves the 4.8 vs 6.94 GB/s conflict and decides whether Bucket C exists at all
    (needs ≥6.875 GB/s). Even a yes gives ~15.3 tok/s ceiling < 16 target. Cheap, no engine change.

11. **P01 — Layer 47 keeps only K/V for non-final rows** (EXACT, pp/s)
    Genuinely new (spec 52 only skipped the MoE slice). FLOP ceiling 2.08%; incremental saving ~0.6–1% (~0.1–0.2 s).
    Bitwise-exact plausible but unproven — needs a live ident harness + sabotage.

12. **D04 — Shrink reserve + lane state to high-water** (EXACT, memory)
    Reclaimable slack is unmeasured (engine tracks only device-wide peak); ceiling ~1.8% at 150 MB, and an adjacent
    prior finding suggests actual slack may be below the kill bar. Cost: new instrumentation + 3-turn chat.

13. **D07 — Arena/page-cache exclusive victim cache** (EXACT, tg/s via memory)
    F_NOCACHE half already ships; only F_RDADVISE-on-eviction is new. Upside contradicted by page-cache data (7.25%
    hits, 7–7.5% slower than F_NOCACHE) and risks system pressure. Cost: live mincore() overlap census; KILL if <300 MB.

14. **P06 — 256-token GDN checkpoints** (EXACT, TTFT on edits only)
    Current spacing is 4096 tokens; 256 breaks the ≥draftContextTokens invariant (a design change). Bound recompute
    after an edit to ≤256 tokens, but 16× more checkpoints (~3.7 GB if all resident, mitigated by reclaim).

15. **D12 — Layer-skip self-draft in GPU idle time** (EXACT, tg/s, high risk)
    "75% idle is free draft time" is optimistic — real spare headroom is ~3–6 ms/cycle; no acceptance data for a
    50%-layer draft; nearby self-draft phase-2 was KILLED. Cost: unbuilt probe + measurement campaign.

### Coordinator override

16. **P14 — Thermal/clock check** (tagged EXACT; SURVIVES-NEEDS-LIVE by rule, but **recommend KILL**)
    Four archived live runs already refute a 10–20% sustained throttle (7.11 TFLOPS flat over 68 s; ~2% worst under
    concurrent SSD reads; no CPU/GPU thermal interaction; sustained > burst). powermetrics needs interactive sudo
    (refused via `sudo -n`), so the literal kill test likely cannot run. No concrete mechanism even if positive.

---

## WAIVER-REQUIRED group (1)

- **D22 — Memory-pressure-elastic arena**: the pressure grow/shrink mechanism ALREADY EXISTS; the idea only lifts the
  cap past 10.7 GB — the standing rule the user has explicitly and repeatedly refused to waive (reverted 15 GB config,
  "the whole point was to NOT make it 15 gigs"). Its +2.3 tok/s is real only at ~15 GB with swap growth. Effectively
  blocked unless the user names a new memory target. The only open question (does dynamic growth sustain speed without
  eviction collapse) needs a live run and does not change the waiver status.

## KILL group (43)

Grouped by *why they died* (full evidence in `SIXTY_LOG.md`):

- **Already implemented in the engine (10):** D02 (drafter shares head), D08 (only experts in page cache), D21
  (+1.7 tok/s page-cache flags already wired into splash-chat), P02 (QSA indexer skip), P03 (system-prompt KV ~0
  tokens + feature ships), P04 (persistent document cache), P05 (save chat state), P09 (typeahead on paste), P13
  (prefix cache across reload), P18 (HC are Q8_0, already at dense rate).

- **Duplicate of a prior measured kill (17):** D01 (BF16 exponent coding), D03 (lower-bit drafter), D09 (byte-weighted
  eviction), D10 (per-projection cache), D14 (overlap-biased q̃ = spec 44), D16 (n-gram rows = spec 02/23), D24
  (drafter fine-tune), D25 (drafter routing head), D26 (4,464 slots = reverted 15 GB config), D27 (persist hot set),
  D28 (cost model), D29 (miss-heavy layers = shipped slot table), P08 (MoE combine fusion), P16 (CPU whole layers =
  killed look-ahead T19d), P19 (S1/S3), P21 (read expert once = killed S1d), P27 (single group 16k = S1d).

- **Premise false / mechanism doesn't work (11):** D13 (abort rows = cost-min width), D15 (sibling byte budget:
  union grows 2.09×), D17 (P(all accepted) 3.5–7.2% < 25%), D18 (readers already P-core), P11 (layer-0 prior ~0 on
  paste5k), P15 (both SME units already saturated), P17 (E-cores; no CPU repack/SME), P20 (drafter capture already in
  prefill; 0 ms), P22 (resident-first already live), P23 (protect-decode measured dead), P25 (follow-up doesn't
  re-prefill), P30 (Profiling M1 already executed), P24 (Strassen: dense at ceiling, memory/quality negative), P26
  (no-op in real config + over budget), P28 (components killed + needs <2k waiver).

- **Kill test needs live data but premise bounded/refuted (4):** D07 (see survivors, could flip), P14 (see override).

(Group counts overlap where an idea has multiple kill reasons; the canonical list is the 43 KILL verdicts in the log.)

---

## Note on coverage claims

Per AGENTS.md §3, no "N/N covered" claim is made here. These are agent verdicts, not sabotage-verified tests. If any
survivor is promoted to implementation, the usual gate applies: sabotage the thing under test, confirm the test fails,
then revert — before claiming coverage.
