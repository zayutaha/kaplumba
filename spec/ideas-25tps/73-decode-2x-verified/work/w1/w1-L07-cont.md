# L07 contrarian report — cross-turn refill / carry-over / think-time prefetch

Lens L07 (cross-turn), stance contrarian. Read FACTS.md, LENSES.md, WORKER-RULES.md, spec.md.
No model, no build, no edits outside this file. All "MEASURED" numbers below are from
read-only scripts I ran on saved files; commands are given so the coordinator can re-run them.

## Verdict: 0 ideas. L07 cannot contribute to 24.4 tok/s. Do not spend a stage on it.

### The three things that would have to be true, and the number that kills each

**1. There must be a think-time window to refill in. MEASURED: there is ~4 ms.**
`69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json` `steps[]` t0/t1:
turn1→turn2 gap 0.004062 s, turn2→turn3 0.004098 s, turn3→turn4 0.003982 s
(MEASURED, DERIVED from t0[i+1]−t1[i]). The acceptance harness sends turns back-to-back.
Reading one cycle's worth of experts (971 MB/cycle, FACTS.md:15) at the calibrated
4.84 GB/s (FACTS.md:20) takes **201 ms** (DERIVED) — 50× longer than the whole gap.
Even a 300 ms paste pause (P09, `70-sixteen-at-10gb/ideas/SIXTY_LOG.md:349`) cannot finish
one refill. In the measured metric, L07's mechanism is physically absent.

**2. The next turn's expert set must overlap the previous turn's. MEASURED: it mostly doesn't.**
Streaming `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (81,850,844 B; 28,416
`routes` records = 592 cycles × 48 blocks, all `phase=decode`, no prefill records):
- distinct (layer,expert) pairs per cycle: median **2085**, max 2764 (MEASURED) — one cycle
  already fills the 2362-slot arena (FACTS.md:53), consistent with the 2064-pair cliff
  (FACTS.md:92). There is no spare capacity to hold a second turn's working set.
- consecutive-cycle overlap (fraction of next cycle's pairs present in previous cycle):
  median **0.556** (MEASURED). That is the carry-over we already get for free from LRFU.
- across the 5 big gaps (≥2 s; likely prefill/turn transitions) overlap of next cycle with
  previous cycle = **0.46 / 0.065 / 0.272 / 0.125 / 0.154** (MEASURED).
- oracle-ish refill ceiling: fill 49 pairs/layer (≈2362/48) by frequency from the previous
  16 cycles, then score the next cycle. Coverage = **0.46 / 0.10 / 0.39 / 0.24 / 0.20**;
  unbounded union of all 16 cycles would reach 0.46 / 0.11 / 0.81 / 0.52 / 0.66, but those
  unions are 1,622–8,882 pairs — 2.5–4× the whole arena (MEASURED). "Restore last reply's
  experts" therefore targets a set that is 61–90% wrong after a boundary.

**3. Even a perfect refill must move bytes/token by ~150×. DERIVED from FACTS.**
BASE has 4 turns → 3 boundaries; 670 decode cycles, 1377 tokens, 971 MB/cycle
(FACTS.md:12-15). Eliminate *every* read of the first cycle after each boundary:
3 × 971 / 1377 = **2.12 MB/token saved** = 0.45% of 472.6 MB/token (FACTS.md:14).
At the effective flags-on 0.142 ms/MB (FACTS.md:24): 81.85 → 81.55 ms/token,
**12.19 → 12.26 tok/s**. The target needs −287.6 MB/token (FACTS.md:33):
the absolute ceiling is **136× too small**. A realistic oracle lift of +24 pt on the
5 gapped cycles gives +0.85 MB/token → **+0.045 tok/s** (DERIVED).
Cross-turn refill touches only B/f in `wall_cycle = G + B(1−f)/R` (FACTS.md:131); it
cannot change G (32.73 ms fixed), R, or τ, which are the levers FACTS.md:146-147 names.

### The angle everyone missed (two parts)

- **The only cross-turn machinery in the shipped binary is for the prompt, not the arena.**
  `~/.kaplumba/bin/splash-chat:40` sets `SPLASH_IDLE_REPLAY=1`; its contract is
  `wt-59-t4i/runtime/engine/Engine.hpp:84-89`: "a hidden prefill-only replay of the processed
  sequence publishes the composite state at the last whole page of it, so the next turn,
  whose prompt contains the reply, resumes from there... yields to any arriving request
  after at most one command" (parsed at `runtime/main.mm:220-224`). Together with
  `SPLASH_KEEP_LANE=1` this is a *prefix/KV* carry-over that pays in TTFT — not one expert
  byte. Extending it to expert reads runs straight into the 4 ms gap and the P11 kill below.
- **The page cache is already the cross-turn expert cache.** `splash-chat:36` sets
  `SPLASH_EXPERT_READ_CACHE=1` and `SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded`;
  FACTS.md:10,17,87-88 credit it with +1.72 tok/s and Cached Files 3.7–3.9 GB, and the
  calibrated f = 0.301 (FACTS.md:131). Any new "carry-over" would either be a second copy
  (explicitly forbidden: spec.md:32, FACTS.md:118) or would promote likely-wrong experts
  (10–39% coverage above) into the same bounded page set, risking *lower* f during decode.
  This is why D30's hit +5 pt / reads −10% produced no tok/s (FACTS.md:121,135;
  `w0-F8d-a.md:34`: A 9.095 vs B 9.055). A hit-rate gain is not a speed gain here.

### Dead-list check (why nothing is re-proposable)

- `45-multiturn-cache-carryover` variant (a) prefill-protect-decode: **measured KILL**,
  first-64 hit ≤2 pt, tok/s 8.65 vs 8.80 (−0.15, inside spread), TTFT guardrail breached
  +12.7%/+10.5% (`70-sixteen-at-10gb/ideas/SIXTY_LOG.md:455-459`; echo `w0-F8b-b.md:9`).
  Duplicate P23 at `:455-460`. Longer pastes force *more* evictions (same source).
- `45` variant (b) idle restore / I3 refill: **never built** — T3 unchecked and gated on an
  R0 that collided twice and produced no verdict (`45-multiturn-cache-carryover/tasks.md`,
  `evidence/r0.log:1-2`, `w0-F8b-a.md:11`). `grep` for `SPLASH_TURN_RESTORE` in
  `wt-59-t4i` returns nothing: the flag was never implemented. The changed condition
  required to revive it would be a measured think-time gap >201 ms in the acceptance
  harness; the measurement above is 4 ms, i.e. the opposite.
- `14` idle-turn-prefetch: KILL, hot pins lose 7.5 pt in sim; +300 MB slots → +0.9 pt
  (`README.md:18`, `w0-F8a-a.md:19`). `09` margin-aware overprefetch: +20% bytes, 0 tok/s
  (`README.md:13`). `11` token-table prefetch: precision 70–90%, ABAB on slower than off
  (`README.md:15`). `05` shadow-routing: 79–88% agreement, 0 gain (`README.md:8`).
- P11 pre-read experts at paste: KILL, ≤6% ceiling and ~0 on paste5k
  (`SIXTY_LOG.md:363-369`). P09 typeahead already shipped, incremental 0 (`:347-359`).
  Spec 40 S6 (multi-turn prefill isolation) result NOT FOUND (`w0-F8a-a.md:102,109`);
  the sim numbers quoted in `45/spec.md:2-4` (+5–6 pt first-16 hit, +1.5 pt first-64)
  came from a scratch-only LRUP-93-slot baseline, not the production LRFU/2362 config.
- `26-h3` cross-turn exact prefix restore: SKIP, tg/s gain = 0 by construction
  (`w0-F8a-a.md:82`). L07 also overlaps L42 (multi-turn/time locality); coordinate de-dup.

### Cheapest offline kill test for anyone who re-opens this

Re-run the streaming analysis above on `routes.jsonl` (no model, ~2 s): group `number//48`
into cycles, build per-cycle (block,selected) sets excluding sentinel 512, report
consecutive overlap, big-gap overlap, and top-49-per-layer frequency fill from the last
16 cycles. Sabotage: shuffle cycle order — the big-gap coverage must collapse; if it
doesn't, the script is measuring noise. Note the saved trace has **no prefill-phase
records** (`phase` is `decode` for all 28,416 records), so it cannot validate the
"prefill evicts decode" premise; that premise only exists in the lost scratch sims.

### Confidence

High that L07's contribution is <0.1 tok/s on the acceptance benchmark: the 4 ms measured
inter-turn gap removes the mechanism, the measured 6–27% post-boundary overlap removes the
predictive signal, and the all-reads-eliminated ceiling is +0.07 tok/s. The only way this
lens becomes relevant is if the acceptance metric is changed to include long user think
time — which would measure a different workload, not 2× decode.
